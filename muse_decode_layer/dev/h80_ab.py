"""Stage B paired A/B (H80+): MoE scheduling variants of the merged/split kernels vs production, calibrated routing
(reference stream structure, busiest local range), two seeds per bucket; isolated MoE (route + experts) and whole layer
(kernel_fn), cold L2, CUDA graphs, alternating pairs.
    OKC_WS=decode-h79 tools/h100/run.sh --lock python muse_decode_layer/dev/h80_ab.py VARIANT [VARIANT ...]
VARIANT: name=flag1+flag2[@bucket,bucket][#key=value]  e.g. lpt=MOE_LPT=1  sgrel=MOE_SGREL=1@1,8,16,32,128
  optional plan overrides after '#': m=mf,1,1,4 (merged spec) | warps=2 | pdl=0 (no PDL for this bucket's MoE)"""
import importlib.util
import statistics
import sys

import torch

sys.path.insert(0, "muse_decode_layer")


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


ref = load("muse_decode_layer/reference.py", "reference")
import os
sub = load(os.environ.get("H80_FILE", "muse_decode_layer/dev/h79_wip.py"), "submission")
sub.BENCH_H79 = sub.BENCH_D19 = sub.CALIB_ROUTING = False
state = sub.prepare(ref.generate_weights(ref.WEIGHTS_SEED))
dev = "cuda"
flush = torch.empty(512 << 20, dtype=torch.uint8, device=dev)
SHAPES = {1: (1, 1), 8: (1, 8), 16: (16, 1), 32: (32, 1), 128: (16, 8), 256: (32, 8)}
PAIRS = 25


def parse(arg):
    name, rest = arg.split("=", 1)
    over = {}
    if "#" in rest:
        rest, o = rest.split("#", 1)
        for kv in o.split(";"):
            k, v = kv.split("=", 1)
            over[k] = v
    buckets = list(SHAPES)
    if "@" in rest:
        rest, b = rest.split("@", 1)
        buckets = [int(v) for v in b.split(",")]
    flags = tuple(f for f in rest.split("+") if f and f != "none")
    return name, flags, buckets, over


def calib_case(batch, q_len, seed):
    gen = torch.Generator(device=dev).manual_seed(7800 + seed)
    data = sub._gen_layer_data(batch, q_len, True, gen, dev)
    stream = sub._calib_stream(batch, q_len, gen, dev)
    data["stream"] = stream
    data["attn_input"] = (stream * torch.rsqrt(stream.pow(2).mean(-1, keepdim=True) + sub.RMS_EPS)).to(torch.bfloat16)
    ids = sub.kernel_fn(data, state)[2].to(torch.int32).contiguous()
    pairs = torch.bincount((ids.long() // 32).flatten(), minlength=8)
    start = 32 * int(pairs.argmax())
    data["local_start"] = torch.tensor([start], dtype=torch.int32, device=dev)
    st = sub._route_stats(ids, start)
    return data, ids, st


def graph_of(fn):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        fn(); fn()
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    return g


def t(g):
    flush.zero_()
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record(); g.replay(); b.record()
    torch.cuda.synchronize()
    return 1000 * a.elapsed_time(b)


def paired(ga, gb):
    ra, rb = [], []
    for _ in range(PAIRS):
        ra.append(t(ga)); rb.append(t(gb))
    return statistics.median(ra), statistics.median(rb), statistics.median([b - a for a, b in zip(ra, rb)])


def variant_plan(prod, flags, over):
    p = dict(prod)
    if "m" in over:
        kind, *v = over["m"].split(",")
        p = {"m": (kind,) + tuple(int(x) for x in v)}
        if "pdl" in prod:
            p["pdl"] = prod["pdl"]
    warps = int(over.get("warps", 4))
    if flags or warps != 4:
        p["geo"] = (8, warps, flags)
    if "pdl" in over:
        p["nopdl"] = over["pdl"] == "0"
    return p


for arg in sys.argv[1:]:
    name, flags, buckets, over = parse(arg)
    for bucket in buckets:
        batch, q_len = SHAPES[bucket]
        prod = dict(sub.HARD["mw_plans"][bucket])
        var = variant_plan(prod, flags, over)
        if "geo" in var:
            sub._moe_geo_build(state["mw"], var, pdl=True)
        for seed in (0, 1):
            data, ids, st = calib_case(batch, q_len, seed)
            T = ids.shape[0]
            x = torch.randn((T, 4096), device=dev)
            x = (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-5)).to(torch.bfloat16)
            w = torch.full((T, 8), 0.125, dtype=torch.float32, device=dev)
            start = data["local_start"]

            def moe(plan):
                b = sub._cuda_moe_route(x, ids, w, start, plan, state)
                return sub._cuda_moe(x, w, ids, start, b, plan, state)

            pp = dict(prod, pdl=False)
            vp = dict(var, pdl=False)
            vp.pop("nopdl", None)
            o_p, o_v = moe(pp).clone(), moe(vp).clone()
            torch.cuda.synchronize()
            err = sub._rel(o_v, o_p)
            iso = paired(graph_of(lambda: moe(pp)), graph_of(lambda: moe(vp)))
            lay = []
            saved_pdl = sub.PDL_MOE
            for plan in (prod, var):
                state["cuda_plans"][bucket] = {k: v for k, v in plan.items() if k != "nopdl"}
                sub.PDL_MOE = not plan.get("nopdl", False) and saved_pdl
                lay.append(graph_of(lambda: sub.kernel_fn(data, state)))
            sub.PDL_MOE = saved_pdl
            state["cuda_plans"][bucket] = prod
            layer = paired(lay[0], lay[1])
            print(f"{name} T{T} seed{seed} act {st['active']} max {st['max']} | err {err:.1e} | MoE iso prod {iso[0]:.1f} "
                  f"var {iso[1]:.1f} paired {iso[2]:+.2f} us ({100 * iso[2] / iso[0]:+.1f}%) | layer prod {layer[0]:.1f} "
                  f"var {layer[1]:.1f} paired {layer[2]:+.2f} us ({100 * layer[2] / layer[0]:+.1f}%)", flush=True)
            del data, ids, x, w
