"""H98: family F (fused G1 + G2 split-K, dev/h98_wip.py) vs production MoE at calibrated T=1/8/16/32 (H100):
route -> gf_n{NT} -> finalize_f against the bucket's production plan (PDL off), err vs production, paired cold-L2.
    OKC_WS=decode-h98 tools/h100/run.sh --lock python muse_decode_layer/dev/h98_ab.py"""
import importlib.util
import statistics
import sys

import numpy as np
import torch

sys.path.insert(0, "muse_decode_layer")


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


ref = load("muse_decode_layer/reference.py", "reference")
sub = load("muse_decode_layer/dev/h98_wip.py", "submission")
sub.BENCH_D19 = sub.CALIB_ROUTING = False
state = sub.prepare(ref.generate_weights(ref.WEIGHTS_SEED))
mw = state["mw"]
dev = "cuda"
flush = torch.empty(512 << 20, dtype=torch.uint8, device=dev)
k = mw["k"]

# W2 scales regrouped per (expert, K group d, tile, lane): the two E4M3 bytes (rows g, g+8) of group d.
b = mw["w2s"].contiguous().view(torch.uint8).view(32, 256, 8, 32, 16).long()
d = torch.arange(64, device=dev)
sg, dd = d // 8, d % 8
lo = 4 * (dd // 2) + 2 * (dd & 1)
blo = b[:, :, sg, :, :].gather(-1, lo.view(1, 1, 64, 1, 1).expand(32, 256, 64, 32, 1)).squeeze(-1)
bhi = b[:, :, sg, :, :].gather(-1, (lo + 1).view(1, 1, 64, 1, 1).expand(32, 256, 64, 32, 1)).squeeze(-1)
s2f = (blo | (bhi << 8)).permute(0, 2, 1, 3).contiguous().to(torch.int32)   # [e, d, tile, lane]
yacc = torch.zeros((256 * 8, 4096), dtype=torch.float32, device=dev)
import cupy as cp  # noqa: E402
MODS = {}
for tag, opts in (("w8", ("-DMOE_WARPS=8",)), ("w8d16", ("-DMOE_WARPS=8", "-DMOE_WD=16")), ("w4d16", ("-DMOE_WD=16",))):
    mod = cp.RawModule(code=sub.CUDA_SRC, options=("--std=c++17", "-DXLD_CG=0") + opts)
    fns = {f"gf_n{nt}": mod.get_function(f"gf_n{nt}") for nt in (1, 2, 4)}
    fns["finalize_f"] = mod.get_function("finalize_f")
    for nt in (1, 2, 4):
        fns[f"gf_n{nt}"].max_dynamic_shared_size_bytes = 3 * 8 * nt * 1040 + 256 + 8 * nt * 144
    MODS[tag] = (fns, 256 if "w8" in tag else 128)


def launch(fn, grid, block, args, smem=0):
    with cp.cuda.ExternalStream(torch.cuda.current_stream().cuda_stream):
        fn((grid,), (block,), args, shared_mem=smem)


def occ(fn, block, smem):
    return int(cp.cuda.driver.occupancyMaxActiveBlocksPerMultiprocessor(fn.kernel.ptr, block, smem))
p = lambda t: np.uint64(t.data_ptr())  # noqa: E731
SHAPES = {1: (1, 1), 8: (1, 8)}


def calib(batch, q_len, seed):
    gen = torch.Generator(device=dev).manual_seed(7800 + seed)
    data = sub._gen_layer_data(batch, q_len, True, gen, dev)
    stream = sub._calib_stream(batch, q_len, gen, dev)
    data["stream"] = stream
    data["attn_input"] = (stream * torch.rsqrt(stream.pow(2).mean(-1, keepdim=True) + sub.RMS_EPS)).to(torch.bfloat16)
    ids = sub.kernel_fn(data, state)[2].to(torch.int32).contiguous()
    pairs = torch.bincount((ids.long() // 32).flatten(), minlength=8)
    start = 32 * int(pairs.argmax())
    return ids, torch.tensor([start], dtype=torch.int32, device=dev), sub._route_stats(ids, start)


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
    a, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record(); g.replay(); e.record()
    torch.cuda.synchronize()
    return 1000 * a.elapsed_time(e)


for T, (batch, q_len) in SHAPES.items():
    for seed in (0,):
        ids, start, st = calib(batch, q_len, seed)
        m = ids.shape[0]
        x = torch.randn((m, 4096), device=dev)
        x = (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-5)).to(torch.bfloat16)
        w = torch.rand((m, 8), device=dev) + 0.1
        w = (w / w.sum(-1, keepdim=True)).float().contiguous()
        inp = (x, ids, w, start)
        prod = dict(sub.HARD["mw_plans"][T], pdl=False)
        bufs = sub._alloc(m, dev)

        def run_prod():
            bp = sub._cuda_moe_route(x, ids, w, start, prod, state)
            return sub._cuda_moe(x, w, ids, start, bp, prod, state)

        def run_f(tag, nt, bps):
            fns, nth = MODS[tag]
            sub._launch_route(mw, inp, bufs)
            launch(fns[f"gf_n{nt}"], mw["sms"] * bps, nth,
                   (p(mw["w13q"]), p(mw["w13s"]), p(mw["g13"]), p(mw["w2q"]), p(s2f), p(mw["g2"]), p(x), p(bufs["cnt"]),
                    p(bufs["lst"]), np.int32(m), p(yacc)), 3 * 8 * nt * 1040 + 256 + 8 * nt * 144)
            launch(fns["finalize_f"], m, 256, (p(ids), p(w), p(start), p(yacc), p(mw["nw1"]), p(bufs["out"])))
            return bufs["out"]
        out_p = run_prod().clone()
        g_p = graph_of(run_prod)
        cells = []
        for tag in MODS:
            for nt in ((1,) if T <= 8 else (2,)):
                for bps in (1, 2, 3):
                    fns, nth = MODS[tag]
                    smem = 3 * 8 * nt * 1040 + 256 + 8 * nt * 144
                    if bps > occ(fns[f"gf_n{nt}"], nth, smem):
                        continue
                    out = run_f(tag, nt, bps).clone()
                    torch.cuda.synchronize()
                    err = sub._rel(out, out_p)
                    g_f = graph_of(lambda tag=tag, nt=nt, bps=bps: run_f(tag, nt, bps))
                    tp, tf = [], []
                    for _ in range(15):
                        tp.append(t(g_p)); tf.append(t(g_f))
                    mp, mf = statistics.median(tp), statistics.median(tf)
                    cells.append(f"{tag} n{nt}c{bps} {mf:.1f} ({100 * (mf / mp - 1):+.1f}%)" + (f" ERR {err:.0e}" if err > 1e-3 else ""))
        print(f"T{T} seed{seed} act {st['active']} max {st['max']} routes {st['routes']} | prod {mp:.1f}us | "
              + " | ".join(cells), flush=True)
