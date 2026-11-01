"""H102: hot/cold expert split at T=128/256: hot experts (> TH routes) by a large-chunk production kernel (gb NT 4),
cold experts by production's NT 2 kernel, launched concurrently on two streams (G1 pair, then G2 pair), vs the
production split plan; calibrated routing, isolated MoE (route + G1 + G2 + finalize), paired cold-L2.
    OKC_WS=decode-h102 tools/h100/run.sh --lock python muse_decode_layer/dev/h102_ab.py"""
import importlib.util
import statistics
import sys

import torch

sys.path.insert(0, "muse_decode_layer")


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


ref = load("muse_decode_layer/reference.py", "reference")
sub = load("muse_decode_layer/dev/h102_wip.py", "submission")
sub.BENCH_D19 = sub.CALIB_ROUTING = False
state = sub.prepare(ref.generate_weights(ref.WEIGHTS_SEED))
mw = state["mw"]
dev = "cuda"
flush = torch.empty(512 << 20, dtype=torch.uint8, device=dev)
s_hot, s_cold = torch.cuda.Stream(), torch.cuda.Stream()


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


VARIANTS = []   # (name, TH, hot spec, cold spec)
for th in (16, 32):
    for hs in (("b", 4, 1, 1), ("b", 4, 1, 2), ("b", 4, 2, 1)):
        VARIANTS.append((f"th{th} hot{hs[1]}{hs[2]}x{hs[3]}", th, hs, ("b", 2, 2, 2)))
VARIANTS.append(("th16 hot41x1 cold223", 16, ("b", 4, 1, 1), ("b", 2, 2, 3)))
GEO = {}
for name, th, hs, cs in VARIANTS:
    for filt, spec in ((1, hs), (2, cs)):
        plan = {"g1": spec, "geo": (8, 4, (f"MOE_FILTER={filt}", f"MOE_HOTTH={th}"))}
        GEO[(filt, th, spec)] = (sub._moe_geo_build(mw, plan, pdl=False), spec)

for T, (batch, q_len) in ((256, (32, 8)), (128, (16, 8))):
    for seed in (0, 1):
        ids, start, st = calib(batch, q_len, seed)
        m = ids.shape[0]
        x = torch.randn((m, 4096), device=dev)
        x = (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-5)).to(torch.bfloat16)
        w = torch.rand((m, 8), device=dev) + 0.1
        w = (w / w.sum(-1, keepdim=True)).float().contiguous()
        inp = (x, ids, w, start)
        prod = dict(sub.HARD["mw_plans"][T], pdl=False)

        def run_prod():
            bp = sub._cuda_moe_route(x, ids, w, start, prod, state)
            return sub._cuda_moe(x, w, ids, start, bp, prod, state)
        out_p = run_prod().clone()
        g_p = graph_of(run_prod)
        b = sub._alloc(m, dev)
        cells = []
        for name, th, hs, cs in VARIANTS:
            (mh, sh), (mc, sc) = GEO[(1, th, hs)], GEO[(2, th, cs)]

            def run_v(mh=mh, sh=sh, mc=mc, sc=sc):
                sub._launch_route(mw, inp, b)
                main = torch.cuda.current_stream()
                for mode in (1, 2):
                    s_hot.wait_stream(main); s_cold.wait_stream(main)
                    with torch.cuda.stream(s_hot):
                        sub._launch_gemm(mh, mode, sh, inp, b)
                    with torch.cuda.stream(s_cold):
                        sub._launch_gemm(mc, mode, sc, inp, b)
                    main.wait_stream(s_hot); main.wait_stream(s_cold)
                sub._launch_fin(mw, inp, b)
                return b["out"]
            out = run_v().clone()
            torch.cuda.synchronize()
            err = sub._rel(out, out_p)
            g_v = graph_of(run_v)
            tp, tv = [], []
            for _ in range(15):
                tp.append(t(g_p)); tv.append(t(g_v))
            mp, mv = statistics.median(tp), statistics.median(tv)
            cells.append(f"{name} {mv:.1f} ({100 * (mv / mp - 1):+.1f}%)" + (f" ERR {err:.0e}" if err > 1e-3 else ""))
        top = st["counts"].sort(descending=True).values[:6].tolist()
        print(f"T{T} seed{seed} act {st['active']} top6 {top} | prod {mp:.1f}us | " + " | ".join(cells), flush=True)
