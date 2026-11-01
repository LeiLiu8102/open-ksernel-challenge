"""H111: T<=8 MoE with G2's W resident in shared memory: G1-only merged kernel (2 CTAs/SM) concurrent with gs2
(1 CTA/SM, bulk-loads its 128 KB W tile group at launch, waits for the chunk's G1 counter, computes from smem),
then the production finalize; vs the production merged plan (PDL off), calibrated T=1/8 (H100).
    OKC_WS=decode-h111 tools/h100/run.sh --lock python muse_decode_layer/dev/h111_ab.py"""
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
sub = load("muse_decode_layer/dev/h111_wip.py", "submission")
sub.BENCH_D19 = sub.CALIB_ROUTING = False
state = sub.prepare(ref.generate_weights(ref.WEIGHTS_SEED))
mw = state["mw"]
dev = "cuda"
import cupy as cp  # noqa: E402
mod = cp.RawModule(code=sub.CUDA_SRC, options=("--std=c++17", "-DXLD_CG=0", "-DD19_ONLY", "-DD19_NT=1", "-DD19_R=1",
                                               "-DMOE_G1ONLY=1"))
f_g1, f_s2, f_fin = mod.get_function("gm_n1_r1"), mod.get_function("gs2_n1"), mod.get_function("finalize_kernel")
S2_SMEM = 131072 + 16384 + 2 * 8 * 1040 + 64
f_s2.max_dynamic_shared_size_bytes = S2_SMEM
G1_SMEM = sub._smem_bytes(("b", 1, 1, 1))
flush = torch.empty(512 << 20, dtype=torch.uint8, device=dev)
p = lambda t: np.uint64(t.data_ptr())  # noqa: E731
sms = mw["sms"]
s_a, s_b = torch.cuda.Stream(), torch.cuda.Stream()


def launch(fn, grid, args, smem):
    with cp.cuda.ExternalStream(torch.cuda.current_stream().cuda_stream):
        fn((grid,), (128,), args, shared_mem=smem)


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


for T, (batch, q_len) in ((1, (1, 1)), (8, (1, 8))):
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
        maxch = (m + 7) // 8
        b = sub._alloc(m, dev, 2 * 32 * maxch)

        def run_s(g1bps):
            sub._launch_route(mw, inp, b)
            main = torch.cuda.current_stream()
            s_a.wait_stream(main); s_b.wait_stream(main)
            with torch.cuda.stream(s_b):
                launch(f_s2, sms, (p(mw["w2q"]), p(mw["w2s"]), p(mw["g2"]), p(b["inter"]), p(b["cnt"]), p(b["lst"]),
                                   np.int32(m), p(b["y"]), p(b["ss"]), p(mw["nw1"]), p(b["done"]), np.int32(maxch),
                                   np.int32(128)), S2_SMEM)
            with torch.cuda.stream(s_a):
                launch(f_g1, sms * g1bps, (p(mw["w13q"]), p(mw["w13s"]), p(mw["g13"]), p(mw["w2q"]), p(mw["w2s"]),
                                           p(mw["g2"]), p(x), p(b["cnt"]), p(b["lst"]), np.int32(m), p(b["inter"]),
                                           p(b["y"]), p(b["ss"]), p(mw["nw1"]), p(b["done"]), np.int32(maxch), p(ids),
                                           p(w), p(start), p(b["pos"]), p(b["out"])), G1_SMEM)
            main.wait_stream(s_a); main.wait_stream(s_b)
            launch(f_fin, m, (p(ids), p(w), p(start), p(b["y"]), p(b["ss"]), p(b["out"])), 0) if False else \
                sub._launch_fin(mw, inp, b)
            return b["out"]
        cells = []
        for g1bps in (2,):
            out = run_s(g1bps).clone()
            torch.cuda.synchronize()
            err = sub._rel(out, out_p)
            g_s = graph_of(lambda g1bps=g1bps: run_s(g1bps))
            tp, ts = [], []
            for _ in range(15):
                tp.append(t(g_p)); ts.append(t(g_s))
            mp, ms = statistics.median(tp), statistics.median(ts)
            cells.append(f"s2 g1x{g1bps} {ms:.1f} ({100 * (ms / mp - 1):+.1f}%) err {err:.1e}")
        print(f"T{T} seed{seed} act {st['active']} routes {st['routes']} | prod {mp:.1f} | " + " | ".join(cells), flush=True)
