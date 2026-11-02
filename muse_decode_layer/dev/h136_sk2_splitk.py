"""H136: sk2 with split-K (grid.y = S slices per row group, fp32 partials + last-arriver) on the pooler at T=1/8/16/32:
x bytes per CTA fall to K/S. Correctness vs fp32 torch, cold-L2 graph replay, (NT, S, ring, CTAs/SM) sweep."""
import statistics
import sys

import torch

sys.path.insert(0, "muse_decode_layer/dev")
import sk2_core as sk  # noqa: E402

dev = torch.device("cuda")
shape = sys.argv[1] if len(sys.argv) > 1 else "pooler"
N, K, _ = sk.SHAPES[shape]
w = (torch.randn((N, K), device=dev) / K ** 0.5).to(torch.bfloat16).contiguous()
L = sk.Sk2Launcher()
flush = torch.ones(128 << 20, dtype=torch.int32, device=dev)
fo = torch.empty((), dtype=torch.int64, device=dev)


def graph(fn):
    st = torch.cuda.Stream(); st.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(st):
        fn(); fn()
    torch.cuda.current_stream().wait_stream(st)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    torch.cuda.synchronize()
    return g


def replay(g):
    torch.sum(flush, 0, out=fo)
    a, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record(); g.replay(); e.record(); torch.cuda.synchronize()
    return 1000 * a.elapsed_time(e)


empty = statistics.median(replay(graph(lambda: flush[:1].add_(0))) for _ in range(20))
packs = {nt: sk.pack_sk2(w, nt) for nt in (2, 4, 8)}
for T in (1, 8, 16, 32):
    tokr = sk.tokr_of(T)
    x = torch.randn((T, K), device=dev).to(torch.bfloat16).contiguous()
    out = torch.zeros((T, N), dtype=torch.bfloat16, device=dev)
    ref = x.float() @ w.float().T
    rows = []
    for nt, pk in packs.items():
        for S in (1, 2, 4, 8):
            if (K // 512) % S:
                continue
            nloc = K // 512 // S
            for minb, ns in ((1, 4), (1, 3), (2, 2), (2, 3)):
                ns = min(ns, nloc)
                stage = 8 * nt * 768 + 8 * tokr * 128
                if ns * stage * minb > 205 * 1024 or ns < 2 and nloc >= 2:
                    continue
                if S * packs[nt]["ncta"] > 1024:
                    continue
                out.zero_()
                L.launch(pk, x, out, tokr, ns, False, S, minb)
                torch.cuda.synchronize()
                err = float((out.float() - ref).norm() / ref.norm())
                if err > 4e-3:
                    print(f"WRONG T{T} nt{nt} S{S} ns{ns} minb{minb}: {err:.2e}", flush=True)
                    continue
                g = graph(lambda pk=pk, ns=ns, S=S, minb=minb: L.launch(pk, x, out, tokr, ns, False, S, minb))
                t = statistics.median(replay(g) for _ in range(25)) - empty
                rows.append((t, nt, S, ns, minb, pk["ncta"] * S))
    rows.sort()
    print(f"{shape} T={T}: " + " | ".join(f"{t:.1f}us nt{nt} S{S} ns{ns} b{minb} ({c} CTAs)" for t, nt, S, ns, minb, c in rows[:6]), flush=True)
    base = [r for r in rows if r[2] == 1]
    if base:
        print(f"   best S=1: {base[0][0]:.1f} us nt{base[0][1]} ns{base[0][3]}", flush=True)
