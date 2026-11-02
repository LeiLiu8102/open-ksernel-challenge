"""H135: where do sk2's T>=8 costs come from? Same kernel/TOKR, vary the number of real x rows (T) so the x traffic changes
while the mma/ldmatrix work per stage stays fixed (rows >= T are TMA out-of-bounds zero fill, no L2 traffic)."""
import statistics
import sys

import torch

sys.path.insert(0, "muse_decode_layer/dev")
import sk2_core as sk  # noqa: E402

dev = torch.device("cuda")
N, K, nt = 4096, 8192, 4
w = (torch.randn((N, K), device=dev) / K ** 0.5).to(torch.bfloat16).contiguous()
pk = sk.pack_sk2(w, nt)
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
for nt_ in (2, 4, 8):
    pk = sk.pack_sk2(w, nt_)
    for T, tokr in ((1, 8), (8, 8), (16, 16)):
        x = torch.randn((T, K), device=dev).to(torch.bfloat16).contiguous()
        out = torch.zeros((T, N), dtype=torch.bfloat16, device=dev)
        res = {}
        for ns in (2, 3, 4, 6):
            if (8 * nt_ * 768 + 8 * tokr * 128) * ns > 200 * 1024:
                continue
            g = graph(lambda ns=ns: L.launch(pk, x, out, tokr, ns, False))
            res[ns] = statistics.median(replay(g) for _ in range(30)) - empty
        print(f"pooler NT={nt_} ({N // (8 * nt_)} CTAs) T={T}: " + " ".join(f"ns{n} {t:.1f} us" for n, t in res.items()), flush=True)
