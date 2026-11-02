import statistics, sys
sys.path.insert(0, "muse_decode_layer/dev")
import torch
import sk2_core as sk
dev = torch.device("cuda")
flush = torch.ones(128 << 20, dtype=torch.int32, device=dev); fo = torch.empty((), dtype=torch.int64, device=dev)
def graph(fn):
    st = torch.cuda.Stream(); st.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(st):
        fn(); fn()
    torch.cuda.current_stream().wait_stream(st)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    torch.cuda.synchronize(); return g
def replay(g):
    torch.sum(flush, 0, out=fo)
    a, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record(); g.replay(); e.record(); torch.cuda.synchronize(); return 1000 * a.elapsed_time(e)
empty = statistics.median(replay(graph(lambda: flush[:1].add_(0))) for _ in range(20))
for name in ("qkv_gate", "pooler", "unpooler_s", "o"):
    N, K, nt = sk.SHAPES[name]
    w = (torch.randn((N, K), device=dev) / K ** 0.5).to(torch.bfloat16).contiguous()
    pk = sk.pack_sk2(w, nt)
    for T in (1, 8):
        x = torch.randn((T, K), device=dev).to(torch.bfloat16).contiguous(); out = torch.zeros((T, N), dtype=torch.bfloat16, device=dev)
        ref = x.float() @ w.float().T
        L = {}
        for cap in (0, 96):
            sk.ESCCAP = cap
            L[cap] = sk.Sk2Launcher()
        ns = sk.ns_of(sk.tokr_of(T), nt, K // 512)
        gs = {}
        for cap in (0, 96):
            sk.ESCCAP = cap
            L[cap].launch(pk, x, out, sk.tokr_of(T), ns); torch.cuda.synchronize()
            err = float((out.float() - ref).norm() / ref.norm())
            gs[cap] = (graph(lambda cap=cap: L[cap].launch(pk, x, out, sk.tokr_of(T), ns)), err)
        ts = {c: [] for c in gs}
        for _ in range(30):
            for c, (g, _) in gs.items():
                ts[c].append(replay(g))
        print(f"{name} T{T}: noprefetch {statistics.median(ts[0]) - empty:.2f} us | prefetch {statistics.median(ts[96]) - empty:.2f} us | err {gs[96][1]:.1e}", flush=True)
