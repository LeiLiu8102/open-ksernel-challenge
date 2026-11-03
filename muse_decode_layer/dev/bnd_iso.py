"""H161 gate 1: isolated boundary-1 fold on the H100. [o GEMV + vendor boundary + pooler] vs [o(SS_OUT) + pooler(X_FOLD)],
correctness against the torch emulation of the same formula, then paired cold-L2 CUDA-graph timing.

    OKC_WS=decode-b-bnd tools/h100/run.sh --lock python muse_decode_layer/dev/bnd_iso.py [d1s v1s d16s d32s ...]
"""
import importlib.util
import os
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
sub = load(os.environ.get("BND_BASE", "muse_decode_layer/submission.py"), "submission")
sub.TUNE_DENSE = sub.TUNE_MOE_PLANS = sub.TUNE_ATTN_PLANS = False
weights = ref.generate_weights(ref.WEIGHTS_SEED)
state = sub.prepare(weights)
exec(open("muse_decode_layer/dev/bnd_lib.py").read(), sub.__dict__)
sub.BND_U16 = int(os.environ.get("BND_U16", "1"))
sub.BND_DBG = int(os.environ.get("BND_DBG", "0"))
state["bnd"] = sub.bnd_consts(weights)
dev = torch.device("cuda")
ab = state["attn_boundary"]
bp = state["bp"]
Wp = weights["pooler"].double()
flush = torch.ones(64 << 20, dtype=torch.int32, device=dev)
fo = torch.empty((), dtype=torch.int64, device=dev)

# plans: (ntok, R, RW, KW, U, S); T=1 pooler has no B1 plan in production (it uses the compressed "c" kernel)
O_PLAN = {1: (8, 2, 1, 8, 2, 1), 8: (8, 1, 1, 8, 2, 1), 16: (16, 1, 1, 4, 4, 1), 32: (32, 1, 1, 4, 4, 1)}
P_PLAN = {1: (8, 1, 1, 8, 4, 1), 8: (8, 1, 1, 8, 4, 1), 16: (16, 2, 1, 4, 8, 1), 32: (32, 2, 1, 4, 4, 1)}
for k, v in os.environ.items():
    if k.startswith("BND_O_") or k.startswith("BND_P_"):
        (O_PLAN if k[4] == "O" else P_PLAN)[int(k[6:])] = tuple(int(x) for x in v.split(","))


def graph(fn):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        fn(); fn()
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    torch.cuda.synchronize()
    return g


def replay(g):
    torch.sum(flush, 0, out=fo)
    a, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record(); g.replay(); e.record()
    torch.cuda.synchronize()
    return 1000 * a.elapsed_time(e)


empty = statistics.median(replay(graph(lambda: flush[:1].add_(0))) for _ in range(30))


def rl2(a, b):
    a, b = a.double(), b.double()
    return float((a - b).norm() / b.norm())


for name in sys.argv[1:] or ["d1s", "v1s", "d16s", "d32s"]:
    b = {"1": 1, "16": 16, "32": 32}[name[1:-1]]
    q = 8 if name[0] == "v" else 1
    T = b * q
    case = dict(batch=b, ctx=80000, layer="sliding" if name[-1] == "s" else "full", page=1, dist="soft", q_len=q,
                spread="agentic" if b > 1 else "fixed")
    case.update(ref.case_fields({**case, "seed": 11}, weights))
    data = ref.generate_input(**case, seed=11)
    sub._PDL_TOKENS_OK = T <= sub.PDL_MAX_TOKENS
    qkv = sub._dense(data["attn_input"], "qkv_gate", 2304, state)
    o = sub._attention(qkv, data, state)
    stream = data["stream"]
    bucket = sub._bp_bucket(T)
    o_cfg, p_cfg = O_PLAN[bucket], P_PLAN[bucket]
    split_router = T > sub.ROUTER_FP32_MAX_TOKENS

    def prod():
        f = sub._dense(o, "o", 8192, state)
        h, s2, ri = ab(stream, f, branch_dtype=torch.bfloat16, router_dtype=None if split_router else torch.float32)
        return sub._dense(h, "pooler", 4096, state), s2

    def prod_b1pool():     # control: B1 pooler at T=1 as well (production uses the 'c' kernel there)
        f = sub._dense(o, "o", 8192, state)
        h, s2, ri = ab(stream, f, branch_dtype=torch.bfloat16, router_dtype=None if split_router else torch.float32)
        return sub._bp_b1_project(h, "pooler", 4096, bp, (p_cfg, False)), s2

    def fold():
        r = sub.bnd_o(o, stream, state, o_cfg)
        pooled, s2 = sub.bnd_pooler(r, state, p_cfg)
        return pooled, s2, r

    # correctness
    pooled_p, s2_p = prod()
    pooled_f, s2_f, r = fold()
    torch.cuda.synchronize()
    f_prod = sub._dense(o, "o", 8192, state)
    ff = r["f"].float()
    s = stream.float()
    a, bb, c1, c2 = (state["bnd"][k] for k in ("a", "b", "c1", "c2"))
    rf = torch.rsqrt(ff.pow(2).mean(-1, keepdim=True) + 1e-8)
    u = c1 * s
    if sub.BND_U16:
        u = u.to(torch.bfloat16).float()
    v = (c2 * ff).to(torch.bfloat16).float()
    xp = u + rf * v
    a_s, b_f = a * s, bb * ff
    A, B, C = a_s.pow(2).sum(-1, keepdim=True), (a_s * b_f).sum(-1, keepdim=True), b_f.pow(2).sum(-1, keepdim=True)
    rs = torch.rsqrt((A + 2 * rf * B + rf * rf * C) / 8192 + 1e-5)
    emul = (xp.to(torch.bfloat16).double() @ Wp.T) * rs.double()
    s2_e = a_s + rf * b_f
    print(f"{name} T{T} o cfg {o_cfg} pooler cfg {p_cfg}: f==prod {bool((r['f'] == f_prod).all())} "
          f"u err {float((r['u'].float() - u).abs().max()):.1e} v mism {int((r['v'].float() != v).sum())} "
          f"pooled vs emul {rl2(pooled_f, emul):.2e} (prod vs emul {rl2(pooled_p, emul):.2e}) "
          f"s2 vs emul {rl2(s2_f, s2_e):.2e} (prod s2 vs emul {rl2(s2_p, s2_e):.2e})", flush=True)
    h_in, s2_in, _ = ab(stream, sub._dense(o, "o", 8192, state), branch_dtype=torch.bfloat16, router_dtype=None)
    torch.cuda.synchronize()
    if os.environ.get("BND_SWEEP"):
        def tm(fn, reps=16):
            g = graph(fn)
            return statistics.median(replay(g) - empty for _ in range(reps))
        res = []
        if os.environ["BND_SWEEP"] == "pool":
            cands = [(8, R, RW, KW, U, 1) for RW, R, KW in
                     [(1, 1, 4), (1, 1, 8), (1, 1, 16), (1, 2, 4), (1, 2, 8), (2, 1, 4), (2, 1, 8), (2, 1, 16), (2, 2, 4), (2, 2, 8),
                      (4, 1, 4), (4, 1, 8), (4, 1, 16)] for U in (2, 4, 8)]
            for cfg in cands:
                if not sub._bp_b1_valid(cfg, T, 4096, 8192) or 32 * cfg[1] * cfg[3] > 1024:
                    continue
                try:
                    tx = tm(lambda: sub.bnd_pooler(r, state, cfg))
                    tp = tm(lambda: sub._bp_b1_project(h_in, "pooler", 4096, bp, (cfg, False)))
                except Exception as e:  # noqa: BLE001
                    print("fail", cfg, repr(e)[:80]); continue
                res.append((tx, tp, cfg))
        else:
            cands = [(8, R, RW, KW, U, 1) for R, RW in [(1, 1), (2, 1), (1, 2), (2, 2), (4, 1), (1, 4)] for KW in (4, 8, 16) for U in (1, 2, 4)]
            for cfg in cands:
                if not sub._bp_b1_valid(cfg, T, 8192, 1024) or 32 * cfg[1] * cfg[3] > 1024:
                    continue
                try:
                    tx = tm(lambda: sub.bnd_o(o, stream, state, cfg))
                    tp = tm(lambda: sub._bp_b1_project(o, "o", 8192, bp, (cfg, False)))
                except Exception as e:  # noqa: BLE001
                    print("fail", cfg, repr(e)[:80]); continue
                res.append((tx, tp, cfg))
        res.sort()
        print(f"{name} sweep {os.environ['BND_SWEEP']} (fold, plain, cfg):", flush=True)
        for tx, tp, cfg in res[:12]:
            print(f"  {tx:.1f} {tp:.1f} {cfg}", flush=True)
        continue
    graphs = {"prod": graph(prod), "prod_b1pool": graph(prod_b1pool), "fold": graph(fold)}
    if os.environ.get("BND_PARTS"):
        graphs["o_plain"] = graph(lambda: sub._bp_b1_project(o, "o", 8192, bp, (o_cfg, False)))
        graphs["o_ss"] = graph(lambda: sub.bnd_o(o, stream, state, o_cfg))
        graphs["bnd"] = graph(lambda: ab(stream, r["f"], branch_dtype=torch.bfloat16, router_dtype=None))
        graphs["pool_plain"] = graph(lambda: sub._bp_b1_project(h_in, "pooler", 4096, bp, (p_cfg, False)))
        graphs["pool_x"] = graph(lambda: sub.bnd_pooler(r, state, p_cfg))
    times = {k: [] for k in graphs}
    for i in range(40):
        order = list(graphs) if i % 2 == 0 else list(graphs)[::-1]
        for k in order:
            times[k].append(replay(graphs[k]) - empty)
    med = {k: statistics.median(t) for k, t in times.items()}
    print(f"{name} T{T}: " + " ".join(f"{k}={v:.1f}" for k, v in med.items())
          + f" | fold saves {med['prod'] - med['fold']:.1f} us vs prod, {med['prod_b1pool'] - med['fold']:.1f} us vs prod+B1 pooler", flush=True)
    del graphs, data
    torch.cuda.empty_cache()
