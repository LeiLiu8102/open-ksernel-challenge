"""D14 step 2: isolated cold-L2 timing of the fused GEMV+boundary kernel vs the unfused pair (B1 GEMV, then the
vendor boundary), per layer and token count. Also the GEMV alone and the vendor boundary alone.

    OKC_WS=decode-d14 tools/h100/run.sh --lock python muse_decode_layer/dev/probe_fuse.py
"""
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
sub = load("muse_decode_layer/submission.py", "submission")
sub.TUNE_DENSE = sub.TUNE_MOE_PLANS = sub.TUNE_ATTN_PLANS = False
weights = ref.generate_weights(ref.WEIGHTS_SEED)
state = sub.prepare(weights)
dev = torch.device("cuda")
flush = torch.ones(64 << 20, dtype=torch.int32, device=dev)
fo = torch.empty((), dtype=torch.int64, device=dev)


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
gen = torch.Generator(device=dev).manual_seed(9)
ab, fb = state["attn_boundary"], state["ffn_boundary"]
use_ffn = state["use_ffn_triton"]
import itertools  # noqa: E402
modes = [int(v) for v in __import__("os").environ.get("FUSE_MODES", "0,1,2").split(",")]
for mode, (kind, layer) in itertools.product(modes, ((1, "o"), (2, "unpooler"))):
    if kind == 1:
        sub.FUSE_MODE = mode
        sub._check_fused_boundary(state, weights, 0.0)   # recompiles for this mode: occupancy + exactness lines
        print(f"=== FUSE_MODE {mode}: grid_ok {sorted((k[0], k[1], v) for k, v in state['fuse']['grid_ok'].items())}", flush=True)
    for T in (1, 8, 16):
        n = sub.HIDDEN if layer == "o" else (sub.UNPOOL_SLICE if T <= sub.SLICED_UNPOOL_MAX_TOKENS else sub.HIDDEN)
        k = 1024 if layer == "o" else sub.D_EXPERT
        plan = state["bp"]["b1_plans"].get((layer, n, sub._bp_bucket(T)))
        fplan = sub._fuse_plan(state, layer, n, T)
        x = (torch.randn((T, k), generator=gen, device=dev) * 0.5).to(torch.bfloat16)
        s_in = torch.randn((T, sub.HIDDEN), generator=gen, device=dev)
        want_router = kind == 1 and T <= sub.ROUTER_FP32_MAX_TOKENS
        branch = sub._bp_b1_project(x, layer, n, state["bp"], plan)

        def vendor():
            if kind == 1:
                return ab(s_in, branch, branch_dtype=torch.bfloat16, router_dtype=torch.float32 if want_router else None)
            state["use_ffn_triton"] = False
            r = sub._ffn_boundary(s_in, branch, T, state)
            state["use_ffn_triton"] = use_ffn
            return r

        def unfused():
            b = sub._bp_b1_project(x, layer, n, state["bp"], plan)
            if kind == 1:
                return ab(s_in, b, branch_dtype=torch.bfloat16, router_dtype=torch.float32 if want_router else None)
            return sub._ffn_boundary(s_in, b, T, state)

        variants = {"gemv": lambda: sub._bp_b1_project(x, layer, n, state["bp"], plan), "vendor": vendor, "unfused": unfused}
        if fplan is not None:
            variants["fused"] = lambda: sub._bp_b1_boundary(x, layer, n, state, fplan, s_in, kind, want_router)
        graphs = {v: graph(fn) for v, fn in variants.items()}
        times = {v: [] for v in graphs}
        for i in range(30):
            order = list(graphs) if i % 2 == 0 else list(graphs)[::-1]
            for v in order:
                times[v].append(replay(graphs[v]) - empty)
        med = {v: statistics.median(t) for v, t in times.items()}
        print(f"mode{mode} {layer} n{n} T{T} plan {plan}: " + " ".join(f"{v}={u:.2f}" for v, u in med.items())
              + (f" | fused - unfused = {med['fused'] - med['unfused']:+.2f} us" if "fused" in med else " | no fused plan"), flush=True)
        del graphs
