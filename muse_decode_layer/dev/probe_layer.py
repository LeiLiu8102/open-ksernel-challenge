"""A/B of state variants on whole-layer kernel_fn calls (judge-style: CUDA graph, cold L2 by reading a
256 MB buffer, paired alternating order, net of an empty graph). Edit VARIANTS below.
    tools/h100/run.sh flock /tmp/okc_gpu.lock python muse_decode_layer/dev/probe_layer.py d1s d1f"""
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
weights = ref.generate_weights(ref.WEIGHTS_SEED)
state = sub.prepare(weights)
flush = torch.ones(64 << 20, dtype=torch.int32, device="cuda")
fo = torch.empty((), dtype=torch.int64, device="cuda")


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


g0 = graph(lambda: flush[:1].add_(0))
empty = statistics.median(replay(g0) for _ in range(30))
P = state["cuda_plans"]
import json  # noqa: E402
import os  # noqa: E402


def setp(bucket, plan):
    return lambda st: st["cuda_plans"].__setitem__(bucket, plan)


# PROBE_VARIANTS='{"name": [bucket, {"g1": [...], "g2": [...], "pdl": true}], ...}' (JSON; lists become tuples)
VARIANTS = {"cur": lambda st: None}
if os.environ.get("PROBE_PDL"):
    def _pdl(flag):
        def apply(st):
            sub.PDL_CHAIN = flag
        return apply
    VARIANTS = {"pdl": _pdl(True), "nopdl": _pdl(False)}
if os.environ.get("PROBE_PDL2"):  # D15: which PDL group hurts the full-attention shapes
    def _pdl2(chain, attn, o):
        def apply(st):
            sub.PDL_CHAIN, sub.PDL_ATTN, sub.PDL_GEMV_O = chain, attn, o
        return apply
    VARIANTS = {"all": _pdl2(True, True, True), "noattn": _pdl2(True, False, True), "no_o": _pdl2(True, True, False),
                "noattn_no_o": _pdl2(True, False, False), "nopdl": _pdl2(False, True, True)}
if os.environ.get("PROBE_FUSE"):  # D14 step 2: boundary epilogues on/off
    def _fuse(flag):
        def apply(st):
            sub.FUSE_BOUNDARY = flag
        return apply
    VARIANTS = {"fused": _fuse(True), "unfused": _fuse(False)}
if os.environ.get("PROBE_AT"):  # muse_attention_decode's kernels (their plan) for every probed shape
    VARIANTS["at"] = lambda st: st["attn_mode"].update({k: ("at", None) for k in list(st["attn_mode"])})
    VARIANTS["fa3"] = lambda st: st["attn_mode"].update({k: ("fa3", None) for k in list(st["attn_mode"])})
for vname, (bucket, plan) in json.loads(os.environ.get("PROBE_VARIANTS", "{}")).items():
    plan = {k: tuple(v) if isinstance(v, list) else v for k, v in plan.items()}
    VARIANTS[vname] = setp(int(bucket), plan)
for name in sys.argv[1:] or ["d1s", "d1f"]:
    b = {"1": 1, "16": 16, "32": 32}[name[1:-1]]
    case = dict(batch=b, ctx=80000, layer="sliding" if name[-1] == "s" else "full", page=1, dist="soft",
                q_len=8 if name[0] == "v" else 1, spread="agentic" if b > 1 else "fixed")
    case.update(ref.case_fields({**case, "seed": 11}, weights))
    data = ref.generate_input(**case, seed=11)
    graphs = {}
    for vname, apply in VARIANTS.items():
        saved = {k: dict(v) if isinstance(v, dict) else v for k, v in state.items() if k in ("cuda_plans", "attn_mode", "prefetch")}
        apply(state)
        graphs[vname] = graph(lambda: sub.kernel_fn(data, state))
        state.update(saved)
    times = {v: [] for v in graphs}
    for i in range(24):
        order = list(graphs) if i % 2 == 0 else list(graphs)[::-1]
        for v in order:
            times[v].append(replay(graphs[v]) - empty)
    print(f"{name} local_start {case['local_start']}: " + " ".join(f"{v}={statistics.median(t):.1f}" for v, t in times.items()), flush=True)
    del graphs, data
    torch.cuda.empty_cache()
