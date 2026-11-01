"""Upper bound for D14 step 2: whole-layer time with the attention boundary launch removed ("noattnb") and
with both boundary launches removed ("noboth"), vs production ("cur"). The removed kernels are replaced by
cached outputs from one real call (numerically stale, timing only), so the graph simply lacks the launches.

    OKC_WS=decode-d14 tools/h100/run.sh --lock python muse_decode_layer/dev/probe_boundary_bound.py d1s d1f v1s d16s d32f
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
vendor_attn = state["attn_boundary"]
real_ffn = sub._ffn_boundary


class Cached:
    """Calls the real op once (outside capture), then returns the same tensors without launching anything."""

    def __init__(self, fn):
        self.fn, self.out = fn, None

    def __call__(self, *a, **k):
        if self.out is None:
            self.out = self.fn(*a, **k)
        return self.out


for name in sys.argv[1:] or ["d1s", "d1f", "v1s", "d16s", "d32f"]:
    b = {"1": 1, "16": 16, "32": 32}[name[1:-1]]
    case = dict(batch=b, ctx=80000, layer="sliding" if name[-1] == "s" else "full", page=1, dist="soft",
                q_len=8 if name[0] == "v" else 1, spread="agentic" if b > 1 else "fixed")
    case.update(ref.case_fields({**case, "seed": 11}, weights))
    data = ref.generate_input(**case, seed=11)
    graphs = {}
    state["attn_boundary"], sub._ffn_boundary = vendor_attn, real_ffn
    graphs["cur"] = graph(lambda: sub.kernel_fn(data, state))
    state["attn_boundary"] = Cached(vendor_attn)
    graphs["noattnb"] = graph(lambda: sub.kernel_fn(data, state))
    sub._ffn_boundary = Cached(real_ffn)
    graphs["noboth"] = graph(lambda: sub.kernel_fn(data, state))
    state["attn_boundary"], sub._ffn_boundary = vendor_attn, real_ffn
    times = {v: [] for v in graphs}
    for i in range(30):
        order = list(graphs) if i % 2 == 0 else list(graphs)[::-1]
        for v in order:
            times[v].append(replay(graphs[v]) - empty)
    med = {v: statistics.median(t) for v, t in times.items()}
    print(f"{name} T{b * case['q_len']}: " + " ".join(f"{v}={u:.1f}" for v, u in med.items())
          + f" | attnb saves {med['cur'] - med['noattnb']:.1f} us, both {med['cur'] - med['noboth']:.1f} us", flush=True)
    del graphs, data
    torch.cuda.empty_cache()
