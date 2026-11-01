"""H96: in-layer A/B of attention under PDL with its independent loads before griddepcontrol.wait (dev/h96_wip.py).
Configs: prod (PDL_ATTN off), pdl (PDL_ATTN on), pf (PDL_ATTN on + AT_PF: slide kernel loads page table and K/V
before the wait; v3 kernel L2-prefetches its keys' K/V rows). Scored T<=8 shapes, judge inputs, cold L2, CUDA graph,
alternating pairs; outputs compared bitwise with prod.
    OKC_WS=decode-h96 tools/h100/run.sh --lock python muse_decode_layer/dev/h96_ab.py"""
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
sub = load("muse_decode_layer/dev/h96_wip.py", "submission")
sub.BENCH_D19 = sub.CALIB_ROUTING = False
state = sub.prepare(ref.generate_weights(ref.WEIGHTS_SEED))
flush = torch.empty(512 << 20, dtype=torch.uint8, device="cuda")
CONFIGS = {"prod": (False, 0), "pdl": (True, 0), "pf": (True, 1)}


def graph_of(data):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        sub.kernel_fn(data, state); sub.kernel_fn(data, state)
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out = sub.kernel_fn(data, state)
    return g, out


def t(g):
    flush.zero_()
    a, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record(); g.replay(); e.record()
    torch.cuda.synchronize()
    return 1000 * a.elapsed_time(e)


for name, b, L, layer in (("d1s", 1, 1, "sliding"), ("d1f", 1, 1, "full"), ("v1s", 1, 8, "sliding"),
                          ("v1f", 1, 8, "full")):
    case = dict(batch=b, ctx=80000, layer=layer, page=1, dist="soft", q_len=L, spread="fixed")
    data = ref.generate_input(**case, seed=11)
    gs, outs = {}, {}
    for cname, (pdl, pf) in CONFIGS.items():
        sub.PDL_ATTN, sub.AT_PF = pdl, pf
        g, out = graph_of(data)
        g.replay()
        torch.cuda.synchronize()
        gs[cname], outs[cname] = g, [o.clone() for o in out]
    sub.PDL_ATTN, sub.AT_PF = False, 0
    same = {c: all(torch.equal(x, y) for x, y in zip(outs[c], outs["prod"])) for c in CONFIGS}
    ts = {c: [] for c in CONFIGS}
    for _ in range(25):
        for c in CONFIGS:
            ts[c].append(t(gs[c]))
    med = {c: statistics.median(v) for c, v in ts.items()}
    print(f"{name}: " + " | ".join(f"{c} {med[c]:.1f}us ({100 * (med[c] / med['prod'] - 1):+.1f}%) same {same[c]}"
                                   for c in CONFIGS), flush=True)
    del data, gs, outs
    torch.cuda.empty_cache()
