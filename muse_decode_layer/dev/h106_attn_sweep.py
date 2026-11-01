"""H106: verify-full attention plan sweep aimed at occupancy (H105: 192 regs, 2 CTAs/SM, 12% warps active) (H100).
    OKC_WS=decode-h106 tools/h100/run.sh --lock python muse_decode_layer/dev/h106_attn_sweep.py"""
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
flush = torch.empty(256 << 20, dtype=torch.uint8, device="cuda")


def bench(fn, reps=15):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        fn(); fn()
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    ts = []
    for _ in range(reps):
        flush.zero_()
        a, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record(); g.replay(); e.record()
        torch.cuda.synchronize()
        ts.append(1000 * a.elapsed_time(e))
    return statistics.median(ts)


empty = bench(lambda: torch.cuda._sleep(0))
PLANS = [(1, sp, bn, w, st, True, 0, e16, lz) for sp in (8, 16) for bn, w in ((128, 8), (64, 4), (64, 8), (128, 4))
         for st in (3, 4) for e16 in (False, True) for lz in (False,)]
for name, b in (("v32f", 32), ("v16f", 16)):
    data = ref.generate_input(batch=b, ctx=80000, layer="full", page=1, dist="soft", q_len=8, spread="agentic", seed=7)
    qkv = (torch.randn((b, 8, 2304), device="cuda") * 2).to(torch.bfloat16)
    d = dict(data, qkv=qkv)
    prod = sub.AT_PLANS.get(sub._at_plan_key(data["config"]))
    r0 = sub._at_run(d, prod).float().clone()
    res = [("prod", prod[1], bench(lambda: sub._at_run(d, prod)) - empty, 0.0)]
    for pl in PLANS:
        try:
            o = sub._at_run(d, ("v3", pl)).float()
            err = float((o - r0).norm() / r0.norm())
            res.append(("v3", pl, bench(lambda pl=pl: sub._at_run(d, ("v3", pl))) - empty, err))
        except Exception as exc:  # noqa: BLE001
            res.append(("v3", pl, float("inf"), -1))
    res.sort(key=lambda r: r[2])
    print(f"{name}: prod {res[[r[0] for r in res].index('prod')][2]:.1f} | best: " +
          " | ".join(f"{r[1]} {r[2]:.1f} (d {r[3]:.0e})" for r in res[:8]), flush=True)
