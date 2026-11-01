"""H104: does the straight-line sliding kernel ("slide") beat v3 at the verify sliding shapes (q_len 8)? (H100)
    OKC_WS=decode-h104 tools/h100/run.sh --lock python muse_decode_layer/dev/h104_attn_slide.py"""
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


def bench(fn, reps=30):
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
for name, b, L in (("v1s", 1, 8), ("v16s", 16, 8), ("v32s", 32, 8), ("d16s", 16, 1), ("d32s", 32, 1)):
    data = ref.generate_input(batch=b, ctx=80000, layer="sliding", page=1, dist="soft", q_len=L,
                              spread="agentic" if b > 1 else "fixed", seed=7)
    qkv = (torch.randn((b, L, 2304), device="cuda") * 2).to(torch.bfloat16)
    d = dict(data, qkv=qkv)
    prod = sub.AT_PLANS.get(sub._at_plan_key(data["config"]))
    ref_out = sub._at_run(d, prod).float().clone() if prod else None
    cells = [f"prod {prod} {bench(lambda: sub._at_run(d, prod)) - empty:.1f}" if prod else "prod none"]
    for plan in ((64, 4, 1), (128, 4, 1), (128, 8, 1), (256, 8, 1), (64, 8, 1)):
        try:
            out = sub._at_run(d, ("slide", plan)).float()
            err = float((out - ref_out).norm() / ref_out.norm()) if ref_out is not None else 0.0
            cells.append(f"slide{plan} {bench(lambda plan=plan: sub._at_run(d, ('slide', plan))) - empty:.1f} (d {err:.0e})")
        except Exception as exc:  # noqa: BLE001
            cells.append(f"slide{plan} {type(exc).__name__}: {str(exc)[:60]}")
    print(f"{name}: " + " | ".join(cells), flush=True)
