"""Router GEMV probe on the H100: Triton FP32 split-K plans vs cuBLAS F.linear, CUDA graphs, cold L2 (read flush).
    tools/h100/run.sh flock /tmp/okc_gpu.lock python muse_decode_layer/dev/probe_router.py"""
import importlib.util
import statistics
import sys

import torch
import torch.nn.functional as F

spec = importlib.util.spec_from_file_location("submission", "muse_decode_layer/submission.py")
sub = importlib.util.module_from_spec(spec)
sys.modules["submission"] = sub
spec.loader.exec_module(sub)
flush = torch.ones(64 << 20, dtype=torch.int32, device="cuda")
out = torch.empty((), dtype=torch.int64, device="cuda")


def bench(fn, reps=50):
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
        torch.sum(flush, 0, out=out)
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record(); g.replay(); b.record()
        torch.cuda.synchronize()
        ts.append(1000 * a.elapsed_time(b))
    return statistics.median(ts)


empty = bench(lambda: torch.zeros(1, device="cuda"))
w = torch.randn((256, 8192), device="cuda") * 0.05
state = {"router": w, "router_plan": None, "router_dot_plan": None}
hi = w.to(torch.bfloat16)
lo = (w - hi.float()).to(torch.bfloat16)
hi_t, lo_t = hi.t().contiguous(), lo.t().contiguous()


def hilo(x):
    o = torch.mm(x, hi_t, out_dtype=torch.float32)
    o += torch.mm(x, lo_t, out_dtype=torch.float32)
    return o


for tokens in (8,):
    x = torch.randn((tokens, 8192), device="cuda")
    if tokens > 8:
        x = x.to(torch.bfloat16)
    ref = x.double() @ w.double().T
    base = (lambda: hilo(x)) if tokens > 8 else (lambda: F.linear(x, w))
    eb = float((base().double() - ref).norm() / ref.norm())
    line = [f"T{tokens}: cublas {bench(base) - empty:.1f}/{eb:.0e}"]
    for plan in ((16, 128, 8), (8, 128, 8), (8, 128, 16), (16, 64, 16), (4, 256, 8), (8, 256, 4), (8, 64, 32), (4, 128, 32)):
        state["router_plan"] = plan
        o = sub._router_fp32(x, state)
        err = float((o.double() - ref).norm() / ref.norm())
        line.append(f"{plan}={bench(lambda: sub._router_fp32(x, state)) - empty:.1f}/{err:.0e}")
    print(" ".join(line), flush=True)
state["router_hl"] = torch.cat([w.to(torch.bfloat16), (w - w.to(torch.bfloat16).float()).to(torch.bfloat16)], 1).contiguous()
for tokens in (16, 32):
    x = torch.randn((tokens, 8192), device="cuda").to(torch.bfloat16)
    ref = x.double() @ w.double().T
    line = [f"dot T{tokens}: cublas-hilo {bench(lambda: hilo(x)) - empty:.1f}"]
    for plan in ((16, 128, 8), (16, 128, 16), (16, 256, 8), (32, 128, 8), (16, 64, 16), (32, 64, 16), (64, 128, 16)):
        state["router_dot_plan"] = plan
        o = sub._router_hilo(x, state)
        err = float((o.double() - ref).norm() / ref.norm())
        line.append(f"{plan}={bench(lambda: sub._router_hilo(x, state)) - empty:.1f}/{err:.0e}")
    print(" ".join(line), flush=True)
print(f"(times net of a 1-kernel graph: {empty:.1f} us)")
