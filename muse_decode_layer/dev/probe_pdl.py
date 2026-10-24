"""Per-kernel cost of a dependent chain in a CUDA graph (cold L2), plain vs PDL (Triton launch_pdl + gdc_wait).
    tools/h100/run.sh flock /tmp/okc_gpu.lock python muse_decode_layer/dev/probe_pdl.py"""
import statistics

import torch
import triton
import triton.language as tl


@triton.jit
def step(x_ptr, y_ptr, N: tl.constexpr, PDL: tl.constexpr):
    if PDL:
        tl.extra.cuda.gdc_wait()
    i = tl.program_id(0) * 1024 + tl.arange(0, 1024)
    v = tl.load(x_ptr + i, mask=i < N)
    if PDL:
        tl.extra.cuda.gdc_launch_dependents()
    tl.store(y_ptr + i, v * 1.0001 + 1.0, mask=i < N)


flush = torch.ones(64 << 20, dtype=torch.int32, device="cuda")
fo = torch.empty((), dtype=torch.int64, device="cuda")


def bench(fn, reps=40):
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
        torch.sum(flush, 0, out=fo)
        a, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record(); g.replay(); e.record()
        torch.cuda.synchronize()
        ts.append(1000 * a.elapsed_time(e))
    return statistics.median(ts)


for n_elem, grid in ((8192, 8), (1 << 20, 1024)):
    bufs = [torch.zeros(n_elem, device="cuda") for _ in range(2)]
    for pdl in (False, True):
        res = []
        for chain in (1, 4, 16):
            def fn():
                for c in range(chain):
                    step[(grid,)](bufs[c % 2], bufs[(c + 1) % 2], N=n_elem, PDL=pdl, launch_pdl=pdl)
            res.append(bench(fn))
        per = (res[2] - res[1]) / 12
        print(f"n={n_elem} grid={grid} pdl={pdl}: chain 1/4/16 = {res[0]:.1f}/{res[1]:.1f}/{res[2]:.1f} us -> {per:.2f} us per extra kernel", flush=True)
