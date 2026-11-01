"""H113: vendor router_gemm (sglang.kernels.ops.muse_spark_v12) vs our _router_fp32 Triton GEMV at
T<=8 (gap_theory: router is 6% of the ln gap, 8.5-12.6 us vs a 3.5 us floor). Isolated timing + error
only (AGENTS.md "untested cheap checks" backlog line); integration is a separate step if this wins.
    OKC_WS=decode-h113 tools/h100/run.sh --lock python muse_decode_layer/dev/h113_router_gemm.py"""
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
sub = load("muse_decode_layer/dev/h111_wip.py", "submission")
sub.BENCH_D19 = sub.CALIB_ROUTING = sub.ROUTER_TUNE = False
state = sub.prepare(ref.generate_weights(ref.WEIGHTS_SEED))
dev = "cuda"

try:
    from sglang.kernels.ops.muse_spark_v12 import router_gemm as rg
    HAVE = True
except Exception as exc:  # noqa: BLE001
    print("vendor router_gemm import FAILED:", repr(exc))
    HAVE = False

K, N = sub.HIDDEN, sub.N_EXPERTS
w_nk = state["router"]
print("w_nk shape/dtype/contig:", w_nk.shape, w_nk.dtype, w_nk.is_contiguous(), flush=True)
w = w_nk.t().contiguous()   # router_gemm wants [K, N]; ours is stored [N, K]
print("w (K,N) shape/contig:", w.shape, w.is_contiguous(), flush=True)
flush = torch.empty(512 << 20, dtype=torch.uint8, device=dev)


def t(fn, n=50):
    fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(n):
        flush.zero_()
        a, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record(); fn(); e.record()
        torch.cuda.synchronize()
        ts.append(1000 * a.elapsed_time(e))
    return statistics.median(ts)


for T in (1, 8):
    x = torch.randn((T, K), device=dev, dtype=torch.float32)
    ref_out = x @ w_nk.t()
    our = sub._router_fp32(x, state)
    our_err = (our - ref_out).abs().max().item() / ref_out.abs().max().item()
    our_us = t(lambda: sub._router_fp32(x, state))
    line = f"T{T}: ours {our_us:.2f} us (err {our_err:.1e})"
    if HAVE:
        supported = rg.router_gemm_supported(x, w)
        line += f" | vendor supported={supported}"
        if supported:
            try:
                v_out = rg.router_gemm(x, w)
                v_err = (v_out - ref_out).abs().max().item() / ref_out.abs().max().item()
                v_us = t(lambda: rg.router_gemm(x, w))
                line += f" vendor {v_us:.2f} us (err {v_err:.1e}) delta {100*(v_us/our_us-1):+.1f}%"
            except Exception as exc:  # noqa: BLE001
                line += f" vendor FAILED {exc!r}"
    print(line, flush=True)
