"""H125: vendor norm_fp4_quant's run_normed (RMSNorm-only, no FP4) vs our _pre_expert_norm, isolated
timing + correctness (coordinator ask: check it against our pre-expert rmsnorm / ffn boundary glue;
H110 bounds glue removal at 1-5 us/kernel, so only a credible isolated win is worth an in-layer A/B).
    OKC_WS=decode-h125 tools/h100/run.sh --lock python muse_decode_layer/dev/h125_norm_fp4_quant.py"""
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
sub = load("muse_decode_layer/dev/h100_compose.py", "submission")
sub.BENCH_D19 = sub.CALIB_ROUTING = False
state = sub.prepare(ref.generate_weights(ref.WEIGHTS_SEED))
dev = "cuda"

try:
    from sglang.kernels.ops.muse_spark_v12 import norm_fp4_quant as nfq
    HAVE = True
except Exception as exc:  # noqa: BLE001
    print("vendor norm_fp4_quant import FAILED:", repr(exc))
    HAVE = False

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


w = state["pre_expert_gain"]   # already (1 + weight), FP32, per _rmsnorm_rows_kernel's docstring
print("pre_expert_gain shape/dtype:", w.shape, w.dtype, flush=True)

for T in (1, 8, 16):
    x = torch.randn((T, sub.D_EXPERT), device=dev, dtype=torch.bfloat16)
    our_out = sub._pre_expert_norm(x, state)
    ref_fp64 = x.double()
    ref_normed_then_scale = (ref_fp64 * torch.rsqrt(ref_fp64.pow(2).mean(-1, keepdim=True) + sub.RMS_EPS) * w.double())
    our_err = (our_out.double() - ref_normed_then_scale).abs().max().item() / ref_normed_then_scale.abs().max().item()
    our_us = t(lambda: sub._pre_expert_norm(x, state))
    line = f"T{T}: ours {our_us:.2f} us (err vs normalize-then-scale {our_err:.1e})"
    if HAVE:
        w_bf16 = w.to(torch.bfloat16)   # vendor API expects the weight at the same dtype as x per its signature
        try:
            _, _, _, normed = nfq._fused_norm_fp4_quant_jit(
                x.contiguous(), w_bf16, float(sub.RMS_EPS), 1.0, quantize=False, want_normed=True)
            err_normed_then_scale = (normed.double() - ref_normed_then_scale).abs().max().item() / ref_normed_then_scale.abs().max().item()
            ref_scale_then_normed = x.double() * w.double()
            ref_scale_then_normed = ref_scale_then_normed * torch.rsqrt(
                ref_scale_then_normed.pow(2).mean(-1, keepdim=True) + sub.RMS_EPS)
            err_scale_then_normed = (normed.double() - ref_scale_then_normed).abs().max().item() / ref_scale_then_normed.abs().max().item()
            v_us = t(lambda: nfq._fused_norm_fp4_quant_jit(
                x.contiguous(), w_bf16, float(sub.RMS_EPS), 1.0, quantize=False, want_normed=True))
            line += (f" | vendor {v_us:.2f} us delta {100*(v_us/our_us-1):+.1f}% "
                     f"err_vs_normalize-then-scale(ours) {err_normed_then_scale:.1e} "
                     f"err_vs_scale-then-normalize(theirs?) {err_scale_then_normed:.1e}")
        except Exception as exc:  # noqa: BLE001
            line += f" vendor FAILED {exc!r}"
    print(line, flush=True)
