"""H126: vendor fi_trtllm_moe_finalize_with_rmsnorm_cutedsl's forward_cute_dsl (fused unpermute+RMSNorm+
weighted-sum, weight_first=True matching our own "scale in G2's epilogue, normalize+combine in
finalize_kernel" convention) timed vs our _launch_fin alone. Caveat: not perfectly fair -- our design
fuses the per-channel gain scale into G2's epilogue (zero extra kernel), so this compares vendor's ONE
kernel (does strictly more: unpermute+scale+normalize+combine) against our finalize_kernel ALONE.
    OKC_WS=decode-h126 tools/h100/run.sh --lock python muse_decode_layer/dev/h126_trtllm_finalize.py"""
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
    from sglang.kernels.ops.muse_spark_v12.fused_post_expert_norm_weighted_sum_trtllm import (
        FusedPostExpertNormWeightedSumTRTLLM,
    )
    HAVE = True
except Exception as exc:  # noqa: BLE001
    print("vendor import FAILED:", repr(exc))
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


TOP_K, H = sub.TOP_K, sub.D_EXPERT
gain = state["post_expert_gain"]   # already 1+weight, matches rms_norm_weight's documented convention
print("post_expert_gain shape/dtype:", gain.shape, gain.dtype, flush=True)

if HAVE:
    op = FusedPostExpertNormWeightedSumTRTLLM(topk=TOP_K, hidden_dim=H, eps=float(sub.RMS_EPS), weight_first=True)

for T in (1, 8, 16, 256):
    m = T * TOP_K
    gemm2_output = (torch.randn((m, H), device=dev) * 0.1).to(torch.bfloat16)
    expert_weights = torch.rand((T, TOP_K), device=dev) + 0.1
    expert_weights = (expert_weights / expert_weights.sum(-1, keepdim=True)).contiguous()
    perm_idx = torch.arange(m, device=dev, dtype=torch.int32).view(T, TOP_K).contiguous()
    output_vendor = torch.zeros((T, H), device=dev, dtype=torch.bfloat16)

    # Our own path: ss = sum-of-squares of the (already gain-scaled) y, computed as if G2's epilogue
    # had run; then finalize_kernel does rsqrt(ss/H+eps)*tw*y. Build matching inputs for a direct call.
    y_scaled = gemm2_output.float() * gain.float()   # emulate G2's epilogue gain-scale
    ss = y_scaled.pow(2).sum(-1)   # [m], what G2 would have written
    # local ids 0..TOP_K-1 repeating per token, start=0: finalize_kernel's "l = ids[p]-start" then
    # selects every slot (dense local range [0, TOP_K)), matching perm_idx's dense layout above.
    ids = (torch.arange(T * TOP_K, device=dev, dtype=torch.int32) % TOP_K).contiguous()
    start_t = torch.zeros(1, dtype=torch.int32, device=dev)
    tw = expert_weights.view(-1).contiguous()
    b = {"y": y_scaled.contiguous(), "ss": ss.contiguous(), "out": torch.zeros((T, H), dtype=torch.bfloat16, device=dev)}
    x_dummy = torch.empty((T, 1), device=dev)   # _launch_fin only reads x.shape[0] for the grid size
    inp = (x_dummy, ids, tw, start_t)

    def run_ours():
        sub._launch_fin(state["mw"], inp, b)
        return b["out"]

    our_out = run_ours().clone()
    our_us = t(run_ours)
    line = f"T{T} (m={m}): ours(finalize only) {our_us:.2f} us"
    if HAVE:
        def run_vendor():
            op.forward_cute_dsl(gemm2_output, expert_weights.view(-1), perm_idx.view(-1), gain, output_vendor)
            return output_vendor
        try:
            v_out = run_vendor().clone()
            v_us = t(run_vendor)
            err = (v_out.float() - our_out.float()).abs().max().item() / our_out.float().abs().max().item()
            line += (f" | vendor(unpermute+scale+norm+combine) {v_us:.2f} us "
                     f"delta_vs_ours_finalize_only {100*(v_us/our_us-1):+.1f}% err {err:.1e}")
        except Exception as exc:  # noqa: BLE001
            line += f" | vendor FAILED {exc!r}"
    print(line, flush=True)

print("--- debug dump for T=1 ---", flush=True)
T = 1
m = T * TOP_K
torch.manual_seed(0)
gemm2_output = (torch.randn((m, H), device=dev) * 0.1).to(torch.bfloat16)
expert_weights = torch.rand((T, TOP_K), device=dev) + 0.1
expert_weights = (expert_weights / expert_weights.sum(-1, keepdim=True)).contiguous()
perm_idx = torch.arange(m, device=dev, dtype=torch.int32).view(T, TOP_K).contiguous()
output_vendor = torch.zeros((T, H), device=dev, dtype=torch.bfloat16)
if HAVE:
    op.forward_cute_dsl(gemm2_output, expert_weights.view(-1), perm_idx.view(-1), gain, output_vendor)
    print("vendor out[0,:8]:", output_vendor[0, :8].tolist(), flush=True)
    print("vendor out abs max/mean:", output_vendor.abs().max().item(), output_vendor.abs().mean().item(), flush=True)
    native_out = torch.zeros((T, H), device=dev, dtype=torch.bfloat16)
    op.forward_native(gemm2_output, expert_weights.view(-1), perm_idx.view(-1), gain, native_out)
    print("native out[0,:8]:", native_out[0, :8].tolist(), flush=True)
    err_native = (output_vendor.float() - native_out.float()).abs().max().item() / native_out.float().abs().max().item()
    print("vendor vs native (same-API pair) err:", err_native, flush=True)
