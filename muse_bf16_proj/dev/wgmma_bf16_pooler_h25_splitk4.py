"""H25: split-K4 two-warpgroup WGMMA partial core for pooler M=128.

This is a standalone structural gate.  It keeps H22's two warpgroups and shared
triple-buffered X ring, but restores a 128-CTA grid by slicing K four ways.  The timed
kernel includes publication of the fixed FP32 partial tensor and deliberately excludes
any split reduction, compression, or submission dispatch.
"""

import json
import os
import sys

import cupy as cp
import numpy as np
import torch

sys.path.insert(0, "tools/h100")
sys.path.insert(0, "muse_bf16_proj")
from bench import Timer
import reference
from sglang.srt.layers.quantization.unquant import _bf16_gemm_dispatch_impl


M = 128
N = 4096
K = 8192
SPLIT_K = 4
WARPGROUPS = 2
ROWS_PER_CTA = 64 * WARPGROUPS
STAGES = 3
STAGE_BYTES = M * 64 * 2
SMEM_BYTES = STAGES * STAGE_BYTES
K_PER_SPLIT = K // SPLIT_K


def wgmma_asm():
    nacc = M // 2
    d = ",".join(f"%{i}" for i in range(nacc))
    a = ",".join(f"%{nacc + i}" for i in range(4))
    outputs = ",".join(f'"+f"(acc[{i}])' for i in range(nacc))
    return (
        f'asm volatile("{{\\n.reg .pred p;\\nsetp.ne.b32 p, %{nacc + 5}, 0;\\n'
        f'wgmma.mma_async.sync.aligned.m64n{M}k16.f32.bf16.bf16 '
        f'{{{d}}}, {{{a}}}, %{nacc + 4}, p, 1, 1, 0;\\n}}\\n" '
        f': {outputs} : "r"(a0), "r"(a1), "r"(a2), "r"(a3), '
        '"l"(desc), "r"(scale_d) : "memory");'
    )


SRC = r"""
typedef unsigned int u32;
typedef unsigned long long u64;
typedef unsigned short u16;

extern __shared__ __align__(1024) unsigned char smem[];

__device__ __forceinline__ u32 smem_u32(const void* p) {
  u32 a;
  asm("{ .reg .u64 t; cvta.to.shared.u64 t, %1; cvt.u32.u64 %0, t; }"
      : "=r"(a) : "l"(p));
  return a;
}

__device__ __forceinline__ u64 desc_sw128(u32 saddr) {
  return (u64)((saddr & 0x3FFFF) >> 4) |
         ((u64)1 << 16) |
         ((u64)(1024 >> 4) << 32) |
         ((u64)1 << 62);
}

__device__ __forceinline__ u32 ldg32(const void* p) {
  u32 r;
  asm volatile("ld.global.nc.L1::no_allocate.u32 %0, [%1];"
               : "=r"(r) : "l"(p));
  return r;
}

__device__ __forceinline__ void cp_async16(u32 dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
               :: "r"(dst), "l"(src));
}
__device__ __forceinline__ void cp_commit() {
  asm volatile("cp.async.commit_group;" ::: "memory");
}
template <int NWAIT> __device__ __forceinline__ void cp_wait() {
  asm volatile("cp.async.wait_group %0;" :: "n"(NWAIT) : "memory");
}
template <int NWAIT> __device__ __forceinline__ void wg_wait() {
  asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(NWAIT) : "memory");
}

__device__ __forceinline__ void issue_x(
    u32 dst, const u16* X, int K, int k0, int tid) {
  // X[128,64] is 1,024 aligned 16-byte chunks.  Four copies/thread at 256 threads.
  for (int i = tid; i < 128 * 8; i += 256) {
    const int token = i >> 3;
    const int chunk = i & 7;
    cp_async16(dst + token * 128 + ((chunk ^ (token & 7)) << 4),
               X + (size_t)token * K + k0 + chunk * 8);
  }
}

extern "C" __global__ void __launch_bounds__(256)
pooler_wgmma_2wg_split4(const u16* __restrict__ W,
                        const u16* __restrict__ X,
                        float* __restrict__ partial, int n, int K) {
  const int tid = threadIdx.x;
  const int wg = tid >> 7;
  const int wtid = tid & 127;
  const int lane = wtid & 31;
  const int warp = wtid >> 5;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int split = blockIdx.y;
  const int row_base = blockIdx.x * 128 + wg * 64;
  const int k_per_split = K / 4;
  const int k_begin = split * k_per_split;
  const int nstage = k_per_split / 64;

  float acc[NACC];
#pragma unroll
  for (int i = 0; i < NACC; ++i) acc[i] = 0.f;

  issue_x(smem_u32(smem), X, K, k_begin, tid);
  cp_commit();
  issue_x(smem_u32(smem + STAGE_BYTES), X, K, k_begin + 64, tid);
  cp_commit();

  for (int p = 0; p < nstage; ++p) {
    if (p == nstage - 1) cp_wait<0>();
    else cp_wait<1>();
    __syncthreads();
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");

    const int k0 = k_begin + p * 64;
    const u32 stage_base = smem_u32(smem + (p % 3) * STAGE_BYTES);
    asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int kk = k0 + 16 * j;
      const int row0 = row_base + 16 * warp + g;
      const u16* w0 = W + (size_t)row0 * K + kk + 2 * t;
      const u16* w1 = W + (size_t)(row0 + 8) * K + kk + 2 * t;
      const u32 a0 = ldg32(w0);
      const u32 a1 = ldg32(w1);
      const u32 a2 = ldg32(w0 + 8);
      const u32 a3 = ldg32(w1 + 8);
      const u64 desc = desc_sw128(stage_base + 32 * j);
      const u32 scale_d = 1;
      WGMMA
    }
    asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
    wg_wait<1>();
    __syncthreads();

    if (p + 2 < nstage) {
      issue_x(smem_u32(smem + ((p + 2) % 3) * STAGE_BYTES),
              X, K, k_begin + 64 * (p + 2), tid);
      cp_commit();
    }
  }

  wg_wait<0>();
  __syncthreads();

  // D fragment: per warp rows 16w+g (+8), tokens 8q+2t (+1).
#pragma unroll
  for (int q = 0; q < 16; ++q) {
    const int token0 = 8 * q + 2 * t;
    const int row0 = row_base + 16 * warp + g;
    const size_t split_row0 = ((size_t)split * n + row0) * 128;
    const size_t split_row1 = split_row0 + (size_t)8 * 128;
    partial[split_row0 + token0] = acc[4 * q];
    partial[split_row0 + token0 + 1] = acc[4 * q + 1];
    partial[split_row1 + token0] = acc[4 * q + 2];
    partial[split_row1 + token0 + 1] = acc[4 * q + 3];
  }
}
""".replace("NACC", str(M // 2)).replace("STAGE_BYTES", str(STAGE_BYTES)).replace(
    "WGMMA", wgmma_asm()
)


module = cp.RawModule(code=SRC, options=("--std=c++17", "-arch=sm_90a"))
kernel = module.get_function("pooler_wgmma_2wg_split4")
kernel.max_dynamic_shared_size_bytes = SMEM_BYTES

generator = torch.Generator(device="cuda").manual_seed(2501)
w = (torch.randn((N, K), generator=generator, device="cuda") / (K**0.5)).to(torch.bfloat16)
data = reference.generate_input(M, "pooler", seed=2501)
x = data["x"]

probe_rows = (0, 63, 64, 127, 128, N - 1)
probe_cols = (0, 15, K // 4 - 1, K // 4, 3 * K // 4, K - 1)
for row, col in zip(probe_rows, probe_cols):
    w[row].zero_()
    w[row, col] = 1

probe_tokens = (0, 7, 8, 63, 64, M - 1)
probe_values = (8, -16, 32, -64, 128, -8)
for token, col, value in zip(probe_tokens, probe_cols, probe_values):
    x[token].zero_()
    x[token, col] = value

partial = torch.empty((SPLIT_K, N, M), dtype=torch.float32, device="cuda")


def launch():
    stream = cp.cuda.ExternalStream(torch.cuda.current_stream().cuda_stream)
    ptr = lambda tensor: np.uint64(tensor.data_ptr())
    kernel(
        (N // ROWS_PER_CTA, SPLIT_K),
        (256,),
        (ptr(w), ptr(x), ptr(partial), np.int32(N), np.int32(K)),
        shared_mem=SMEM_BYTES,
        stream=stream,
    )
    return partial


first = launch().clone()
second = launch().clone()
torch.cuda.synchronize()
core = second.sum(dim=0).T.contiguous()
final = core.to(torch.bfloat16)
ref = x.float() @ w.float().T

core_rel = float((core.double() - ref.double()).norm() / ref.double().norm())
bf16_rel = float((final.float().double() - ref.double()).norm() / ref.double().norm())
row_probe_exact = bool(torch.equal(final[:, probe_rows], x[:, probe_cols]))
token_probe_exact = True
for token, col, value in zip(probe_tokens, probe_cols, probe_values):
    expected = w[:, col] * torch.tensor(value, dtype=torch.bfloat16, device="cuda")
    token_probe_exact &= bool(torch.equal(final[token], expected))
partial_repeat_exact = bool(torch.equal(first, second))
check_ok, check_msg = reference.check_implementation(data, final, {"pooler": w})

attrs = {
    name: getattr(kernel, name, None)
    for name in (
        "num_regs",
        "local_size_bytes",
        "shared_size_bytes",
        "max_dynamic_shared_size_bytes",
    )
}
no_spill = attrs["local_size_bytes"] == 0
correctness_gate = bool(
    check_ok
    and core_rel < 1e-4
    and bf16_rel < 3e-3
    and row_probe_exact
    and token_probe_exact
    and partial_repeat_exact
    and no_spill
)

result = {
    "shape": {"m": M, "n": N, "k": K},
    "seed": 2501,
    "instruction": "wgmma.mma_async.m64n128k16.f32.bf16.bf16",
    "warpgroups_per_cta": WARPGROUPS,
    "rows_per_cta": ROWS_PER_CTA,
    "split_k": SPLIT_K,
    "cta_count": (N // ROWS_PER_CTA) * SPLIT_K,
    "warpgroup_count": (N // ROWS_PER_CTA) * SPLIT_K * WARPGROUPS,
    "k_per_split": K_PER_SPLIT,
    "x_ring_stages": STAGES,
    "wgmma_instructions_per_group": 4,
    "max_pending_wgmma_groups": 2,
    "dynamic_smem_bytes": SMEM_BYTES,
    "partial_layout": [SPLIT_K, N, M],
    "partial_bytes": partial.numel() * partial.element_size(),
    "core_fp32_rel_l2": core_rel,
    "final_bf16_rel_l2": bf16_rel,
    "official_check_ok": bool(check_ok),
    "official_check": check_msg,
    "probe_weight_rows": list(probe_rows),
    "probe_tokens": list(probe_tokens),
    "probe_cols": list(probe_cols),
    "row_probe_exact": row_probe_exact,
    "token_probe_exact": token_probe_exact,
    "partial_repeat_exact": partial_repeat_exact,
    "kernel_attributes": attrs,
    "no_spill": no_spill,
    "correctness_gate": correctness_gate,
}

os.makedirs("h100_out", exist_ok=True)
output_path = "h100_out/bf16_h25_wgmma_splitk4.json"
if not correctness_gate:
    print(json.dumps(result, indent=2, sort_keys=True), flush=True)
    with open(output_path, "w") as f:
        json.dump(result, f, indent=2, sort_keys=True)
    raise SystemExit("H25 correctness/resource gate failed")

baseline = lambda: _bf16_gemm_dispatch_impl(x, w, None)
timer = Timer(64)
core_us, cublas_us, paired_speedup = timer.paired(launch, baseline)
result["timing"] = {
    "method": "bench.Timer(64), paired alternating order, cold L2",
    "timed_scope": "single split-K4 WGMMA launch including FP32 partial stores; no reduction",
    "partial_core_us": core_us,
    "cublas_us": cublas_us,
    "paired_cublas_over_core": paired_speedup,
    "core_budget_us": 16.0,
    "budget_margin_us": 16.0 - core_us,
}
result["performance_gate_le_16us"] = core_us <= 16.0

print(json.dumps(result, indent=2, sort_keys=True), flush=True)
with open(output_path, "w") as f:
    json.dump(result, f, indent=2, sort_keys=True)
