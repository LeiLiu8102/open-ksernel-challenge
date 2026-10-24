"""H17: standalone uncompressed BF16 m64n128 WGMMA, pooler M=128, fixed split-K=2.

This is deliberately only a correctness/fragment-layout harness.  It is not imported by the
submission and does not contain the 12-bit format or any whole-submission dispatch.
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
SPLIT_K = 2


def wgmma_asm():
    nacc = M // 2
    d = ",".join(f"%{i}" for i in range(nacc))
    a = ",".join(f"%{nacc + i}" for i in range(4))
    outputs = ",".join(f'"+f"(acc[{i}])' for i in range(nacc))
    return (
        f'asm volatile("{{\\n.reg .pred p;\\nsetp.ne.b32 p, %{nacc + 5}, 0;\\n'
        f'wgmma.mma_async.sync.aligned.m64n{M}k16.f32.bf16.bf16 '
        f'{{{d}}}, {{{a}}}, %{nacc + 4}, p, 1, 1, 0;\\n}}\\n" '
        f': {outputs} : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc), "r"(scale_d));'
    )


SRC = r"""
typedef unsigned int u32;
typedef unsigned long long u64;
typedef unsigned short u16;
struct alignas(16) U4 { u32 x, y, z, w; };

extern __shared__ __align__(1024) unsigned char smem[];

__device__ __forceinline__ u32 smem_u32(const void* p) {
  u32 a;
  asm("{ .reg .u64 t; cvta.to.shared.u64 t, %1; cvt.u32.u64 %0, t; }"
      : "=r"(a) : "l"(p));
  return a;
}

__device__ __forceinline__ u64 desc_sw128(u32 saddr) {
  // 128-byte swizzle.  SBO=1024 B advances by one atom of 8 token rows.
  return (u64)((saddr & 0x3FFFF) >> 4) |
         ((u64)1 << 16) |
         ((u64)(1024 >> 4) << 32) |
         ((u64)1 << 62);
}

extern "C" __global__ void __launch_bounds__(128)
pooler_wgmma_split2(const u16* __restrict__ W, const u16* __restrict__ X,
                    float* __restrict__ partial, int n, int K) {
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int split = blockIdx.y;
  const int row_base = blockIdx.x * 64;
  const int k_per_split = K / 2;
  const int k_begin = split * k_per_split;
  const int k_end = k_begin + k_per_split;

  float acc[NACC];
#pragma unroll
  for (int i = 0; i < NACC; ++i) acc[i] = 0.f;

  for (int k0 = k_begin; k0 < k_end; k0 += 64) {
    // X is [128, K].  One 16-byte chunk of each row is XOR-swizzled within an 8-row atom.
    for (int i = tid; i < 128 * 8; i += 128) {
      const int token = i >> 3;
      const int chunk = i & 7;
      *(U4*)(smem + token * 128 + ((chunk ^ (token & 7)) << 4)) =
          *(const U4*)(X + (size_t)token * K + k0 + chunk * 8);
    }
    __syncthreads();
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");

#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int kk = k0 + 16 * j;
      const int row0 = row_base + 16 * warp + g;
      const u16* w0 = W + (size_t)row0 * K + kk + 2 * t;
      const u16* w1 = W + (size_t)(row0 + 8) * K + kk + 2 * t;
      const u32 a0 = *(const u32*)w0;
      const u32 a1 = *(const u32*)w1;
      const u32 a2 = *(const u32*)(w0 + 8);
      const u32 a3 = *(const u32*)(w1 + 8);
      const u64 desc = desc_sw128(smem_u32(smem) + 32 * j);
      const u32 scale_d = 1;
      asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
      WGMMA
      asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
      asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
    }
    __syncthreads();
  }

  // D fragment: per warp rows 16w+g (+8), tokens 8q+2t (+1).
#pragma unroll
  for (int q = 0; q < 16; ++q) {
    const int token0 = 8 * q + 2 * t;
    const int row0 = row_base + 16 * warp + g;
    partial[((size_t)split * n + row0) * 128 + token0] = acc[4 * q];
    partial[((size_t)split * n + row0) * 128 + token0 + 1] = acc[4 * q + 1];
    partial[((size_t)split * n + row0 + 8) * 128 + token0] = acc[4 * q + 2];
    partial[((size_t)split * n + row0 + 8) * 128 + token0 + 1] = acc[4 * q + 3];
  }
}

extern "C" __global__ void reduce_split2(const float* __restrict__ partial,
                                          u16* __restrict__ out, int n) {
  const size_t e = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  const size_t total = (size_t)n * 128;
  if (e >= total) return;
  const int token = e / n;
  const int row = e - (size_t)token * n;
  const float v = partial[(size_t)row * 128 + token] +
                  partial[((size_t)n + row) * 128 + token];
  u16 h;
  asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(h) : "f"(v));
  out[e] = h;
}
"""


src = SRC.replace("WGMMA", wgmma_asm()).replace("NACC", str(M // 2))
module = cp.RawModule(code=src, options=("--std=c++17", "-arch=sm_90a"))
wgmma = module.get_function("pooler_wgmma_split2")
reduce = module.get_function("reduce_split2")

generator = torch.Generator(device="cuda").manual_seed(1701)
w = (torch.randn((N, K), generator=generator, device="cuda") / (K**0.5)).to(torch.bfloat16)
data = reference.generate_input(M, "pooler", seed=1701)
x = data["x"]

# Exact probes span row tiles, warps, both K splits, and the final element.
probe_rows = (0, 15, 16, 63, 64, N - 1)
probe_cols = (0, 15, K // 2 - 1, K // 2, K - 16, K - 1)
for row, col in zip(probe_rows, probe_cols):
    w[row].zero_()
    w[row, col] = 1

# Official-style one-hot input probes (power-of-two values) also span the two K halves.
probe_tokens = (0, 7, 8, 63, 64, M - 1)
probe_values = (8, -16, 32, -64, 128, -8)
for token, col, value in zip(probe_tokens, probe_cols, probe_values):
    x[token].zero_()
    x[token, col] = value

partial = torch.empty((SPLIT_K, N, M), dtype=torch.float32, device="cuda")
out = torch.empty((M, N), dtype=torch.bfloat16, device="cuda")


def launch():
    stream = cp.cuda.ExternalStream(torch.cuda.current_stream().cuda_stream)
    ptr = lambda tensor: np.uint64(tensor.data_ptr())
    with stream:
        wgmma((N // 64, SPLIT_K), (128,),
               (ptr(w), ptr(x), ptr(partial), np.int32(N), np.int32(K)),
               shared_mem=M * 128)
        reduce(((M * N + 255) // 256,), (256,),
               (ptr(partial), ptr(out), np.int32(N)))
    return out


first = launch().clone()
second = launch().clone()
torch.cuda.synchronize()
ref = x.float() @ w.float().T
core = partial.sum(0).T
core_rel = float((core.double() - ref.double()).norm() / ref.double().norm())
bf16_rel = float((second.float().double() - ref.double()).norm() / ref.double().norm())
row_probe_exact = bool(torch.equal(second[:, probe_rows], x[:, probe_cols]))
token_probe_exact = True
for token, col, value in zip(probe_tokens, probe_cols, probe_values):
    expected = (w[:, col] * torch.tensor(value, dtype=torch.bfloat16, device="cuda"))
    token_probe_exact &= bool(torch.equal(second[token], expected))
repeat_exact = bool(torch.equal(first, second))
check_ok, check_msg = reference.check_implementation(data, second, {"pooler": w})

attrs = {
    name: getattr(wgmma, name, None)
    for name in ("num_regs", "local_size_bytes", "shared_size_bytes", "max_dynamic_shared_size_bytes")
}
no_spill = attrs["local_size_bytes"] == 0

# Same input and weight, official cuBLAS dispatch, alternating order, cold L2 before every replay.
baseline = lambda: _bf16_gemm_dispatch_impl(x, w, None)
timer = Timer(40)
ours_us, cublas_us, paired_speedup = timer.paired(launch, baseline)
margin_pct = 100.0 * (cublas_us - ours_us) / cublas_us
correctness_gate = bool(check_ok and core_rel < 1e-4 and bf16_rel < 3e-3 and
                        row_probe_exact and token_probe_exact and repeat_exact and no_spill)
performance_gate = margin_pct >= 5.0
result = {
    "shape": {"m": M, "n": N, "k": K},
    "instruction": "wgmma.mma_async.m64n128k16.f32.bf16.bf16",
    "split_k": SPLIT_K,
    "core_fp32_rel_l2": core_rel,
    "final_bf16_rel_l2": bf16_rel,
    "official_check_ok": bool(check_ok),
    "official_check": check_msg,
    "probe_weight_rows": list(probe_rows),
    "probe_tokens": list(probe_tokens),
    "probe_cols": list(probe_cols),
    "row_probe_exact": row_probe_exact,
    "token_probe_exact": token_probe_exact,
    "repeat_exact": repeat_exact,
    "no_spill": no_spill,
    "kernel_attributes": attrs,
    "timing": {
        "method": "bench.Timer(40), paired alternating order, cold L2",
        "wgmma_split2_us": ours_us,
        "cublas_us": cublas_us,
        "paired_speedup": paired_speedup,
        "margin_pct": margin_pct,
    },
    "correctness_gate": correctness_gate,
    "performance_gate_5pct": performance_gate,
}
print(json.dumps(result, indent=2, sort_keys=True), flush=True)
os.makedirs("h100_out", exist_ok=True)
with open("h100_out/bf16_h17_wgmma.json", "w") as f:
    json.dump(result, f, indent=2, sort_keys=True)

if not correctness_gate:
    raise SystemExit("H17 correctness gate failed")
