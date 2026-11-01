"""H112 gate-1 re-check (peer review): ncu bank-conflict counters for the dequant_bw kernel's smem
write pattern. Single config (WARPS=4, 2 CTAs/SM) for a clean ncu report.
    OKC_WS=decode-h112ncu tools/h100/run.sh --lock python muse_decode_layer/dev/h112b_ncu.py"""
import sys

import cupy as cp
import numpy as np
import torch

sys.path.insert(0, "muse_decode_layer")

SRC = r"""
typedef unsigned int u32;
struct alignas(16) U4 { u32 x, y, z, w; };
__device__ __forceinline__ u32 smem_u32(const void* p) {
  u32 a;
  asm("{ .reg .u64 t; cvta.to.shared.u64 t, %1; cvt.u32.u64 %0, t; }" : "=r"(a) : "l"(p));
  return a;
}
__device__ __forceinline__ u32 prmt0(u32 a, u32 sel) {
  u32 d;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(0u), "r"(sel));
  return d;
}
__device__ __forceinline__ u32 bmul(u32 a, u32 b) {
  u32 d;
  asm("fma.rn.bf16x2 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(0x80008000u));
  return d;
}
__device__ __forceinline__ void st128(u32 a, u32 x, u32 y, u32 z, u32 w) {
  asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};" :: "r"(a), "r"(x), "r"(y), "r"(z), "r"(w) : "memory");
}
__device__ __forceinline__ U4 ld128(u32 a) {
  U4 r;
  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "r"(a));
  return r;
}

template <int WARPS, int ITERS>
__global__ __launch_bounds__(WARPS * 32) void dequant_bw(const U4* __restrict__ g_src, u32* __restrict__ g_sink) {
  extern __shared__ char smem[];
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const u32 src_base = smem_u32(smem) + lane * 16;
  const u32 dst_base = smem_u32(smem) + 8192 + warp * 32 * 64 + lane * 64;
  if (threadIdx.x < 256) ((U4*)(smem))[threadIdx.x] = g_src[threadIdx.x];
  __syncthreads();
  const u32 s_lo = 0x70007000u, s_hi = 0x70007000u;
  u32 sink = 0;
#pragma unroll 1
  for (int it = 0; it < ITERS; ++it) {
    const int slot = it & 15;
    const U4 w = ld128(src_base + slot * 512);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const u32 q = (j == 0) ? w.x : (j == 1) ? w.y : (j == 2) ? w.z : w.w;
      u32 a0 = q & 0x81C081C0u;
      u32 a1 = (q << 3) & 0x81C081C0u;
      u32 a2 = ((q << 6) & 0x01C001C0u) | ((q << 2) & 0x80008000u);
      u32 a3 = ((q >> 3) & 0x01C001C0u) | ((q << 1) & 0x80008000u);
      a0 = bmul(a0, s_lo);
      a2 = bmul(a2, s_lo);
      a1 = bmul(a1, s_hi);
      a3 = bmul(a3, s_hi);
      st128(dst_base + j * 16, a0, a1, a2, a3);
      sink ^= a0 ^ a1 ^ a2 ^ a3;
    }
  }
  if (sink == 0x12345678u) g_sink[threadIdx.x] = sink;
}
"""

dev = "cuda"
ITERS = 1 << 12
WARPS = 4
mod = cp.RawModule(code=SRC, options=("--std=c++17",), name_expressions=[f"dequant_bw<{WARPS}, {ITERS}>"])
fn = mod.get_function(f"dequant_bw<{WARPS}, {ITERS}>")
g_src4 = torch.randint(0, 256, (256 * 16,), dtype=torch.uint8, device=dev)
g_sink = torch.zeros(512, dtype=torch.int32, device=dev)
SMEM = 8192 + 32 * 64 * 4
sms = torch.cuda.get_device_properties(0).multi_processor_count
grid = sms * 2
args = (np.uint64(g_src4.data_ptr()), np.uint64(g_sink.data_ptr()))
fn((grid,), (WARPS * 32,), args, shared_mem=SMEM)
torch.cuda.synchronize()
print("warmup done, launching the profiled kernel once", flush=True)
fn((grid,), (WARPS * 32,), args, shared_mem=SMEM)
torch.cuda.synchronize()
print("done", flush=True)
