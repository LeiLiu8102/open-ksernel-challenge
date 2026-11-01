"""H112 gate-1 re-check (b): fix the bank-conflict in h112_dequant_bw.py's smem write. ncu confirmed
(h112b_ncu.py) the original per-lane v4 store at stride 64B hits ~48 conflict-replays per shared-store
instruction (lane L and L+16 alias the same 4-bank window). Fix: scalar st.shared.u32 per (j, component)
with lane-major interleaving, so for any fixed (j, component) the 32 lanes address 32 consecutive words
(one per bank) -- the standard conflict-free pattern.
    OKC_WS=decode-h112c tools/h100/run.sh --lock python muse_decode_layer/dev/h112c_dequant_bw_fix.py"""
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
__device__ __forceinline__ u32 bmul(u32 a, u32 b) {
  u32 d;
  asm("fma.rn.bf16x2 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(0x80008000u));
  return d;
}
__device__ __forceinline__ void st32(u32 a, u32 x) {
  asm volatile("st.shared.u32 [%0], %1;" :: "r"(a), "r"(x) : "memory");
}
__device__ __forceinline__ U4 ld128(u32 a) {
  U4 r;
  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "r"(a));
  return r;
}

// Conflict-free layout: warp's dst region is 4 j-slots x 4 components x 32 lanes x 4B = 2048B.
// Address(lane, j, c) = warp_dst + ((j*4+c)*32 + lane)*4. For any fixed (j,c) the 32 lanes hit 32
// consecutive words (one full bank cycle, zero conflicts) instead of the old lane*64B stride.
template <int WARPS, int ITERS>
__global__ __launch_bounds__(WARPS * 32) void dequant_bw_fix(const U4* __restrict__ g_src, u32* __restrict__ g_sink) {
  extern __shared__ char smem[];
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const u32 src_base = smem_u32(smem) + lane * 16;
  const u32 dst_warp_base = smem_u32(smem) + 8192 + warp * 2048;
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
      st32(dst_warp_base + ((j * 4 + 0) * 32 + lane) * 4, a0);
      st32(dst_warp_base + ((j * 4 + 1) * 32 + lane) * 4, a1);
      st32(dst_warp_base + ((j * 4 + 2) * 32 + lane) * 4, a2);
      st32(dst_warp_base + ((j * 4 + 3) * 32 + lane) * 4, a3);
      sink ^= a0 ^ a1 ^ a2 ^ a3;
    }
  }
  if (sink == 0x12345678u) g_sink[threadIdx.x] = sink;
}
"""


def main():
    dev = "cuda"
    ITERS = 1 << 16
    WARP_OPTS = (1, 2, 4)
    name_exprs = [f"dequant_bw_fix<{w}, {ITERS}>" for w in WARP_OPTS]
    mod = cp.RawModule(code=SRC, options=("--std=c++17",), name_expressions=name_exprs)
    g_src4 = torch.empty(256 * 16, dtype=torch.uint8, device=dev)
    g_src4.copy_(torch.randint(0, 256, (256 * 16,), dtype=torch.uint8, device=dev))
    g_sink = torch.zeros(512, dtype=torch.int32, device=dev)
    SMEM = 8192 + 4 * 2048   # src window 8KB + dst region for up to 4 warps x 2048B
    sms = torch.cuda.get_device_properties(0).multi_processor_count
    print(f"sms={sms} ITERS={ITERS} SMEM={SMEM}", flush=True)
    for WARPS in WARP_OPTS:
        for CTAS_PER_SM in (1, 2, 3):
            fn = mod.get_function(f"dequant_bw_fix<{WARPS}, {ITERS}>")
            grid = sms * CTAS_PER_SM
            a, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            args = (np.uint64(g_src4.data_ptr()), np.uint64(g_sink.data_ptr()))
            fn((grid,), (WARPS * 32,), args, shared_mem=SMEM)
            torch.cuda.synchronize()
            a.record()
            for _ in range(5):
                fn((grid,), (WARPS * 32,), args, shared_mem=SMEM)
            e.record()
            torch.cuda.synchronize()
            us = a.elapsed_time(e) * 1000 / 5
            lanes_total = grid * WARPS * 32
            values = lanes_total * ITERS * 32
            bytes_in = lanes_total * ITERS * 16
            bytes_out = lanes_total * ITERS * 64
            tb_in = bytes_in / (us * 1e-6) / 1e12
            tb_out = bytes_out / (us * 1e-6) / 1e12
            clk = 1.98e9
            values_per_clk_per_sm = values / (us * 1e-6) / clk / sms
            print(f"WARPS={WARPS} CTAS/SM={CTAS_PER_SM} grid={grid}: {us:.1f} us/iter-batch "
                  f"| {tb_in:.2f} TB/s in (quant) {tb_out:.2f} TB/s out (bf16) "
                  f"| {values_per_clk_per_sm:.1f} values/clk/SM (target 26-32)", flush=True)


main()
