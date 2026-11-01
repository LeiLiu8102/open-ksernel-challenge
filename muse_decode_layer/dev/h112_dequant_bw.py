"""H112 gate 1: isolated dequant-warp-to-smem throughput, reusing production's exact unpack+scale math
(group_mma's a0..a3 shift/mask/bmul sequence) without the mma16816 call, to see whether dedicated
dequant warps (freed from competing with MMA for issue slots) can supply >= 26-32 values/clk/SM, the
rate production's mixed dequant+MMA warps already hit at 51% ALU (H89). No HBM transport in this test
(data stays resident in smem/registers): this isolates ALU+smem-write capacity only.
    OKC_WS=decode-h112 tools/h100/run.sh --lock python muse_decode_layer/dev/h112_dequant_bw.py"""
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

// WARPS dedicated dequant warps per CTA; each lane repeats ITERS times: load 16B quantized from
// smem SRC (rotating through a small window so the compiler can't fold it to a constant), unpack +
// scale (production's exact a0..a3 sequence), store 16B (4x32-bit = 2 bf16x2 pairs... wait 4 words)
// of dequantized bf16 to smem DST. 16B in -> 32 BF16 (64B) out per lane per iter (8 codes/word x 4 words).
template <int WARPS, int ITERS>
__global__ __launch_bounds__(WARPS * 32) void dequant_bw(const U4* __restrict__ g_src, u32* __restrict__ g_sink) {
  extern __shared__ char smem[];
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const u32 src_base = smem_u32(smem) + lane * 16;
  const u32 dst_base = smem_u32(smem) + 8192 + warp * 32 * 64 + lane * 64;
  // Preload a small window (8 KB -> 512 lanes worth, rotate over 16 slots) once.
  if (threadIdx.x < 256) ((U4*)(smem))[threadIdx.x] = g_src[threadIdx.x];
  __syncthreads();
  const u32 s_lo = 0x70007000u, s_hi = 0x70007000u;   // fixed scale (scale math is cheap; not the target)
  u32 sink = 0;
#pragma unroll 1
  for (int it = 0; it < ITERS; ++it) {
    const int slot = it & 15;   // 16-slot rotation so the load address isn't loop-invariant
    const U4 w = ld128(src_base + slot * 512);          // 512B stride between slots, 32 lanes x 16B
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
  if (sink == 0x12345678u) g_sink[threadIdx.x] = sink;   // never true; prevents dead-code elimination
}
"""


def main():
    dev = "cuda"
    ITERS = 1 << 16
    WARP_OPTS = (1, 2, 4)
    name_exprs = [f"dequant_bw<{w}, {ITERS}>" for w in WARP_OPTS]
    mod = cp.RawModule(code=SRC, options=("--std=c++17",), name_expressions=name_exprs)
    g_src4 = torch.empty(256 * 16, dtype=torch.uint8, device=dev)
    g_src4.copy_(torch.randint(0, 256, (256 * 16,), dtype=torch.uint8, device=dev))
    g_sink = torch.zeros(512, dtype=torch.int32, device=dev)
    SMEM = 8192 + 32 * 64 * 4   # src window 8KB + dst region sized for up to 4 warps x 32 lanes x 64B
    sms = torch.cuda.get_device_properties(0).multi_processor_count
    print(f"sms={sms} ITERS={ITERS} SMEM={SMEM}", flush=True)
    for WARPS in WARP_OPTS:
        for CTAS_PER_SM in (1, 2, 3):
            fn = mod.get_function(f"dequant_bw<{WARPS}, {ITERS}>")
            grid = sms * CTAS_PER_SM
            a, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            args = (np.uint64(g_src4.data_ptr()), np.uint64(g_sink.data_ptr()))
            # warmup
            fn((grid,), (WARPS * 32,), args, shared_mem=SMEM)
            torch.cuda.synchronize()
            a.record()
            for _ in range(5):
                fn((grid,), (WARPS * 32,), args, shared_mem=SMEM)
            e.record()
            torch.cuda.synchronize()
            us = a.elapsed_time(e) * 1000 / 5
            lanes_total = grid * WARPS * 32
            values = lanes_total * ITERS * 32   # 32 E2M1 values dequantized per lane per iter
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
