"""H112 gate 2 step 3 (first pass, non-pipelined): sustained throughput of dequant-warp-writes-swizzled-
smem + wgmma-SS-consumer, looping over many W tiles (representative of a hot T=256 expert's G1 weight
volume), vs production's measured G1 ceiling (H89/H94: ~2.0-2.65 TB/s unique, hot-expert ~240 TFLOP/s).
Not pipelined (dequant and wgmma serialize within each iteration via __syncthreads): this measures a
LOWER BOUND; a double-buffered version would do better. X (B operand) is a single static TMA-loaded
tile reused every iteration (only the dequant+wgmma pipeline is under test, not real token streaming).
    OKC_WS=decode-h123 tools/h100/run.sh --lock python muse_decode_layer/dev/h123_gate2_throughput.py"""
import sys

import numpy as np
import torch

sys.path.insert(0, "muse_decode_layer")
from cuda.bindings import driver as cu  # noqa: E402
from cuda.bindings import nvrtc  # noqa: E402


def check(err, msg=""):
    code = err[0] if isinstance(err, tuple) else err
    if int(code) != 0:
        raise RuntimeError(f"{msg}: {code}")


def nvrtc_compile(src, opts):
    err, prog = nvrtc.nvrtcCreateProgram(src.encode(), b"g2t.cu", 0, [], [])
    check(err, "create")
    (err,) = nvrtc.nvrtcCompileProgram(prog, len(opts), [o.encode() for o in opts])
    if int(err) != 0:
        err2, log_size = nvrtc.nvrtcGetProgramLogSize(prog)
        log = bytearray(log_size)
        nvrtc.nvrtcGetProgramLog(prog, log)
        raise RuntimeError(log.decode())
    err, sz = nvrtc.nvrtcGetPTXSize(prog)
    ptx = bytearray(sz)
    (err,) = nvrtc.nvrtcGetPTX(prog, ptx)
    return bytes(ptx)


SRC = r"""
typedef unsigned int u32;
typedef unsigned long long u64;
struct alignas(16) U4 { u32 x, y, z, w; };

__device__ __forceinline__ u32 smem_u32(const void* p) {
  u32 a;
  asm("{ .reg .u64 t; cvta.to.shared.u64 t, %1; cvt.u32.u64 %0, t; }" : "=r"(a) : "l"(p));
  return a;
}
__device__ __forceinline__ u64 desc_sw128(u32 saddr) {
  return (u64)((saddr & 0x3FFFF) >> 4) | ((u64)1 << 16) | ((u64)(1024 >> 4) << 32) | ((u64)1 << 62);
}
__device__ __forceinline__ void mbar_init(u32 a, u32 count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(a), "r"(count) : "memory");
}
__device__ __forceinline__ void mbar_expect_tx(u32 a, u32 bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(a), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_wait(u32 a, u32 parity) {
  asm volatile("{\n.reg .pred P1;\nLAB_WAIT:\nmbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n@P1 bra DONE;\nbra LAB_WAIT;\nDONE:\n}\n"
               :: "r"(a), "r"(parity) : "memory");
}
__device__ __forceinline__ void fence_barrier_init() { asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); }
__device__ __forceinline__ void fence_proxy_async_shared() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
__device__ __forceinline__ void tma_load_2d(u32 dst, const void* tmap, int x, int y, u32 mbar) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
               :: "r"(dst), "l"(tmap), "r"(x), "r"(y), "r"(mbar) : "memory");
}
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N>
__device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory"); }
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

__device__ __forceinline__ void wgmma_ss_m64n64k16(float* acc, u64 desc_a, u64 desc_b) {
  asm volatile(
    "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
    "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, "
    "%32, %33, %34, %35, %36, %37, %38;\n"
    : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]), "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7]),
      "+f"(acc[8]), "+f"(acc[9]), "+f"(acc[10]), "+f"(acc[11]), "+f"(acc[12]), "+f"(acc[13]), "+f"(acc[14]), "+f"(acc[15]),
      "+f"(acc[16]), "+f"(acc[17]), "+f"(acc[18]), "+f"(acc[19]), "+f"(acc[20]), "+f"(acc[21]), "+f"(acc[22]), "+f"(acc[23]),
      "+f"(acc[24]), "+f"(acc[25]), "+f"(acc[26]), "+f"(acc[27]), "+f"(acc[28]), "+f"(acc[29]), "+f"(acc[30]), "+f"(acc[31])
    : "l"(desc_a), "l"(desc_b), "n"(1), "n"(1), "n"(1), "n"(0), "n"(0));
}

// CTA = 1 dequant warp (lanes 0-31) + 1 consumer warpgroup (threads 32-159, 4 warps). smem: X tile
// (static, TMA-loaded once) + A tile (64x64 bf16, 8192B) written fresh by the dequant warp each item.
// Each "item" = one 64(K)x64(row) W tile's worth of E2M1 codes (32 lanes x 16B each per 64-wide K-chunk
// -- one lane's U4 word covers one row's full 64-wide K per group, matching production's per-lane
// dequant granularity from H89/group_mma, reused here) dequantized and written with H122's swizzle,
// then consumed via 4 K16-step wgmma SS calls against the static X tile.
extern "C" __global__ void __launch_bounds__(192) g2_throughput(
    const U4* __restrict__ wq, const void* __restrict__ tmap_x, float* __restrict__ sink, int ITERS) {
  extern __shared__ __align__(1024) char smem[];
  const u32 x_addr = smem_u32(smem);
  const u32 a_addr[2] = {smem_u32(smem + 8192), smem_u32(smem + 8192 + 8192)};
  __shared__ __align__(8) u64 bar;
  __shared__ volatile int ready[2];   // dequant -> consumer: buffer i has valid data
  __shared__ volatile int freed[2];   // consumer -> dequant: buffer i may be overwritten
  const u32 bar_a = smem_u32(&bar);
  const int tid = threadIdx.x;
  if (tid == 0) {
    mbar_init(bar_a, 1);
    fence_barrier_init();
    mbar_expect_tx(bar_a, 8192);
    tma_load_2d(x_addr, tmap_x, 0, 0, bar_a);
  }
  if (tid < 2) { ready[tid] = 0; freed[tid] = 1; }
  __syncthreads();
  mbar_wait(bar_a, 0);
  __syncthreads();
  const u64 desc_x0 = desc_sw128(x_addr);

  float acc[32];
#pragma unroll
  for (int i = 0; i < 32; ++i) acc[i] = 0.f;
  const u32 s_lo = 0x70007000u, s_hi = 0x70007000u;

  // Double-buffered pipeline: the dequant warp (tid 128-191, 64 lanes = full tile row coverage) runs
  // ahead of the consumer warpgroup (tid 0-127) by one buffer, overlapping dequant(it) with wgmma(it-1)
  // instead of H123's full-CTA barrier between them every item.
  if (tid >= 128) {
    const int row = tid - 128;
    const int core_group = row / 8, r = row & 7;
#pragma unroll 1
    for (int it = 0; it < ITERS; ++it) {
      const int buf = it & 1;
      while (freed[buf] == 0) {}
      freed[buf] = 0;
      const int slot = it & 63;
      const U4 q0 = wq[(size_t)slot * 64 + row * 2 + 0];
      const U4 q1 = wq[(size_t)slot * 64 + row * 2 + 1];
#pragma unroll
      for (int half = 0; half < 2; ++half) {
        const U4 q = half == 0 ? q0 : q1;
        const u32 wv[4] = {q.x, q.y, q.z, q.w};
        U4 outv;
        u32* ov = (u32*)&outv;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const u32 qq = wv[j];
          u32 a0 = qq & 0x81C081C0u;
          u32 a1 = (qq << 3) & 0x81C081C0u;
          ov[j] = bmul(a0, s_lo) ^ bmul(a1, s_hi);
        }
        const int sc = half ^ r;
        const u32 dst = a_addr[buf] + core_group * 1024 + r * 128 + sc * 16;
        asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};" :: "r"(dst), "r"(outv.x), "r"(outv.y), "r"(outv.z), "r"(outv.w)
                     : "memory");
      }
      __syncwarp();
      fence_proxy_async_shared();
      if (row == 0) ready[buf] = 1;
    }
  } else {
#pragma unroll 1
    for (int it = 0; it < ITERS; ++it) {
      const int buf = it & 1;
      while (ready[buf] == 0) {}
      if (tid == 0) ready[buf] = 0;
      const u64 desc_a0 = desc_sw128(a_addr[buf]);
      wg_fence();
#pragma unroll
      for (int kstep = 0; kstep < 4; ++kstep) {
        wgmma_ss_m64n64k16(acc, desc_a0 + (u64)(kstep * 32 >> 4), desc_x0 + (u64)(kstep * 32 >> 4));
      }
      wg_commit();
      wg_wait<0>();
      if (tid == 0) freed[buf] = 1;
    }
  }
  if (tid == 0) sink[0] = acc[0];
}
"""


def main():
    dev = "cuda"
    ITERS = 4096
    ptx = nvrtc_compile(SRC, ["--std=c++17", "--gpu-architecture=sm_90a"])
    print(f"PTX ok, {len(ptx)} bytes", flush=True)

    torch.manual_seed(0)
    # Quantized W source: 64 "slots", each 64 rows x 2 U4-words (= 64x64 bf16-equivalent after dequant,
    # using the production bit pattern so the dequant math is representative, not just random bits).
    wq = torch.randint(0, 1 << 31, (64 * 32 * 2,), dtype=torch.int32, device=dev).view(torch.uint8)
    wq4 = torch.empty(64 * 64 * 2 * 16, dtype=torch.uint8, device=dev)
    wq4.copy_(torch.randint(0, 256, (64 * 64 * 2 * 16,), dtype=torch.uint8, device=dev))
    X = (torch.randn((64, 64), device=dev) * 0.1).to(torch.bfloat16).contiguous()

    import ctypes

    def make_tmap(t, k, rows):
        res = cu.cuTensorMapEncodeTiled(
            cu.CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, t.data_ptr(),
            [cu.cuuint64_t(k), cu.cuuint64_t(rows)], [cu.cuuint64_t(k * 2)],
            [cu.cuuint32_t(k), cu.cuuint32_t(rows)], [cu.cuuint32_t(1), cu.cuuint32_t(1)],
            cu.CUtensorMapInterleave.CU_TENSOR_MAP_INTERLEAVE_NONE,
            cu.CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_128B,
            cu.CUtensorMapL2promotion.CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
            cu.CUtensorMapFloatOOBfill.CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE)
        e, tmap = res[0], res[1]
        if int(e) != 0:
            raise RuntimeError(f"tensor map: {e}")
        host = bytearray(ctypes.string_at(tmap.getPtr(), 128))
        return torch.frombuffer(bytes(host), dtype=torch.uint8).clone().cuda()

    err, dev0 = cu.cuDeviceGet(0)
    check(err, "device")
    err, prim_ctx = cu.cuDevicePrimaryCtxRetain(dev0)
    check(err, "retain")
    (err,) = cu.cuCtxPushCurrent(prim_ctx)
    check(err, "push")
    err, mod = cu.cuModuleLoadData(ptx)
    check(err, "load module")
    err, fn = cu.cuModuleGetFunction(mod, b"g2_throughput")
    check(err, "get fn")
    smem = 8192 + 8192 + 8192 + 64   # X + A0 + A1 + bar
    (err,) = cu.cuFuncSetAttribute(fn, cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, smem)
    check(err, "set smem")

    tmap_x = make_tmap(X, 64, 64)
    sink = torch.zeros(1, dtype=torch.float32, device=dev)
    sms = torch.cuda.get_device_properties(0).multi_processor_count

    for ctas_per_sm in (1, 2, 3, 4):
        grid = sms * ctas_per_sm
        arg_bufs = [np.array([wq4.data_ptr()], dtype=np.uint64), np.array([tmap_x.data_ptr()], dtype=np.uint64),
                    np.array([sink.data_ptr()], dtype=np.uint64), np.array([ITERS], dtype=np.int32)]
        arg_ptrs = np.array([a.ctypes.data for a in arg_bufs], dtype=np.uint64)
        err, stream = cu.cuStreamCreate(0)
        check(err, "stream")
        (err,) = cu.cuLaunchKernel(fn, grid, 1, 1, 192, 1, 1, smem, stream, arg_ptrs.ctypes.data, 0)
        check(err, "launch warmup")
        (err,) = cu.cuStreamSynchronize(stream)
        check(err, "sync warmup")

        a, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        torch.cuda.synchronize()
        a.record()
        for _ in range(5):
            (err,) = cu.cuLaunchKernel(fn, grid, 1, 1, 192, 1, 1, smem, stream, arg_ptrs.ctypes.data, 0)
            check(err, "launch")
        e.record()
        torch.cuda.synchronize()
        us = a.elapsed_time(e) * 1000 / 5

        # Per item: 32 lanes (dequant warp) x 2 U4 words x 32 E2M1 values/word = 2048 values dequantized
        # (only 32 of 64 rows covered in this demo scope -- halve the "full tile" claim accordingly).
        values_per_item = 64 * 2 * 32   # 64 dequant threads (full tile row coverage) x 2 halves x 32 E2M1/word
        total_values = grid * ITERS * values_per_item
        tb_equiv = total_values * 0.5 / (us * 1e-6) / 1e12   # 0.5 B/value (E2M1 quantized-equivalent)
        clk = 1.98e9
        values_per_clk_per_sm = total_values / (us * 1e-6) / clk / sms
        print(f"CTAs/SM={ctas_per_sm} grid={grid}: {us:.1f} us/5-iter-batch | {tb_equiv:.2f} TB/s-equiv "
              f"| {values_per_clk_per_sm:.1f} values/clk/SM (production ceiling ~26-32 cold, "
              f"~240 TFLOP/s hot per H94)", flush=True)


main()
