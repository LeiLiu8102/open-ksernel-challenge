"""H127: mbarrier-pipelined dequant + wgmma-SS throughput gate (H112 gate 2, step 3 done properly).

CTA = 1 consumer warpgroup (tid 0-127, wgmma m64n64k16 SS-mode, A from the dequantized smem ring, B = a
static TMA-loaded X tile) + 4 dequant warps (tid 128-255; thread = one row half: row = t/2, U4 half = t%2,
so the 128 threads cover all 64 rows x 8 chunks of a 64x64 bf16 tile). A-tile ring of NB buffers with
full[b] (128 arrivals: every dequant thread, after its fence.proxy.async) and empty[b] (4 arrivals: lane 0
of each consumer warp after wgmma.wait_group has retired the group that read the buffer). No __syncthreads
/ volatile flags in the steady state. W (E2M1 codes, 2 KB per tile) is read from global by the dequant
threads with a register prefetch of P tiles; COLD=1 streams unique bytes per CTA (L2 flushed before every
launch), COLD=0 re-reads a 128 KB window (L2 resident). Dequant math = production group_mma's unpack+bmul
(4 bmul per input word, 16 B of bf16 out per word).
    OKC_WS=decode-h127 tools/h100/run.sh --lock python muse_decode_layer/dev/h127_gate2_mbar_pipeline.py [--ncu]
"""
import ctypes
import statistics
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
    err, prog = nvrtc.nvrtcCreateProgram(src.encode(), b"h127.cu", 0, [], [])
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
#ifndef NB
#define NB 3
#endif
#ifndef P
#define P 2
#endif
#ifndef COLD
#define COLD 1
#endif
#ifndef NSM
#define NSM 2
#endif
#ifndef XREG
#define XREG 0       // 1 = swapped operands: X tokens as the A operand from REGISTERS (RS mode), dequantized W tile as B from smem
#endif
#ifndef NOMMA
#define NOMMA 0      // 1 = consumer skips wgmma (waits full, arrives empty): dequant+write+barrier ceiling
#endif
#ifndef NOWRITE
#define NOWRITE 0    // 1 = producer skips st.shared (dequant math + loads + barriers only)
#endif
#ifndef NOPROD
#define NOPROD 0     // 1 = no producer/barriers: consumer runs wgmma SS on whatever is in smem (wgmma ceiling)
#endif
#ifndef WDEQ
#define WDEQ 1       // 0 = skip dequant math (write raw words): isolates smem+barrier+wgmma
#endif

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
__device__ __forceinline__ void mbar_arrive(u32 a) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(a) : "memory");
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
__device__ __forceinline__ u32 bmul(u32 a, u32 b) {
  u32 d;
  asm("fma.rn.bf16x2 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(0x80008000u));
  return d;
}
__device__ __forceinline__ U4 ldg_stream(const U4* p) {
  U4 r;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
  return r;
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

__device__ __forceinline__ void wgmma_rs_m64n64k16(float* acc, u32 a0, u32 a1, u32 a2, u32 a3, u64 desc_b) {
  asm volatile(
    "{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
    "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, "
    "{%32,%33,%34,%35}, %36, p, 1, 1, 0;\n}\n"
    : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]), "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7]),
      "+f"(acc[8]), "+f"(acc[9]), "+f"(acc[10]), "+f"(acc[11]), "+f"(acc[12]), "+f"(acc[13]), "+f"(acc[14]), "+f"(acc[15]),
      "+f"(acc[16]), "+f"(acc[17]), "+f"(acc[18]), "+f"(acc[19]), "+f"(acc[20]), "+f"(acc[21]), "+f"(acc[22]), "+f"(acc[23]),
      "+f"(acc[24]), "+f"(acc[25]), "+f"(acc[26]), "+f"(acc[27]), "+f"(acc[28]), "+f"(acc[29]), "+f"(acc[30]), "+f"(acc[31])
    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc_b));
}

// smem (dynamic, 1024-aligned): X [8192] | A ring [NB][8192] | full[NB] | empty[NB] | xbar.
// Tile layout in global: tile i = 64 rows x 32 B (row-major), thread t of the dequant group reads the 16 B at
// row t/2, half t%2 (fully coalesced 2 KB per tile per CTA).
extern "C" __global__ void __launch_bounds__(256, NSM) g2_pipe(
    const U4* __restrict__ wq, const void* __restrict__ tmap_x, float* __restrict__ out_acc,
    long long* __restrict__ out_clk, int ITERS) {
  extern __shared__ __align__(1024) char smem[];
  const u32 x_addr = smem_u32(smem);
  const u32 a_base = x_addr + 8192;
  const u32 full0 = a_base + NB * 8192;
  const u32 empty0 = full0 + NB * 8;
  const u32 xbar = empty0 + NB * 8;
  const int tid = threadIdx.x;
  if (tid == 0) {
    if (x_addr & 1023) __trap();
    for (int b = 0; b < NB; ++b) { mbar_init(full0 + 8 * b, 128); mbar_init(empty0 + 8 * b, 4); }
    mbar_init(xbar, 1);
    fence_barrier_init();
    mbar_expect_tx(xbar, 8192);
    tma_load_2d(x_addr, tmap_x, 0, 0, xbar);
  }
  __syncthreads();
  const long long t0 = clock64();

  if (tid >= 128) {
#if NOPROD
    return;
#endif
    // ------------------------------------------------------------ dequant producer (128 threads)
    const int dt = tid - 128;
    const int row = dt >> 1, half = dt & 1, r = row & 7;
    const u32 s_lo = 0x70007000u, s_hi = 0x70007000u;
    const u32 wr_off = (row >> 3) * 1024 + r * 128;
#if COLD
    const U4* src = wq + (size_t)blockIdx.x * ITERS * 128 + dt;          // 128 U4 per tile
    const size_t tstride = 128;
    const int tmask = 0x7fffffff;
#else
    const U4* src = wq + dt;
    const size_t tstride = 128;
    const int tmask = 63;
#endif
    U4 q[P];
#pragma unroll
    for (int p = 0; p < P; ++p) q[p] = ldg_stream(src + (size_t)(p & tmask) * tstride);
#pragma unroll 1
    for (int it0 = 0; it0 < ITERS; it0 += P) {
#pragma unroll
      for (int p = 0; p < P; ++p) {
        const int it = it0 + p;
        const int buf = it % NB, use = it / NB;
        const U4 w = q[p];
        const int itn = it + P;
        if (itn < ITERS) q[p] = ldg_stream(src + (size_t)(itn & tmask) * tstride);
        mbar_wait(empty0 + 8 * buf, (use & 1) ^ 1);
        const u32 abuf = a_base + buf * 8192 + wr_off;
        const u32 wv[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const u32 qq = wv[j];
          u32 o0, o1, o2, o3;
#if WDEQ
          u32 a0 = qq & 0x81C081C0u;
          u32 a1 = (qq << 3) & 0x81C081C0u;
          u32 a2 = ((qq << 6) & 0x01C001C0u) | ((qq << 2) & 0x80008000u);
          u32 a3 = ((qq >> 3) & 0x01C001C0u) | ((qq << 1) & 0x80008000u);
          o0 = bmul(a0, s_lo); o1 = bmul(a1, s_hi); o2 = bmul(a2, s_lo); o3 = bmul(a3, s_hi);
#else
          o0 = qq; o1 = qq; o2 = qq; o3 = qq;
#endif
          const int c = half * 4 + j;
          const u32 dst = abuf + ((c ^ r) << 4);
#if NOWRITE
          if (o0 == 0x12345678u && o1 == o2 && o3 == 7u) asm volatile("st.shared.u32 [%0], %1;" :: "r"(dst), "r"(o0) : "memory");
#else
          asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};" :: "r"(dst), "r"(o0), "r"(o1), "r"(o2), "r"(o3) : "memory");
#endif
        }
        fence_proxy_async_shared();
        mbar_arrive(full0 + 8 * buf);
      }
    }
  } else {
    // ------------------------------------------------------------ consumer warpgroup (wgmma SS)
    mbar_wait(xbar, 0);
    const u64 desc_x0 = desc_sw128(x_addr);
    float acc[32];
#pragma unroll
    for (int i = 0; i < 32; ++i) acc[i] = 0.f;
    const int lane = tid & 31;
    u32 xr[4][4];   // throughput gate: placeholder X fragments (the real kernel loads them once per item from the X tile)
#pragma unroll
    for (int a = 0; a < 4; ++a)
#pragma unroll
      for (int b = 0; b < 4; ++b) xr[a][b] = 0x3c003c00u + (u32)(tid * 17 + a * 5 + b);
#pragma unroll 1
    for (int it = 0; it < ITERS; ++it) {
      const int buf = it % NB, use = it / NB;
#if NOPROD
#else
      mbar_wait(full0 + 8 * buf, use & 1);
#endif
#if NOMMA
      if (lane == 0) mbar_arrive(empty0 + 8 * buf);
      continue;
#endif
      const u64 desc_a0 = desc_sw128(a_base + buf * 8192);
      wg_fence();
#if XREG
#pragma unroll
      for (int kstep = 0; kstep < 4; ++kstep)
        wgmma_rs_m64n64k16(acc, xr[kstep][0], xr[kstep][1], xr[kstep][2], xr[kstep][3], desc_a0 + (u64)(kstep * 32 >> 4));
#else
#pragma unroll
      for (int kstep = 0; kstep < 4; ++kstep)
        wgmma_ss_m64n64k16(acc, desc_a0 + (u64)(kstep * 32 >> 4), desc_x0 + (u64)(kstep * 32 >> 4));
#endif
      wg_commit();
#if NOPROD
      wg_wait<1>();
#elif NB == 1
      wg_wait<0>();                       // single buffer: release it right after its own group retires
      if (lane == 0) mbar_arrive(empty0);
#else
      wg_wait<1>();                       // group it-1 retired -> its buffer is free
      if (it > 0 && lane == 0) mbar_arrive(empty0 + 8 * ((it - 1) % NB));
#endif
    }
    wg_wait<0>();
    if (out_acc != nullptr) {
#pragma unroll
      for (int i = 0; i < 32; ++i) out_acc[(size_t)blockIdx.x * 4096 + tid * 32 + i] = acc[i];
    }
    if (tid == 0) out_clk[blockIdx.x] = clock64() - t0;
    if (acc[0] == 12345.f) out_acc[0] = acc[0];
  }
}
"""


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


def ref_dequant_tile(words):
    """words: uint32 [64, 8] (row, word) -> bf16 [64, 64] (row, k); k = 8*c + 2*i + h for word c, output i, half h."""
    w = words.astype(np.uint64)
    M = 0xFFFFFFFF

    def pack(a0, a1, a2, a3):
        return [a0, a1, a2, a3]

    outs = []
    q = w
    a0 = q & 0x81C081C0
    a1 = (q << 3) & M & 0x81C081C0
    a2 = (((q << 6) & M) & 0x01C001C0) | (((q << 2) & M) & 0x80008000)
    a3 = (((q >> 3)) & 0x01C001C0) | (((q << 1) & M) & 0x80008000)
    res = np.zeros((words.shape[0], 8, 4, 2), dtype=np.float32)
    s = np.float32(2.0) ** 97   # bf16 0x7000
    for i, a in enumerate((a0, a1, a2, a3)):
        for h in range(2):
            bits = ((a >> (16 * h)) & 0xFFFF).astype(np.uint16)
            bf = torch.from_numpy(bits.view(np.int16).copy()).view(torch.bfloat16).float().numpy()
            res[:, :, i, h] = bf * s
    out = torch.from_numpy(res.reshape(words.shape[0], 64)).to(torch.bfloat16)
    return out


def run(NB, P, COLD, NSM, WDEQ=1, do_check=False, ncu=False, extra=()):
    dev = "cuda"
    defs = [f"-DNB={NB}", f"-DP={P}", f"-DCOLD={COLD}", f"-DNSM={NSM}", f"-DWDEQ={WDEQ}"] + [f"-D{e}" for e in extra]
    ptx = nvrtc_compile(SRC, ["--std=c++17", "--gpu-architecture=sm_90a"] + defs)
    err, dev0 = cu.cuDeviceGet(0)
    check(err, "device")
    err, prim_ctx = cu.cuDevicePrimaryCtxRetain(dev0)
    check(err, "retain")
    (err,) = cu.cuCtxPushCurrent(prim_ctx)
    check(err, "push")
    err, mod = cu.cuModuleLoadData(ptx)
    check(err, "load module")
    err, fn = cu.cuModuleGetFunction(mod, b"g2_pipe")
    check(err, "get fn")
    smem = 8192 + NB * 8192 + 2 * NB * 8 + 8 + 64
    (err,) = cu.cuFuncSetAttribute(fn, cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, smem)
    check(err, "set smem")
    sms = torch.cuda.get_device_properties(0).multi_processor_count
    torch.manual_seed(0)
    X = (torch.randn((64, 64), device=dev) * 0.1).to(torch.bfloat16).contiguous()
    tmap_x = make_tmap(X, 64, 64)
    err, stream = cu.cuStreamCreate(0)
    check(err, "stream")

    def launch(grid, wq, out_acc_ptr, clk, iters):
        arg_bufs = [np.array([wq.data_ptr()], dtype=np.uint64), np.array([tmap_x.data_ptr()], dtype=np.uint64),
                    np.array([out_acc_ptr], dtype=np.uint64), np.array([clk.data_ptr()], dtype=np.uint64),
                    np.array([iters], dtype=np.int32)]
        arg_ptrs = np.array([a.ctypes.data for a in arg_bufs], dtype=np.uint64)
        (err,) = cu.cuLaunchKernel(fn, grid, 1, 1, 256, 1, 1, smem, stream, arg_ptrs.ctypes.data, 0)
        check(err, "launch")
        return arg_bufs, arg_ptrs

    result = {}
    if do_check:
        iters = 40
        grid = 2
        wq = torch.randint(0, 256, (grid * iters * 128 * 16,), dtype=torch.uint8, device=dev)
        out_acc = torch.zeros(grid * 4096, dtype=torch.float32, device=dev)
        clk = torch.zeros(grid, dtype=torch.int64, device=dev)
        keep = launch(grid, wq, out_acc.data_ptr(), clk, iters)
        (err,) = cu.cuStreamSynchronize(stream)
        check(err, "sync check")
        wqh = wq.view(torch.int32).cpu().numpy().astype(np.uint32).reshape(grid, iters, 64, 8)
        worst = 0.0
        scale = 0.0
        Xf = X.float().cpu()
        for cta in range(grid):
            if COLD:
                tiles = [wqh[cta, i] for i in range(iters)]
            else:
                tiles = [wqh[0, i] for i in range(iters)]   # resident mode reads tile (it & 63) = it from wq[0:]
            R = torch.zeros(64, 64)
            for t in tiles:
                R += ref_dequant_tile(t).float() @ Xf.T
            got = out_acc[cta * 4096:(cta + 1) * 4096].view(128, 32).cpu()
            D = torch.zeros(64, 64)
            for tid in range(128):
                warp, lane = tid // 32, tid % 32
                for i in range(32):
                    j, rr = i // 4, i % 4
                    row = warp * 16 + lane // 4 + 8 * (rr // 2)
                    col = 8 * j + 2 * (lane % 4) + (rr % 2)
                    D[row, col] = got[tid, i]
            worst = max(worst, (D - R).abs().max().item())
            scale = max(scale, R.abs().max().item())
        result["check_max_abs_diff"] = worst
        result["check_ref_max"] = scale
        print(f"  correctness NB={NB} P={P} COLD={COLD}: max|diff|={worst:.3e} ref max {scale:.3e} "
              f"-> {'PASS' if worst <= 1e-4 * scale + 1e-30 else 'FAIL'}", flush=True)
        del wq

    ITERS = 4096 if not ncu else 1024
    grid = sms * NSM
    if COLD:
        wq = torch.randint(0, 256, (grid * ITERS * 2048,), dtype=torch.uint8, device=dev)
    else:
        wq = torch.randint(0, 256, (64 * 2048,), dtype=torch.uint8, device=dev)
    clk = torch.zeros(grid, dtype=torch.int64, device=dev)
    flush = torch.empty(512 * 1024 * 1024 // 4, dtype=torch.float32, device=dev)
    keep = launch(grid, wq, 0, clk, ITERS)
    (err,) = cu.cuStreamSynchronize(stream)
    check(err, "sync warmup")
    if ncu:
        return result
    times = []
    cycs = []
    for _ in range(7):
        flush.zero_()
        torch.cuda.synchronize()
        a, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        keep = launch(grid, wq, 0, clk, ITERS)
        e.record()
        torch.cuda.synchronize()
        times.append(a.elapsed_time(e) * 1000)
        cycs.append(clk.float().mean().item())
    us = statistics.median(times)
    cy = statistics.median(cycs)
    values = grid * ITERS * 4096
    tb = values * 0.5 / (us * 1e-6) / 1e12
    v_clk_nom = values / (us * 1e-6) / 1.98e9 / sms
    v_clk_cyc = (NSM * ITERS * 4096) / cy      # NSM co-resident CTAs share an SM; cy = per-CTA cycles
    print(f"NB={NB} P={P} COLD={COLD} CTAs/SM={NSM} WDEQ={WDEQ} {' '.join(extra)}: {us:.1f} us | {tb:.2f} TB/s-equiv | "
          f"{v_clk_nom:.1f} v/clk/SM @1.98GHz | {v_clk_cyc:.1f} v/clk/SM by in-kernel clock64 "
          f"(sm clk {cy / us * 1e-3:.2f} GHz)", flush=True)
    result.update(us=us, tb=tb, v_clk_nom=v_clk_nom, v_clk_cyc=v_clk_cyc)
    return result


NCU_METRICS = [
    "gpu__time_duration.sum",
    "smsp__issue_active.avg.pct_of_peak_sustained_active",
    "sm__inst_executed.sum",
    "sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active",
    "sm__pipe_alu_cycles_active.avg.pct_of_peak_sustained_active",
    "sm__pipe_fma_cycles_active.avg.pct_of_peak_sustained_active",
    "l1tex__throughput.avg.pct_of_peak_sustained_elapsed",
    "l1tex__data_pipe_lsu_wavefronts_mem_shared.avg.pct_of_peak_sustained_elapsed",
    "l1tex__data_pipe_lsu_wavefronts_mem_shared.sum",
    "l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum",
    "l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum",
    "smsp__inst_executed_op_shared_st.sum",
    "smsp__inst_executed_op_shared_ld.sum",
    "smsp__average_warps_issue_stalled_barrier_per_issue_active.ratio",
    "smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio",
    "smsp__average_warps_issue_stalled_short_scoreboard_per_issue_active.ratio",
    "smsp__average_warps_issue_stalled_wait_per_issue_active.ratio",
    "smsp__average_warps_issue_stalled_mio_throttle_per_issue_active.ratio",
    "smsp__average_warps_issue_stalled_gmma_per_issue_active.ratio",
    "smsp__average_warps_issue_stalled_math_pipe_throttle_per_issue_active.ratio",
    "smsp__average_warps_issue_stalled_branch_resolving_per_issue_active.ratio",
    "smsp__average_warps_issue_stalled_selected_per_issue_active.ratio",
    "smsp__average_warps_issue_stalled_not_selected_per_issue_active.ratio",
    "smsp__average_warps_issue_stalled_lg_throttle_per_issue_active.ratio",
    "smsp__average_warps_issue_stalled_membar_per_issue_active.ratio",
    "smsp__average_warps_issue_stalled_sleeping_per_issue_active.ratio",
    "smsp__average_warps_issue_stalled_dispatch_stall_per_issue_active.ratio",
    "smsp__average_warps_issue_stalled_no_instruction_per_issue_active.ratio",
    "smsp__average_warps_issue_stalled_misc_per_issue_active.ratio",
    "dram__bytes_read.sum",
    "launch__registers_per_thread",
]


def prof(cfg_args):
    import csv
    import io
    import subprocess
    from pathlib import Path
    out = Path("h100_out/h127")
    out.mkdir(parents=True, exist_ok=True)
    log = out / ("ncu_" + "_".join(cfg_args).replace("=", "") + ".csv")
    if log.exists():
        log.unlink()
    cmd = ["/usr/local/cuda/bin/ncu", "--kernel-name", "g2_pipe", "--launch-count", "1", "--cache-control", "all",
           "--metrics", ",".join(NCU_METRICS), "--csv", "--page", "raw", "--log-file", str(log),
           sys.executable, __file__, "--ncu"] + cfg_args
    r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, check=False)
    print(r.stdout[-600:])
    lines = [ln for ln in log.read_text().splitlines() if ln.startswith('"')]
    rows = list(csv.reader(io.StringIO("\n".join(lines))))
    header, units, data = rows[0], rows[1], rows[2:]
    print("ncu " + " ".join(cfg_args))
    for m in NCU_METRICS:
        if m in header:
            i = header.index(m)
            print(f"  {m[:90]:90s} {data[0][i]:>16s} [{units[i]}]")


def main():
    args = sys.argv[1:]
    if args and args[0] == "--prof":
        prof(args[1:])
        return
    if args and args[0] == "--ncu":
        NB, P, COLD, NSM, WDEQ = (int(a) for a in args[1:6])
        run(NB, P, COLD, NSM, WDEQ, ncu=True, extra=args[6:])
        return
    if args and args[0] == "--abl":
        # ablations at the best config (NB=4 P=4 COLD=1), 2 CTAs/SM
        for extra in ((), ("NOMMA=1",), ("NOWRITE=1",), ("NOMMA=1", "NOWRITE=1"), ("NOPROD=1",), ("NOMMA=1", "WDEQ=0"), ("NOWRITE=1", "WDEQ=0")):
            run(4, 4, 1, 2, WDEQ=(0 if "WDEQ=0" in extra else 1), extra=[e for e in extra if e != "WDEQ=0"] + (["WDEQ=0"] if False else []))
        return
    if args and args[0] == "--cfg":
        # --cfg NB P COLD NSM WDEQ [MACRO=1 ...]
        NB, P, COLD, NSM, WDEQ = (int(a) for a in args[1:6])
        run(NB, P, COLD, NSM, WDEQ, extra=args[6:])
        return
    if args and args[0] == "--one":
        NB, P, COLD, NSM, WDEQ = (int(a) for a in args[1:6])
        run(NB, P, COLD, NSM, WDEQ, do_check=True)
        return
    # step 1: correctness of the barrier ring (single buffer first, then deeper), resident source
    for NB in (1, 2, 3):
        run(NB, 1, 0, 1, do_check=True)
    # step 2: throughput sweep
    for COLD in (0, 1):
        for NB, P, NSM in ((2, 2, 2), (3, 2, 2), (4, 2, 2), (3, 4, 2), (4, 4, 2), (3, 2, 1), (4, 4, 1), (3, 2, 3)):
            run(NB, P, COLD, NSM)


main()
