"""H112 gate 2 step 2: hand-written 128B swizzle WRITE for the A tile (B stays TMA-loaded, already
proven in H121). Each of 64 threads loads its row (64 bf16) from global memory with plain loads and
writes it into smem at the swizzled offset: core_group=row/8, r=row%8, chunk c=col/8,
byte_offset = core_group*1024 + r*128 + (c^r)*16 + (col%8)*2 -- the standard 128B-swizzle XOR pattern
(16-byte chunks within a 128-byte row permuted by XOR with the row-within-group index). A
fence.proxy.async.shared::cta is required between the generic-proxy st.shared writes and the
async-proxy wgmma read. Formula is UNVERIFIED a priori; the point of this script is to verify it.
    OKC_WS=decode-h122 tools/h100/run.sh --lock python muse_decode_layer/dev/h122_swizzle_write.py"""
import ctypes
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
    err, prog = nvrtc.nvrtcCreateProgram(src.encode(), b"ss.cu", 0, [], [])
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
__device__ __forceinline__ void st_shared_u32(u32 a, u32 v) { asm volatile("st.shared.u32 [%0], %1;" :: "r"(a), "r"(v) : "memory"); }
__device__ __forceinline__ void tma_load_2d(u32 dst, const void* tmap, int x, int y, u32 mbar) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
               :: "r"(dst), "l"(tmap), "r"(x), "r"(y), "r"(mbar) : "memory");
}
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N>
__device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory"); }

// m64n64k16 SS mode: both operands via smem descriptors. trans_a=0, trans_b=0 (both K-major / K
// contiguous) is the first guess -- verified empirically against the torch reference below, not
// assumed correct.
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

extern "C" __global__ void __launch_bounds__(128) ss_test(const U4* __restrict__ a_gmem,
                                                           const void* __restrict__ tmap_b,
                                                           float* __restrict__ out) {
  extern __shared__ __align__(1024) char smem[];
  // Both tiles are a full 64(K) x 64(M or N) box (128B-swizzle atom is 64 bf16 elements wide; fast.cu's
  // matmul_11.cuh: "First dimension: 64 (columns)" is fixed regardless of how much K a single wgmma
  // call actually consumes) -- 64*64*2B = 8192 B per tile, matching SBO=1024 x 8 row-groups.
  const u32 a_addr = smem_u32(smem);
  const u32 b_addr = smem_u32(smem + 8192);
  __shared__ __align__(8) u64 bar;
  const u32 bar_a = smem_u32(&bar);
  if (threadIdx.x == 0) {
    mbar_init(bar_a, 1);
    fence_barrier_init();
    mbar_expect_tx(bar_a, 8192);     // B only now; A is written by hand below
    tma_load_2d(b_addr, tmap_b, 0, 0, bar_a);
  }
  // Hand-written 128B-swizzle write of the A tile: thread `row` (0..63) owns row `row`, 64 bf16 (8
  // 16-byte chunks). byte_offset = core_group*1024 + r*128 + (c^r)*16, core_group=row/8, r=row%8.
  if (threadIdx.x < 64) {
    const int row = threadIdx.x;
    const int core_group = row / 8, r = row & 7;
#pragma unroll
    for (int c = 0; c < 8; ++c) {
      const U4 v = a_gmem[row * 8 + c];   // row-major global: row*64 bf16 = row*8 U4-chunks
      const int sc = c ^ r;
      const u32 dst = a_addr + core_group * 1024 + r * 128 + sc * 16;
      asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};" :: "r"(dst), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
                   : "memory");
    }
  }
  fence_proxy_async_shared();
  __syncthreads();
  mbar_wait(bar_a, 0);
  __syncthreads();

#ifdef TMA_ONLY
  // Diagnostic: skip wgmma entirely, just read back raw smem bytes to isolate TMA/swizzle issues
  // from the wgmma instruction itself.
  if (threadIdx.x < 32) {
    const U4* ap = (const U4*)(smem + threadIdx.x * 16);
    U4 v = *ap;
    out[threadIdx.x * 4 + 0] = __uint_as_float(v.x);
    out[threadIdx.x * 4 + 1] = __uint_as_float(v.y);
    out[threadIdx.x * 4 + 2] = __uint_as_float(v.z);
    out[threadIdx.x * 4 + 3] = __uint_as_float(v.w);
  }
  return;
#endif

  float acc[32];
#pragma unroll
  for (int i = 0; i < 32; ++i) acc[i] = 0.f;
  const u64 desc_a0 = desc_sw128(a_addr);
  const u64 desc_b0 = desc_sw128(b_addr);
  wg_fence();
#pragma unroll
  for (int kstep = 0; kstep < 4; ++kstep) {
    // Each K16 sub-step is a 32-byte-wide (16 bf16 elements) slice; advance the descriptor's
    // start-address field directly by (32 bytes >> 4), the same trick production's desc0+offset uses.
    wgmma_ss_m64n64k16(acc, desc_a0 + (u64)(kstep * 32 >> 4), desc_b0 + (u64)(kstep * 32 >> 4));
  }
  wg_commit();
  wg_wait<0>();

  // f32 accumulator layout for m64n64: 128 threads, 32 regs/thread. Standard wgmma f32 accumulator
  // layout: thread t, reg r -> row = (t / 32) * 16 + (r / 4) * 8 + (t % 32) / 4, col = (t % 4) * 2 + r % 2 + (r / 2 % 2) * 8...
  // -- write raw (thread, reg) to a [128, 32] buffer and let the host figure out the permutation by
  // comparing against a reference computed from the SAME convention sweep, rather than hand-deriving it here.
  const int tid = threadIdx.x;
#pragma unroll
  for (int i = 0; i < 32; ++i) out[tid * 32 + i] = acc[i];
}
"""


def main():
    dev = "cuda"
    opts = ["--std=c++17", "--gpu-architecture=sm_90a"]
    if len(sys.argv) > 1 and sys.argv[1] == "tma_only":
        opts.append("-DTMA_ONLY")
    ptx = nvrtc_compile(SRC, opts)
    print(f"PTX ok, {len(ptx)} bytes", flush=True)

    torch.manual_seed(0)
    K, M, N = 64, 64, 64
    A = (torch.randn((M, K), device=dev) * 0.1).to(torch.bfloat16)
    B = (torch.randn((N, K), device=dev) * 0.1).to(torch.bfloat16)
    ref = (A.float() @ B.float().T)   # guess: TN convention (both K-major/contiguous)

    err, dev0 = cu.cuDeviceGet(0)
    check(err, "device")
    err, prim_ctx = cu.cuDevicePrimaryCtxRetain(dev0)
    check(err, "retain")
    (err,) = cu.cuCtxPushCurrent(prim_ctx)
    check(err, "push")
    err, mod = cu.cuModuleLoadData(ptx)
    check(err, "load module")
    err, fn = cu.cuModuleGetFunction(mod, b"ss_test")
    check(err, "get fn")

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
        buf = torch.frombuffer(bytes(host), dtype=torch.uint8).clone().cuda()
        return buf

    a_gmem = A.contiguous()   # read directly by the kernel, no tensor map
    tmap_b = make_tmap(B.contiguous(), K, N)
    out = torch.zeros((128, 32), dtype=torch.float32, device=dev)
    # Each arg's backing array MUST stay alive (a separate Python reference) until cuLaunchKernel
    # returns -- a comprehension building throwaway np.array([a]) objects risks the GC freeing them
    # before the driver call reads arg_ptrs (a real bug caught here, not a style preference).
    arg_bufs = [np.array([a_gmem.data_ptr()], dtype=np.uint64), np.array([tmap_b.data_ptr()], dtype=np.uint64),
                np.array([out.data_ptr()], dtype=np.uint64)]
    arg_ptrs = np.array([a.ctypes.data for a in arg_bufs], dtype=np.uint64)
    smem = 8192 + 8192 + 64
    (err,) = cu.cuFuncSetAttribute(fn, cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, smem)
    check(err, "set smem")
    err, stream = cu.cuStreamCreate(0)
    check(err, "stream")
    (err,) = cu.cuLaunchKernel(fn, 1, 1, 1, 128, 1, 1, smem, stream, arg_ptrs.ctypes.data, 0)
    check(err, "launch")
    (err,) = cu.cuStreamSynchronize(stream)
    check(err, "sync")

    raw = out.cpu()
    print("raw[0,:8] =", raw[0, :8].tolist(), flush=True)
    print("ref[0,:8] (A@B.T) =", ref[0, :8].tolist(), flush=True)
    print("ref.T[0,:8] (A.T@B style sanity) =", (A.float() @ B.float())[0, :8].tolist() if A.shape[1] == B.shape[0] else "n/a", flush=True)
    # Does ANY permutation of raw match ref closely? Report max|raw| and max|ref| and whether raw is
    # all zero / nan / plausible-magnitude, as a first sanity signal before attempting the full
    # thread/reg -> (row,col) unpermute.
    print("raw stats: min", raw.min().item(), "max", raw.max().item(), "mean|.|", raw.abs().mean().item(), flush=True)
    print("ref stats: min", ref.min().item(), "max", ref.max().item(), "mean|.|", ref.abs().mean().item(), flush=True)

    # Is raw a full bijective permutation of ref (same 4096 values, different (thread,reg)->(row,col)
    # order)? Sort both flattened value sets and compare -- decouples "is the computation correct" from
    # "do we know the exact accumulator layout formula" (the latter only matters once real output needs
    # to be written out in the right place, deferred to gate 2/3).
    raw_sorted, _ = torch.sort(raw.flatten())
    ref_sorted, _ = torch.sort(ref.cpu().flatten())
    perm_err = (raw_sorted - ref_sorted).abs().max().item()
    print(f"sorted-value bijection check: max|raw_sorted - ref_sorted| = {perm_err:.3e} "
          f"(near 0 => same value set, just permuted; large => genuinely wrong)", flush=True)

    # Accumulator layout per a public working reference (pranjalssh/fast.cu matmul_11.cuh ST() macro):
    # lane=tid%32, warp=tid/32, row=warp*16+lane/4 (+8 for reg groups 2,3,6,7); n_group=reg//8,
    # col=n_group*16 + 2*(lane%4) (+8 for reg groups 4-7) (+1 for odd reg within its pair).
    recon = torch.zeros((M, N))
    row_off = [0, 0, 8, 8, 0, 0, 8, 8]
    col_off = [0, 1, 0, 1, 8, 9, 8, 9]
    for tid in range(128):
        lane, warp = tid % 32, tid // 32
        row_base = warp * 16 + lane // 4
        col_base = 2 * (lane % 4)
        for g in range(4):           # n_group (w/16)
            for r in range(8):       # reg within the group
                row = row_base + row_off[r]
                col = g * 16 + col_base + col_off[r]
                recon[row, col] = raw[tid, g * 8 + r]
    layout_err = (recon - ref.cpu()).abs().max().item()
    print(f"reconstructed-with-known-layout max|recon - ref| = {layout_err:.3e} "
          f"(near 0 confirms the exact (thread,reg)->(row,col) formula)", flush=True)


main()
