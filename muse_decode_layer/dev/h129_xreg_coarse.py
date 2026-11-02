"""H129: operand-swapped (X tokens = wgmma A from REGISTERS via ldmatrix, dequantized W tile = wgmma B from smem)
dequant+wgmma pipeline with a COARSE mbarrier handoff, throughput + correctness gate (H112 gate 2, re-based on
unique throughput: production's per-pass 26 values/clk/SM divided by rho 1.68 (T=256) / 1.29 (T=128)).

CTA = consumer warpgroup (tid 0-127) + 4 dequant warps (tid 128-255). One ring buffer = NR W rows x KC K
(KC/64 sub-boxes of [NR][128 B], H122 128B swizzle), consumed by KC/16 wgmma m64nNRk16 (M = 64 tokens). X is a
static 64-token x KC tile TMA-loaded once; every k-step's A fragment is read from it with ldmatrix (XLOAD=1,
real work) or is a register placeholder (XLOAD=0). full[b]=128 arrivals (dequant threads after
fence.proxy.async), empty[b]=4 (lane 0 of each consumer warp after wgmma.wait_group has retired the group).
W compressed layout in global per buffer: [sub-box][row][32 B] (E2M1 codes, 2 U4 per row per sub-box).
    OKC_WS=decode-h129 tools/h100/run.sh --lock python muse_decode_layer/dev/h129_xreg_coarse.py [--sweep | --one ... | --prof ...]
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
    err, prog = nvrtc.nvrtcCreateProgram(src.encode(), b"h129.cu", 0, [], [])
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


def wgmma_rs_src(n):
    nacc = n // 2
    outs = ", ".join(f'"+f"(acc[{i}])' for i in range(nacc))
    regs = ",".join(f"%{i}" for i in range(nacc))
    return f'''
__device__ __forceinline__ void wgmma_rs_n{n}(float* acc, u32 a0, u32 a1, u32 a2, u32 a3, u64 desc_b) {{
  asm volatile(
    "{{\\n.reg .pred p;\\nsetp.ne.b32 p, 1, 0;\\n"
    "wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 "
    "{{{regs}}}, "
    "{{%{nacc},%{nacc + 1},%{nacc + 2},%{nacc + 3}}}, %{nacc + 4}, p, 1, 1, 0;\\n}}\\n"
    : {outs}
    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc_b));
}}
'''


SRC = r"""
typedef unsigned int u32;
typedef unsigned long long u64;
struct alignas(16) U4 { u32 x, y, z, w; };
#ifndef NB
#define NB 2          // >= 2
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
#ifndef NR
#define NR 128        // W rows per ring buffer = wgmma N
#endif
#ifndef KC
#define KC 128        // K per ring buffer
#endif
#ifndef NPT
#define NPT 128       // dequant (producer) threads per CTA
#endif
#ifndef XLOAD
#define XLOAD 1       // 1 = real ldmatrix A fragments from the X tile every k-step; 0 = register placeholders
#endif
#ifndef NOMMA
#define NOMMA 0
#endif
#ifndef NOWRITE
#define NOWRITE 0
#endif
#ifndef NOPROD
#define NOPROD 0
#endif
#define NSUB (KC / 64)            // 64-K sub-boxes per buffer
#define KSTEPS (KC / 16)
#define BUF_BYTES (NR * KC * 2)
#define XBYTES (KC * 128)         // 64 tokens x KC bf16
#define NACC (NR / 2)
#define NU (NR * 2 / NPT)         // U4 per thread per sub-box
#define NLD (NSUB * NU)           // U4 per thread per buffer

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
__device__ __forceinline__ void ldsm_x4(u32 addr, u32& r0, u32& r1, u32& r2, u32& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
//WGMMA_RS//

// smem (dynamic, 1024-aligned): X [XBYTES] | W ring [NB][BUF_BYTES] | full[NB] | empty[NB] | xbar.
extern "C" __global__ void __launch_bounds__(128 + NPT, NSM) g2_xreg(
    const U4* __restrict__ wq, const void* __restrict__ tmap_x, float* __restrict__ out_acc,
    long long* __restrict__ out_clk, int ITERS) {
  extern __shared__ __align__(1024) char smem[];
  const u32 x_addr = smem_u32(smem);
  const u32 w_base = x_addr + XBYTES;
  const u32 full0 = w_base + NB * BUF_BYTES;
  const u32 empty0 = full0 + NB * 8;
  const u32 xbar = empty0 + NB * 8;
  const int tid = threadIdx.x;
  if (tid == 0) {
    if (x_addr & 1023) __trap();
    for (int b = 0; b < NB; ++b) { mbar_init(full0 + 8 * b, NPT); mbar_init(empty0 + 8 * b, 4); }
    mbar_init(xbar, 1);
    fence_barrier_init();
    mbar_expect_tx(xbar, XBYTES);
    for (int kb = 0; kb < NSUB; ++kb) tma_load_2d(x_addr + kb * 8192, tmap_x, kb * 64, 0, xbar);
  }
  __syncthreads();
  const long long t0 = clock64();

  if (tid >= 128) {
#if NOPROD
    return;
#endif
    // ------------------------------------------------------------ dequant producer (128 threads)
    const int dt = tid - 128;
    const u32 s_lo = 0x70007000u, s_hi = 0x70007000u;
    // per-buffer global layout: [sub-box][NR rows][2 U4] = NR*2 U4 per sub-box; thread covers idx = dt + 128*u
#if COLD
    const U4* src = wq + (size_t)blockIdx.x * ITERS * (NSUB * NR * 2) + dt;
    const int tmask = 0x7fffffff;
#else
    const U4* src = wq + dt;
    const int tmask = 63;
#endif
    constexpr size_t BSTRIDE = NSUB * NR * 2;     // U4 per buffer
    U4 q[P][NLD];
#pragma unroll
    for (int p = 0; p < P; ++p)
#pragma unroll
      for (int l = 0; l < NLD; ++l) q[p][l] = ldg_stream(src + (size_t)(p & tmask) * BSTRIDE + (l / NU) * (NR * 2) + (l % NU) * NPT);
#pragma unroll 1
    for (int it0 = 0; it0 < ITERS; it0 += P) {
#pragma unroll
      for (int p = 0; p < P; ++p) {
        const int it = it0 + p;
        const int buf = it % NB, use = it / NB;
        U4 w[NLD];
#pragma unroll
        for (int l = 0; l < NLD; ++l) w[l] = q[p][l];
        const int itn = it + P;
        if (itn < ITERS) {
#pragma unroll
          for (int l = 0; l < NLD; ++l) q[p][l] = ldg_stream(src + (size_t)(itn & tmask) * BSTRIDE + (l / NU) * (NR * 2) + (l % NU) * NPT);
        }
        mbar_wait(empty0 + 8 * buf, (use & 1) ^ 1);
        const u32 abuf = w_base + buf * BUF_BYTES;
#pragma unroll
        for (int l = 0; l < NLD; ++l) {
          const int sb = l / NU, u = l % NU;
          const int idx = dt + NPT * u;
          const int row = idx >> 1, half = idx & 1, r = row & 7;
          const u32 wbase = abuf + sb * (NR * 128) + (row >> 3) * 1024 + r * 128;
          const u32 wv[4] = {w[l].x, w[l].y, w[l].z, w[l].w};
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            const u32 qq = wv[j];
            u32 a0 = qq & 0x81C081C0u;
            u32 a1 = (qq << 3) & 0x81C081C0u;
            u32 a2 = ((qq << 6) & 0x01C001C0u) | ((qq << 2) & 0x80008000u);
            u32 a3 = ((qq >> 3) & 0x01C001C0u) | ((qq << 1) & 0x80008000u);
            const u32 o0 = bmul(a0, s_lo), o1 = bmul(a1, s_hi), o2 = bmul(a2, s_lo), o3 = bmul(a3, s_hi);
            const int c = half * 4 + j;
            const u32 dst = wbase + ((c ^ r) << 4);
#if NOWRITE
            if (o0 == 0x12345678u && o1 == o2 && o3 == 7u) asm volatile("st.shared.u32 [%0], %1;" :: "r"(dst), "r"(o0) : "memory");
#else
            asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};" :: "r"(dst), "r"(o0), "r"(o1), "r"(o2), "r"(o3) : "memory");
#endif
          }
        }
        fence_proxy_async_shared();
        mbar_arrive(full0 + 8 * buf);
      }
    }
  } else {
    // ------------------------------------------------------------ consumer warpgroup (wgmma, A = X regs, B = W smem)
    mbar_wait(xbar, 0);
    float acc[NACC];
#pragma unroll
    for (int i = 0; i < NACC; ++i) acc[i] = 0.f;
    const int lane = tid & 31, warp = tid >> 5;
    // ldmatrix row address pattern: lane l -> matrix l>>3 (0:(r0-7,k0-7) 1:(r8-15,k0-7) 2:(r0-7,k8-15) 3:(r8-15,k8-15))
    const int xrow = warp * 16 + (lane & 7) + 8 * ((lane >> 3) & 1);
    const int xchunk_hi = lane >> 4;
    const u32 xaddr0 = x_addr + (xrow >> 3) * 1024 + (xrow & 7) * 128;
    // A fragments: two register sets (parity of the k-step); the set the NEXT wgmma reads is refilled with ldmatrix
    // only after wait_group<1> has retired the wgmma that read that set (registers of an in-flight wgmma stay untouched).
    u32 xs[2][4];
#pragma unroll
    for (int b = 0; b < 4; ++b) { xs[0][b] = 0x3c003c00u + (u32)(tid + b); xs[1][b] = 0x3c003c00u + (u32)(tid + 7 + b); }
    auto load_frag = [&](int set, int ks) {
      const int chunk = 2 * (ks & 3) + xchunk_hi;
      ldsm_x4(xaddr0 + (ks >> 2) * 8192 + ((chunk ^ (xrow & 7)) << 4), xs[set][0], xs[set][1], xs[set][2], xs[set][3]);
    };
#if XLOAD
    load_frag(0, 0);
#endif
#pragma unroll 1
    for (int it = 0; it < ITERS; ++it) {
      const int buf = it % NB, use = it / NB;
#if !NOPROD
      mbar_wait(full0 + 8 * buf, use & 1);
#endif
#if NOMMA
      if (lane == 0) mbar_arrive(empty0 + 8 * buf);
      continue;
#endif
      const u32 wb = w_base + buf * BUF_BYTES;
#pragma unroll
      for (int ks = 0; ks < KSTEPS; ++ks) {
        const int set = ks & 1;
        const u64 d = desc_sw128(wb + (ks >> 2) * (NR * 128)) + (u64)((ks & 3) * 32 >> 4);
        wg_fence();
        wgmma_rs_n(NR)(acc, xs[set][0], xs[set][1], xs[set][2], xs[set][3], d);
        wg_commit();
        wg_wait<1>();                       // step before this one retired
#if !NOPROD
        if (ks == 0 && it > 0 && lane == 0) mbar_arrive(empty0 + 8 * ((it - 1) % NB));   // its last k-step just retired
#endif
#if XLOAD
        load_frag(set ^ 1, (ks + 1) % KSTEPS);
#endif
      }
    }
    wg_wait<0>();
    if (out_acc != nullptr) {
#pragma unroll
      for (int i = 0; i < NACC; ++i) out_acc[(size_t)blockIdx.x * 128 * NACC + tid * NACC + i] = acc[i];
    }
    if (tid == 0) out_clk[blockIdx.x] = clock64() - t0;
    if (acc[0] == 12345.f && out_acc != nullptr) out_acc[0] = acc[0];
  }
}
"""


def build_src(NR):
    src = SRC.replace("//WGMMA_RS//", wgmma_rs_src(NR))
    src = src.replace("wgmma_rs_n(NR)", f"wgmma_rs_n{NR}")
    return src


def make_tmap(t, k, rows):
    res = cu.cuTensorMapEncodeTiled(
        cu.CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, t.data_ptr(),
        [cu.cuuint64_t(k), cu.cuuint64_t(rows)], [cu.cuuint64_t(k * 2)],
        [cu.cuuint32_t(64), cu.cuuint32_t(rows)], [cu.cuuint32_t(1), cu.cuuint32_t(1)],
        cu.CUtensorMapInterleave.CU_TENSOR_MAP_INTERLEAVE_NONE,
        cu.CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_128B,
        cu.CUtensorMapL2promotion.CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
        cu.CUtensorMapFloatOOBfill.CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE)
    e, tmap = res[0], res[1]
    if int(e) != 0:
        raise RuntimeError(f"tensor map: {e}")
    host = bytearray(ctypes.string_at(tmap.getPtr(), 128))
    return torch.frombuffer(bytes(host), dtype=torch.uint8).clone().cuda()


def ref_dequant_rows(words):
    """words: uint32 [rows, 8] -> bf16 [rows, 64]; k = 8*c + 2*i + h for word c, output i, half h."""
    w = words.astype(np.uint64)
    M = 0xFFFFFFFF
    q = w
    a0 = q & 0x81C081C0
    a1 = (q << 3) & M & 0x81C081C0
    a2 = (((q << 6) & M) & 0x01C001C0) | (((q << 2) & M) & 0x80008000)
    a3 = ((q >> 3) & 0x01C001C0) | (((q << 1) & M) & 0x80008000)
    res = np.zeros((words.shape[0], 8, 4, 2), dtype=np.float32)
    s = np.float32(2.0) ** 97
    for i, a in enumerate((a0, a1, a2, a3)):
        for h in range(2):
            bits = ((a >> (16 * h)) & 0xFFFF).astype(np.uint16)
            bf = torch.from_numpy(bits.view(np.int16).copy()).view(torch.bfloat16).float().numpy()
            res[:, :, i, h] = bf * s
    return torch.from_numpy(res.reshape(words.shape[0], 64)).to(torch.bfloat16)


def run(NB, P, COLD, NSM, NR, KC, extra=(), do_check=False, ncu=False):
    dev = "cuda"
    NPT = 128
    for e in extra:
        if e.startswith("NPT="):
            NPT = int(e[4:])
    defs = [f"-DNB={NB}", f"-DP={P}", f"-DCOLD={COLD}", f"-DNSM={NSM}", f"-DNR={NR}", f"-DKC={KC}"] + [f"-D{e}" for e in extra]
    ptx = nvrtc_compile(build_src(NR), ["--std=c++17", "--gpu-architecture=sm_90a"] + defs)
    err, dev0 = cu.cuDeviceGet(0)
    check(err, "device")
    err, prim_ctx = cu.cuDevicePrimaryCtxRetain(dev0)
    check(err, "retain")
    (err,) = cu.cuCtxPushCurrent(prim_ctx)
    check(err, "push")
    err, mod = cu.cuModuleLoadData(ptx)
    check(err, "load module")
    err, fn = cu.cuModuleGetFunction(mod, b"g2_xreg")
    check(err, "get fn")
    buf_bytes = NR * KC * 2
    xbytes = KC * 128
    smem = xbytes + NB * buf_bytes + 2 * NB * 8 + 8 + 64
    (err,) = cu.cuFuncSetAttribute(fn, cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, smem)
    check(err, "set smem")
    sms = torch.cuda.get_device_properties(0).multi_processor_count
    torch.manual_seed(0)
    X = (torch.randn((64, KC), device=dev) * 0.1).to(torch.bfloat16).contiguous()
    tmap_x = make_tmap(X, KC, 64)
    err, stream = cu.cuStreamCreate(0)
    check(err, "stream")
    nsub = KC // 64
    u4_per_buf = nsub * NR * 2
    nacc = NR // 2

    def launch(grid, wq, out_acc_ptr, clk, iters):
        arg_bufs = [np.array([wq.data_ptr()], dtype=np.uint64), np.array([tmap_x.data_ptr()], dtype=np.uint64),
                    np.array([out_acc_ptr], dtype=np.uint64), np.array([clk.data_ptr()], dtype=np.uint64),
                    np.array([iters], dtype=np.int32)]
        arg_ptrs = np.array([a.ctypes.data for a in arg_bufs], dtype=np.uint64)
        (err,) = cu.cuLaunchKernel(fn, grid, 1, 1, 128 + NPT, 1, 1, smem, stream, arg_ptrs.ctypes.data, 0)
        check(err, "launch")
        return arg_bufs, arg_ptrs

    result = {}
    if do_check:
        iters = 12
        grid = 2
        wq = torch.randint(0, 256, (grid * iters * u4_per_buf * 16,), dtype=torch.uint8, device=dev)
        out_acc = torch.zeros(grid * 128 * nacc, dtype=torch.float32, device=dev)
        clk = torch.zeros(grid, dtype=torch.int64, device=dev)
        keep = launch(grid, wq, out_acc.data_ptr(), clk, iters)
        (err,) = cu.cuStreamSynchronize(stream)
        check(err, "sync check")
        wqh = wq.view(torch.int32).cpu().numpy().astype(np.uint32).reshape(grid, iters, nsub, NR, 8)
        Xf = X.float().cpu()
        worst, scale = 0.0, 0.0
        for cta in range(grid):
            R = torch.zeros(64, NR)
            for i in range(iters):
                t = wqh[0, i] if not COLD else wqh[cta, i]
                # resident mode reads buffer (it & 63) = it from wq[0:] (same for every CTA)
                Wd = torch.cat([ref_dequant_rows(t[sb]) for sb in range(nsub)], dim=1).float()   # [NR, KC]
                R += Xf @ Wd.T
            got = out_acc[cta * 128 * nacc:(cta + 1) * 128 * nacc].view(128, nacc).cpu()
            D = torch.zeros(64, NR)
            for tid in range(128):
                warp, lane = tid // 32, tid % 32
                for i in range(nacc):
                    j, rr = i // 4, i % 4
                    row = warp * 16 + lane // 4 + 8 * (rr // 2)
                    col = 8 * j + 2 * (lane % 4) + (rr % 2)
                    D[row, col] = got[tid, i]
            worst = max(worst, (D - R).abs().max().item())
            scale = max(scale, R.abs().max().item())
        ok = worst <= 1e-3 * scale + 1e-30
        print(f"  correctness NB={NB} P={P} COLD={COLD} NR={NR} KC={KC} {' '.join(extra)}: max|diff|={worst:.3e} ref max {scale:.3e} "
              f"-> {'PASS' if ok else 'FAIL'}", flush=True)
        result["check"] = ok
        del wq

    ITERS = max(P, (4096 * 4096) // (NR * KC))
    ITERS = ITERS - ITERS % P
    if ncu:
        ITERS = max(P, ITERS // 4)
        ITERS = ITERS - ITERS % P
    grid = sms * NSM
    if COLD:
        wq = torch.randint(0, 256, (grid * ITERS * u4_per_buf * 16,), dtype=torch.uint8, device=dev)
    else:
        wq = torch.randint(0, 256, (64 * u4_per_buf * 16,), dtype=torch.uint8, device=dev)
    clk = torch.zeros(grid, dtype=torch.int64, device=dev)
    flush = torch.empty(512 * 1024 * 1024 // 4, dtype=torch.float32, device=dev)
    keep = launch(grid, wq, 0, clk, ITERS)
    (err,) = cu.cuStreamSynchronize(stream)
    check(err, "sync warmup")
    if ncu:
        return result
    times, cycs = [], []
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
    us, cy = statistics.median(times), statistics.median(cycs)
    values = grid * ITERS * NR * KC
    tb = values * 0.5 / (us * 1e-6) / 1e12
    v_nom = values / (us * 1e-6) / 1.98e9 / sms
    v_cyc = (NSM * ITERS * NR * KC) / cy
    print(f"NB={NB} P={P} COLD={COLD} CTAs/SM={NSM} NR={NR} KC={KC} {' '.join(extra)}: {us:.1f} us | {tb:.2f} TB/s-equiv | "
          f"{v_nom:.1f} v/clk/SM @1.98GHz | {v_cyc:.1f} v/clk/SM by clock64 (sm clk {cy / us * 1e-3:.2f} GHz) "
          f"smem {smem / 1024:.0f} KB", flush=True)
    result.update(us=us, tb=tb, v_nom=v_nom, v_cyc=v_cyc)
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
    "smsp__average_warps_issue_stalled_selected_per_issue_active.ratio",
    "smsp__average_warps_issue_stalled_not_selected_per_issue_active.ratio",
    "smsp__average_warps_issue_stalled_dispatch_stall_per_issue_active.ratio",
    "dram__bytes_read.sum",
    "launch__registers_per_thread",
]


def prof(cfg_args):
    import csv
    import io
    import subprocess
    from pathlib import Path
    out = Path("h100_out/h129")
    out.mkdir(parents=True, exist_ok=True)
    log = out / ("ncu_" + "_".join(cfg_args).replace("=", "") + ".csv")
    if log.exists():
        log.unlink()
    cmd = ["/usr/local/cuda/bin/ncu", "--kernel-name", "g2_xreg", "--launch-count", "1", "--cache-control", "all",
           "--metrics", ",".join(NCU_METRICS), "--csv", "--page", "raw", "--log-file", str(log),
           sys.executable, __file__, "--ncu"] + cfg_args
    r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, check=False)
    print(r.stdout[-400:])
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
    if args and args[0] in ("--ncu", "--cfg", "--one"):
        NB, P, COLD, NSM, NR, KC = (int(a) for a in args[1:7])
        extra = args[7:]
        run(NB, P, COLD, NSM, NR, KC, extra=extra, ncu=(args[0] == "--ncu"), do_check=(args[0] == "--one"))
        return
    # default: correctness of the coarse ring first, then the sweep
    for NR, KC, NB in ((64, 64, 2), (128, 128, 2), (64, 256, 2), (128, 64, 3)):
        run(NB, 2, 1, 2, NR, KC, do_check=True, ncu=False) if False else None
    for NR, KC, NB in ((128, 128, 2), (64, 256, 2)):
        run(NB, 2, 1, 2, NR, KC, do_check=True)
    for NR, KC, NB, P, NSM in ((64, 64, 4, 4, 2), (128, 128, 2, 2, 2), (128, 128, 2, 1, 2), (64, 256, 2, 2, 2), (64, 256, 2, 1, 2),
                               (128, 64, 3, 2, 2), (128, 128, 3, 2, 1), (64, 128, 3, 2, 2), (128, 256, 2, 1, 1)):
        run(NB, P, 1, NSM, NR, KC)


main()
