"""H132: dense "sk2" core (design spec 2, our own code): swapped-operand TMA-ring GEMV over the 12-bit weight code.

out[T, N] = x[T, K] @ W[N, K]^T for T <= 16 (TOKR 8/16), W stored as the 12-bit code (low byte + 4-bit sign/exponent-window
code, one exponent window per matrix, exact escape correction), stage-major so all CTAs stream one contiguous region.
CTA = 8 K-warps (one 64-K unit per warp per stage) + 1 producer warp; each CTA owns R = 8*NT output rows over the whole K
(no cross-CTA reduction). Ring: one bulk copy of the stage's weights (24 KB at NT 4) + 8 TMA boxes of x (64 K x TOKR rows,
128B swizzle) per stage on a full mbarrier; empty barrier = 8 warp arrivals, released after the warp has loaded its x
fragments (ldmatrix) and weight words (ld.shared) into registers, BEFORE decoding. Tokens are the mma M operand (A, rows >= T
zero from the TMA OOB fill), decoded weights the N operand (B). Escapes: per-CTA table applied after the loop.
    OKC_WS=decode-h132 tools/h100/run.sh --lock python muse_decode_layer/dev/h132_sk2.py [T N K]
"""
import ctypes
import importlib.util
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
    err, prog = nvrtc.nvrtcCreateProgram(src.encode(), b"h132.cu", 0, [], [])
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
typedef unsigned short u16;
struct alignas(16) U4 { u32 x, y, z, w; };
#ifndef TOKR
#define TOKR 8            // tokens per x box: 8 (T <= 8) or 16
#endif
#ifndef NT
#define NT 4              // n8 tiles per warp = rows per CTA / 8
#endif
#ifndef NS
#define NS 5              // ring depth (stages)
#endif
#define UPS 8             // 64-K units per stage = K warps
#define STAGE_K 512
#define W_STAGE (UPS * NT * 768)          // weight bytes per stage per CTA
#define XS 144                            // x row stride in smem (128 B of data + 16 B pad: conflict-free ldmatrix without a swizzle)
#define X_STAGE (UPS * TOKR * XS)        // x bytes per stage (upper bound)
#define STAGE_BYTES_RAW (W_STAGE + X_STAGE)
#define STAGE_BYTES ((STAGE_BYTES_RAW + 1023) / 1024 * 1024)
#define RROWS (NT * 8)

__device__ __forceinline__ u32 smem_u32(const void* p) {
  u32 a;
  asm("{ .reg .u64 t; cvta.to.shared.u64 t, %1; cvt.u32.u64 %0, t; }" : "=r"(a) : "l"(p));
  return a;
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
__device__ __forceinline__ void tma_load_2d(u32 dst, const void* tmap, int x, int y, u32 mbar) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
               :: "r"(dst), "l"(tmap), "r"(x), "r"(y), "r"(mbar) : "memory");
}
__device__ __forceinline__ void bulk_load(u32 dst, const void* src, u32 bytes, u32 mbar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(mbar) : "memory");
}
__device__ __forceinline__ u32 prmt(u32 a, u32 b, u32 sel) {
  u32 d;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(sel));
  return d;
}
__device__ __forceinline__ void mma16816(float* c, u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ float bf2f(u32 bits16) { return __uint_as_float(bits16 << 16); }

// Decode 8 weights: low bytes l0 (weights 0-3), l1 (4-7), code word c (byte j: code of weight j in the low nibble,
// of weight j+4 in the high nibble); returns bf16x2 pairs (0,1),(2,3),(4,5),(6,7).
__device__ __forceinline__ void decode8(u32 l0, u32 l1, u32 c, u32 base4, u32& r0, u32& r1, u32& r2, u32& r3) {
  const u32 c03 = c & 0x0F0F0F0Fu, c47 = (c >> 4) & 0x0F0F0F0Fu;
  const u32 h03 = ((c03 & 0x07070707u) + base4) | ((c03 << 4) & 0x80808080u);
  const u32 h47 = ((c47 & 0x07070707u) + base4) | ((c47 << 4) & 0x80808080u);
  r0 = prmt(l0, h03, 0x5140);
  r1 = prmt(l0, h03, 0x7362);
  r2 = prmt(l1, h47, 0x5140);
  r3 = prmt(l1, h47, 0x7362);
}

extern "C" __global__ void __launch_bounds__(288, 1) sk2_gemv(
    const char* __restrict__ wq,            // stage-major: [stage][cta][unit][nt][768]
    const bf16_dummy* __restrict__ xg,      // x [T, K] bf16 row-major
    const int* __restrict__ esc_off, const int* __restrict__ esc_rk, const u32* __restrict__ esc_val,
    u16* __restrict__ out, int T, int N, int K, u32 base4) {
  extern __shared__ __align__(1024) char smem[];
  __shared__ float red[8][16][RROWS + 1];
  __shared__ float escsum[16][RROWS];
  const u32 ring = smem_u32(smem);
  const u32 full0 = ring + NS * STAGE_BYTES;
  const u32 empty0 = full0 + NS * 8;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int nstg = K / STAGE_K;
  const int cta = blockIdx.x;
  if (tid == 0) {
    if (ring & 1023) __trap();
    for (int s = 0; s < NS; ++s) { mbar_init(full0 + 8 * s, 1); mbar_init(empty0 + 8 * s, 8); }
    fence_barrier_init();
  }
  {  // x rows >= T stay zero for the whole kernel (the bulk copies only write rows < T)
    for (int i = tid; i < NS * UPS * (TOKR) * (XS / 4); i += blockDim.x) {
      const int w4 = i % (XS / 4), r = (i / (XS / 4)) % TOKR, rest = i / ((XS / 4) * TOKR);
      if (r >= T) *(u32*)(smem + (rest / UPS) * STAGE_BYTES + W_STAGE + ((rest % UPS) * TOKR + r) * XS + w4 * 4) = 0u;
    }
  }
  __syncthreads();

  if (warp == 8) {
    // ---------------------------------------------------------------- producer (all lanes: lane 0 weights + barrier, lanes split the x rows)
    const u32 xbytes = UPS * T * 128;
    for (int s = 0; s < nstg; ++s) {
      const int slot = s % NS;
      if (lane == 0) mbar_wait(empty0 + 8 * slot, ((s / NS) & 1) ^ 1);
      __syncwarp();
      const u32 dst = ring + slot * STAGE_BYTES;
      if (lane == 0) {
        mbar_expect_tx(full0 + 8 * slot, W_STAGE + xbytes);
        bulk_load(dst, wq + ((size_t)s * gridDim.x + cta) * W_STAGE, W_STAGE, full0 + 8 * slot);
      }
      for (int i = lane; i < UPS * T; i += 32) {
        const int u = i % UPS, tok = i / UPS;
        bulk_load(dst + W_STAGE + (u * TOKR + tok) * XS, xg + (size_t)tok * K + s * STAGE_K + u * 64, 128, full0 + 8 * slot);
      }
      __syncwarp();
    }
  } else {
    // ---------------------------------------------------------------- consumers: warp = K unit within the stage
    float acc[NT][4];
#pragma unroll
    for (int i = 0; i < NT; ++i) { acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.f; }
    const int g = lane >> 2, t = lane & 3;
    // ldmatrix addressing into the swizzled x box of this warp's unit (rows = tokens, 128 B per row)
#if TOKR == 16
    const int xrow = (lane & 7) + 8 * ((lane >> 3) & 1), xhi = lane >> 4;
#else
    const int xrow = lane & 7, xhi = (lane >> 3) & 1;
#endif
    for (int s = 0; s < nstg; ++s) {
      const int slot = s % NS;
      mbar_wait(full0 + 8 * slot, (s / NS) & 1);
      const u32 sb = ring + slot * STAGE_BYTES;
      const u32 xb = sb + W_STAGE + warp * TOKR * XS;
      const char* wb = smem + slot * STAGE_BYTES + warp * (NT * 768);
      u32 xa[4][4];
#pragma unroll
      for (int kt = 0; kt < 4; ++kt) {
        const u32 addr = xb + xrow * XS + ((2 * kt + xhi) << 4);
#if TOKR == 16
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                     : "=r"(xa[kt][0]), "=r"(xa[kt][1]), "=r"(xa[kt][2]), "=r"(xa[kt][3]) : "r"(addr));
#else
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];" : "=r"(xa[kt][0]), "=r"(xa[kt][2]) : "r"(addr));
        xa[kt][1] = 0u; xa[kt][3] = 0u;
#endif
      }
      U4 lw[NT];
      uint2 cw[NT];
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) {
        lw[nt] = *(const U4*)(wb + nt * 768 + lane * 16);
        cw[nt] = *(const uint2*)(wb + nt * 768 + 512 + lane * 8);
      }
      __syncwarp();
      if (lane == 0) mbar_arrive(empty0 + 8 * slot);     // slot released: everything is in registers
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) {
        u32 b[8];
        decode8(lw[nt].x, lw[nt].y, cw[nt].x, base4, b[0], b[1], b[2], b[3]);
        decode8(lw[nt].z, lw[nt].w, cw[nt].y, base4, b[4], b[5], b[6], b[7]);
#pragma unroll
        for (int kt = 0; kt < 4; ++kt)
          mma16816(acc[nt], xa[kt][0], xa[kt][1], xa[kt][2], xa[kt][3], b[2 * kt], b[2 * kt + 1]);
      }
    }
    // partial sums to smem: C frag rows = tokens (g, g+8), cols = weight rows nt*8 + 2t (+1)
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
      red[warp][g][nt * 8 + 2 * t] = acc[nt][0];
      red[warp][g][nt * 8 + 2 * t + 1] = acc[nt][1];
      red[warp][g + 8][nt * 8 + 2 * t] = acc[nt][2];
      red[warp][g + 8][nt * 8 + 2 * t + 1] = acc[nt][3];
    }
  }
  // escapes: exact correction of out-of-window weights (true - decoded) against x
  for (int i = tid; i < 16 * RROWS; i += blockDim.x) escsum[i / RROWS][i % RROWS] = 0.f;
  __syncthreads();
  {
    const int e0 = esc_off[cta], e1 = esc_off[cta + 1];
    for (int e = e0 + tid; e < e1; e += blockDim.x) {
      const int rk = esc_rk[e];
      const int row = rk >> 16, k = rk & 0xFFFF;
      const u32 v = esc_val[e];
      const float wt = bf2f(v & 0xFFFFu), wd = bf2f(v >> 16);
      for (int tok = 0; tok < T; ++tok) {
        const float xv = bf2f(((const u16*)xg)[(size_t)tok * K + k]);
        atomicAdd(&escsum[tok][row], fmaf(wt, xv, -wd * xv));
      }
    }
  }
  __syncthreads();
  for (int i = tid; i < T * RROWS; i += blockDim.x) {
    const int tok = i / RROWS, row = i % RROWS;
    float v = escsum[tok][row];
#pragma unroll
    for (int w = 0; w < 8; ++w) v += red[w][tok][row];
    // round to nearest even bf16
    u32 b = __float_as_uint(v);
    b += 0x7FFFu + ((b >> 16) & 1u);
    out[(size_t)tok * N + (size_t)cta * RROWS + row] = (u16)(b >> 16);
  }
}
"""

SRC = SRC.replace("const bf16_dummy* __restrict__ xg,", "const u16* __restrict__ xg,").replace("((const u16*)xg)[", "(xg)[")


def make_tmap(t, k, rows, box_rows):
    res = cu.cuTensorMapEncodeTiled(
        cu.CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, t.data_ptr(),
        [cu.cuuint64_t(k), cu.cuuint64_t(rows)], [cu.cuuint64_t(k * 2)],
        [cu.cuuint32_t(64), cu.cuuint32_t(box_rows)], [cu.cuuint32_t(1), cu.cuuint32_t(1)],
        cu.CUtensorMapInterleave.CU_TENSOR_MAP_INTERLEAVE_NONE,
        cu.CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_128B,
        cu.CUtensorMapL2promotion.CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
        cu.CUtensorMapFloatOOBfill.CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE)
    e, tmap = res[0], res[1]
    if int(e) != 0:
        raise RuntimeError(f"tensor map: {e}")
    host = bytearray(ctypes.string_at(tmap.getPtr(), 128))
    return torch.frombuffer(bytes(host), dtype=torch.uint8).clone().cuda()


def pack_sk2(w, nt=4):
    """w [N, K] bf16 (cuda) -> dict(wq stage-major uint8, esc_off, esc_rk, esc_val, base4, n_escapes, nbytes)."""
    n, k = w.shape
    rows_cta = nt * 8
    assert n % rows_cta == 0 and k % 512 == 0
    dev = w.device
    nb, ku = n // 8, k // 64
    lane = torch.arange(32, device=dev)
    g, t = lane // 4, lane % 4
    # lane's 16 weights: e = 4*kt + j, j: (2t, 2t+1, 2t+8, 2t+9)
    j_off = torch.stack([2 * t, 2 * t + 1, 2 * t + 8, 2 * t + 9], 1)                        # [32, 4]
    kk = (torch.arange(4, device=dev)[None, :, None] * 16 + j_off[:, None, :]).reshape(32, 16)   # [32, 16] k offset in unit
    a = w.view(nb, 8, ku, 64).permute(0, 2, 1, 3).reshape(nb, ku, 8 * 64)
    idx = (g[:, None] * 64 + kk).reshape(-1)                                                 # [32*16]
    wl = a[:, :, idx].reshape(nb, ku, 32, 16)                                                 # bf16 [nb, ku, lane, e]
    bits = wl.view(torch.int16).to(torch.int32) & 0xFFFF
    top7 = (bits >> 8) & 0x7F
    sign = bits >> 15
    counts = torch.bincount(top7.flatten(), minlength=128)
    window = torch.stack([counts[b:b + 8].sum() for b in range(121)])
    base = int(window.argmax())
    off = top7 - base
    inwin = (off >= 0) & (off <= 7)
    code = ((sign << 3) | torch.where(inwin, off, torch.zeros_like(off))).to(torch.int32)    # [nb, ku, 32, 16]
    low = (bits & 0xFF).to(torch.uint8).contiguous()                                          # [nb, ku, 32, 16]
    cg = code.view(nb, ku, 32, 2, 8)
    word = (cg[..., 0:4] | (cg[..., 4:8] << 4))                                               # [.., 2, 4] nibble-merged bytes
    cwords = (word[..., 0] | (word[..., 1] << 8) | (word[..., 2] << 16) | (word[..., 3] << 24)).to(torch.int64)  # [nb, ku, 32, 2]
    cwords = torch.where(cwords >= 2**31, cwords - 2**32, cwords).to(torch.int32)
    blob = torch.cat([low.reshape(nb, ku, 512), cwords.view(torch.uint8).reshape(nb, ku, 256)], 2)   # [nb, ku, 768]
    ncta = n // rows_cta
    ns = k // 512
    # nb = cta * nt + ntile ; ku = stage * 8 + unit -> [stage][cta][unit][ntile][768]
    blob = blob.view(ncta, nt, ns, 8, 768).permute(2, 0, 3, 1, 4).contiguous()
    # escapes
    esc = (~inwin).nonzero()                         # [E, 4] (nb, ku, lane, e), row-major sorted
    rb, kb, ln, e = esc[:, 0], esc[:, 1], esc[:, 2], esc[:, 3]
    row = rb * 8 + (ln // 4)
    kcol = kb * 64 + kk[ln, e]
    cta_of = row // rows_cta
    order = torch.argsort(cta_of, stable=True)
    row, kcol, cta_of, rb, kb, ln, e = (v[order] for v in (row, kcol, cta_of, rb, kb, ln, e))
    true_bits = bits[rb, kb, ln, e]
    dec_bits = (sign[rb, kb, ln, e] << 15) | (base << 8) | (true_bits & 0xFF)
    packed = true_bits.to(torch.int64) | (dec_bits.to(torch.int64) << 16)
    esc_val = torch.where(packed >= 2**31, packed - 2**32, packed).to(torch.int32).contiguous()
    esc_rk = (((row % rows_cta) << 16) | kcol).to(torch.int32).contiguous()
    cnt = torch.bincount(cta_of, minlength=ncta)
    esc_off = torch.cat([torch.zeros(1, dtype=torch.int64, device=dev), cnt.cumsum(0)]).to(torch.int32)
    base4 = base * 0x01010101
    return dict(wq=blob, esc_off=esc_off, esc_rk=esc_rk, esc_val=esc_val, base4=base4, n_escapes=int(esc.shape[0]),
                nbytes=blob.numel(), ncta=ncta, base=base)


class SK2:
    def __init__(self, pk, tokr, nt=4, ns=5, N=4096, K=8192):
        self.pk, self.tokr, self.nt, self.ns, self.N, self.K = pk, tokr, nt, ns, N, K
        defs = [f"-DTOKR={tokr}", f"-DNT={nt}", f"-DNS={ns}"]
        ptx = nvrtc_compile(SRC, ["--std=c++17", "--gpu-architecture=sm_90a"] + defs)
        err, dev0 = cu.cuDeviceGet(0)
        check(err, "device")
        err, ctx = cu.cuDevicePrimaryCtxRetain(dev0)
        check(err, "retain")
        (err,) = cu.cuCtxPushCurrent(ctx)
        check(err, "push")
        err, mod = cu.cuModuleLoadData(ptx)
        check(err, "load")
        err, self.fn = cu.cuModuleGetFunction(mod, b"sk2_gemv")
        check(err, "fn")
        stage = (8 * nt * 768 + 8 * tokr * 144 + 1023) // 1024 * 1024
        self.smem = ns * stage + 2 * ns * 8 + 64
        (err,) = cu.cuFuncSetAttribute(self.fn, cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, self.smem)
        check(err, "smem attr")

    def __call__(self, x, out, tmap=None):
        T = x.shape[0]
        pk = self.pk
        arg_bufs = [np.array([pk["wq"].data_ptr()], dtype=np.uint64),
                    np.array([x.data_ptr()], dtype=np.uint64), np.array([pk["esc_off"].data_ptr()], dtype=np.uint64),
                    np.array([pk["esc_rk"].data_ptr()], dtype=np.uint64), np.array([pk["esc_val"].data_ptr()], dtype=np.uint64),
                    np.array([out.data_ptr()], dtype=np.uint64), np.array([T], dtype=np.int32),
                    np.array([self.N], dtype=np.int32), np.array([self.K], dtype=np.int32),
                    np.array([pk["base4"] & 0xFFFFFFFF], dtype=np.uint32)]
        arg_ptrs = np.array([a.ctypes.data for a in arg_bufs], dtype=np.uint64)
        stream = torch.cuda.current_stream().cuda_stream
        (err,) = cu.cuLaunchKernel(self.fn, pk["ncta"], 1, 1, 288, 1, 1, self.smem, stream, arg_ptrs.ctypes.data, 0)
        check(err, "launch")


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


def main():
    dev = torch.device("cuda")
    N, K = 4096, 8192
    torch.manual_seed(0)
    w = (torch.randn((N, K), device=dev) / K ** 0.5).to(torch.bfloat16).contiguous()
    pk = pack_sk2(w)
    print(f"packed: {pk['nbytes'] / 1e6:.2f} MB (12-bit code {N * K * 1.5 / 1e6:.2f} MB), escapes {pk['n_escapes']} "
          f"({pk['n_escapes'] / (N * K) * 100:.4f}%), base {pk['base']}, per-CTA max "
          f"{int((pk['esc_off'][1:] - pk['esc_off'][:-1]).max())}", flush=True)
    for T, tokr in ((1, 8), (8, 8), (16, 16)):
        x = torch.randn((T, K), device=dev).to(torch.bfloat16).contiguous()
        ref = (x.float() @ w.float().T)
        out = torch.zeros((T, N), dtype=torch.bfloat16, device=dev)
        k = SK2(pk, tokr, ns=4 if tokr == 16 else 5)
        k(x, out)
        torch.cuda.synchronize()
        err = (out.float() - ref).norm() / ref.norm()
        maxerr = (out.float() - ref).abs().max().item()
        print(f"T={T} tokr={tokr}: rel err {err:.3e} (bf16 output rounding ~2e-3), max abs {maxerr:.3e}, ref max {ref.abs().max().item():.3e}", flush=True)


def bench():
    ref = load("muse_decode_layer/reference.py", "reference")
    sub = load("muse_decode_layer/dev/h128_compose.py", "submission")
    sub.TUNE_DENSE = False
    weights = ref.generate_weights(ref.WEIGHTS_SEED)
    state = sub.prepare(weights)
    dev = torch.device("cuda")
    N, K = 4096, 8192
    w = weights["pooler"].contiguous()
    pk = pack_sk2(w)
    print(f"packed pooler: {pk['nbytes'] / 1e6:.2f} MB, escapes {pk['n_escapes']}, per-CTA max "
          f"{int((pk['esc_off'][1:] - pk['esc_off'][:-1]).max())}", flush=True)
    flush = torch.ones(128 << 20, dtype=torch.int32, device=dev)
    fo = torch.empty((), dtype=torch.int64, device=dev)

    def graph(fn):
        st = torch.cuda.Stream()
        st.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(st):
            fn(); fn()
        torch.cuda.current_stream().wait_stream(st)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            fn()
        torch.cuda.synchronize()
        return g

    def replay(g):
        torch.sum(flush, 0, out=fo)
        a, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record(); g.replay(); e.record()
        torch.cuda.synchronize()
        return 1000 * a.elapsed_time(e)

    empty = statistics.median(replay(graph(lambda: flush[:1].add_(0))) for _ in range(30))
    print(f"replay floor {empty:.2f} us", flush=True)
    gen = torch.Generator(device=dev).manual_seed(5)
    for T, tokr in ((1, 8), (8, 8), (16, 16)):
        x = torch.randn((T, K), generator=gen, device=dev).to(torch.bfloat16).contiguous()
        ref_out = (x.float() @ w.float().T)
        po = sub._dense(x, "pooler", N, state)
        res = {"prod": graph(lambda: sub._dense(x, "pooler", N, state))}
        err_p = float((po.float() - ref_out).norm() / ref_out.norm())
        tmap = None
        out = torch.zeros((T, N), dtype=torch.bfloat16, device=dev)
        errs = {}
        for ns in (3, 4, 5, 6):
            if ((8 * 4 * 768 + 8 * tokr * 144 + 1023) // 1024 * 1024) * ns + 1024 > 205 * 1024:
                continue
            k = SK2(pk, tokr, ns=ns)
            k(x, out, tmap)
            torch.cuda.synchronize()
            errs[ns] = float((out.float() - ref_out).norm() / ref_out.norm())
            res[f"sk2 ns{ns}"] = graph(lambda k=k: k(x, out, tmap))
        times = {name: statistics.median(replay(g) for _ in range(40)) - empty for name, g in res.items()}
        print(f"T={T}: prod pooler {times['prod']:.2f} us (err {err_p:.1e}) | " +
              " | ".join(f"{n} {t:.2f} us (err {errs[int(n[-1])]:.1e})" for n, t in times.items() if n != "prod"), flush=True)


if __name__ == "__main__":
    if "--bench" in sys.argv:
        bench()
    else:
        main()
