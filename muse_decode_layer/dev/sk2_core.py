"""sk2 dense core (design spec 2, own code): swapped-operand TMA-ring GEMV over the 12-bit weight code.

Library + standalone harness. out[T, N] = x[T, K] @ W[N, K]^T for T <= 32, W kept as a 12-bit code (low-byte plane +
4-bit sign/exponent-window code plane, one window per matrix, exact escape correction), stage-major so all CTAs stream
one contiguous region. CTA = 8 K-warps (one 64-K unit per warp per stage, tokens = mma A rows, decoded weights = B) +
a producer warp; each CTA owns R = 8*NT output rows over the whole K (no cross-CTA reduction). Ring: one bulk copy of the
stage's weights + 8 TMA boxes of x (64 K x TOKR rows, 128B swizzle) per stage on a full mbarrier; empty barrier = 8 warp
arrivals, released once a warp holds its x fragments and weight words in registers (before decode). PDL build: the first
NPRE=2 weight stages are issued before griddepcontrol.wait, x boxes after it, launch_dependents right after the last
weight stage is issued. The tensor map travels by value as a __grid_constant__ kernel parameter.
    OKC_WS=decode-h134 tools/h100/run.sh --lock python muse_decode_layer/dev/sk2_core.py [--bench]
"""
import ctypes
import statistics
import sys

import numpy as np
import torch

SK2_SRC = r"""
typedef unsigned int u32;
typedef unsigned long long u64;
typedef unsigned short u16;
struct alignas(16) U4 { u32 x, y, z, w; };
struct alignas(64) TMap { u64 v[16]; };
#ifndef TOKR
#define TOKR 8            // x rows per box: 8, 16 or 32
#endif
#ifndef NT
#define NT 4              // n8 tiles per warp: rows per CTA = 8 * NT
#endif
#ifndef PDL
#define PDL 0
#endif
#ifndef MINB
#define MINB 1
#endif
#define NPRE 2
#ifndef ESCCAP
#define ESCCAP 96
#endif
#define MT ((TOKR + 15) / 16)
#define UPS 8
#define STAGE_K 512
#define W_STAGE (UPS * NT * 768)
#define X_STAGE (UPS * TOKR * 128)
#define STAGE_BYTES (W_STAGE + X_STAGE)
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
__device__ __forceinline__ void decode8(u32 l0, u32 l1, u32 c, u32 base4, u32& r0, u32& r1, u32& r2, u32& r3) {
  const u32 c03 = c & 0x0F0F0F0Fu, c47 = (c >> 4) & 0x0F0F0F0Fu;
  const u32 h03 = ((c03 & 0x07070707u) + base4) | ((c03 << 4) & 0x80808080u);
  const u32 h47 = ((c47 & 0x07070707u) + base4) | ((c47 << 4) & 0x80808080u);
  r0 = prmt(l0, h03, 0x5140);
  r1 = prmt(l0, h03, 0x7362);
  r2 = prmt(l1, h47, 0x5140);
  r3 = prmt(l1, h47, 0x7362);
}

extern "C" __global__ void __launch_bounds__(288, MINB) sk2_gemv(
    const char* __restrict__ wq, const __grid_constant__ TMap tmap_x, const u16* __restrict__ xg,
    const int* __restrict__ esc_off, const int* __restrict__ esc_rk, const u32* __restrict__ esc_val,
    u16* __restrict__ out, int T, int N, int K, u32 base4, int NS, float* __restrict__ ws, int* __restrict__ cnt) {
  extern __shared__ __align__(1024) char smem[];
  __shared__ float escsum[TOKR][RROWS];
  const u32 ring = smem_u32(smem);
  const u32 full0 = ring + NS * STAGE_BYTES;
  const u32 empty0 = full0 + NS * 8;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int S = gridDim.y;                         // split-K slices per row group
  const int nstg = K / STAGE_K / S;                // stages of this CTA
  const int stage0 = blockIdx.y * nstg;
  const int kcol0 = stage0 * STAGE_K, kcol1 = kcol0 + nstg * STAGE_K;
  const int cta = blockIdx.x;
  __shared__ int is_last;
#if ESCCAP > 0
  __shared__ float escx[ESCCAP][TOKR];
#endif             // x values of this CTA's escapes, fetched early by the idle producer lanes
  if (tid == 0) {
    if (ring & 1023) __trap();
    for (int s = 0; s < NS; ++s) { mbar_init(full0 + 8 * s, 1); mbar_init(empty0 + 8 * s, 8); }
    fence_barrier_init();
  }
  __syncthreads();

  if (warp == 8) {
    // ---------------------------------------------------------------- producer
    if (lane != 0) {
#if ESCCAP > 0
#if PDL
      asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
      const int e0 = esc_off[cta], e1 = esc_off[cta + 1];
      for (int e = e0 + lane - 1; e < e1 && e - e0 < ESCCAP; e += 31) {
        const int k = esc_rk[e] & 0xFFFF;
        if (k < kcol0 || k >= kcol1) continue;
        for (int tok = 0; tok < T; ++tok) escx[e - e0][tok] = bf2f(xg[(size_t)tok * K + k]);
      }
#endif
    } else {
      const void* tm = &tmap_x;
      for (int s = 0; s < nstg; ++s) {
        const int slot = s % NS;
        mbar_wait(empty0 + 8 * slot, ((s / NS) & 1) ^ 1);
        const u32 dst = ring + slot * STAGE_BYTES;
        mbar_expect_tx(full0 + 8 * slot, STAGE_BYTES);
        bulk_load(dst, wq + ((size_t)(stage0 + s) * gridDim.x + cta) * W_STAGE, W_STAGE, full0 + 8 * slot);
        if (s == nstg - 1) asm volatile("griddepcontrol.launch_dependents;" :::);   // last weight stage issued
#if PDL
        if (s >= NPRE) {
#pragma unroll
          for (int u = 0; u < UPS; ++u) tma_load_2d(dst + W_STAGE + u * TOKR * 128, tm, (stage0 + s) * STAGE_K + u * 64, 0, full0 + 8 * slot);
        }
        if (s == (nstg < NPRE ? nstg : NPRE) - 1) {   // the first NPRE weight stages are in flight: now wait for the predecessor, then x
          asm volatile("griddepcontrol.wait;" ::: "memory");
          for (int p = 0; p <= s; ++p) {
#pragma unroll
            for (int u = 0; u < UPS; ++u)
              tma_load_2d(ring + (p % NS) * STAGE_BYTES + W_STAGE + u * TOKR * 128, tm, (stage0 + p) * STAGE_K + u * 64, 0, full0 + 8 * (p % NS));
          }
        }
#else
#pragma unroll
        for (int u = 0; u < UPS; ++u) tma_load_2d(dst + W_STAGE + u * TOKR * 128, tm, (stage0 + s) * STAGE_K + u * 64, 0, full0 + 8 * slot);
#endif
      }
    }
  } else {
    // ---------------------------------------------------------------- consumers
    float acc[MT][NT][4];
#pragma unroll
    for (int m = 0; m < MT; ++m)
#pragma unroll
      for (int i = 0; i < NT; ++i) { acc[m][i][0] = acc[m][i][1] = acc[m][i][2] = acc[m][i][3] = 0.f; }
    const int g = lane >> 2, t = lane & 3;
#if TOKR >= 16
    const int xrow = (lane & 7) + 8 * ((lane >> 3) & 1), xhi = lane >> 4;
#else
    const int xrow = lane & 7, xhi = (lane >> 3) & 1;
#endif
    for (int s = 0; s < nstg; ++s) {
      const int slot = s % NS;
      mbar_wait(full0 + 8 * slot, (s / NS) & 1);
      const u32 sb = ring + slot * STAGE_BYTES;
      const u32 xb = sb + W_STAGE + warp * TOKR * 128;
      const char* wb = smem + slot * STAGE_BYTES + warp * (NT * 768);
      u32 xa[MT][4][4];
#pragma unroll
      for (int m = 0; m < MT; ++m)
#pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
          const int r = xrow + 16 * m;
          const u32 addr = xb + (r >> 3) * 1024 + (r & 7) * 128 + (((2 * kt + xhi) ^ (r & 7)) << 4);
#if TOKR >= 16
          asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                       : "=r"(xa[m][kt][0]), "=r"(xa[m][kt][1]), "=r"(xa[m][kt][2]), "=r"(xa[m][kt][3]) : "r"(addr));
#else
          asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];" : "=r"(xa[m][kt][0]), "=r"(xa[m][kt][2]) : "r"(addr));
          xa[m][kt][1] = 0u; xa[m][kt][3] = 0u;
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
      if (lane == 0) mbar_arrive(empty0 + 8 * slot);
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) {
        u32 b[8];
        decode8(lw[nt].x, lw[nt].y, cw[nt].x, base4, b[0], b[1], b[2], b[3]);
        decode8(lw[nt].z, lw[nt].w, cw[nt].y, base4, b[4], b[5], b[6], b[7]);
#pragma unroll
        for (int m = 0; m < MT; ++m)
#pragma unroll
          for (int kt = 0; kt < 4; ++kt)
            mma16816(acc[m][nt], xa[m][kt][0], xa[m][kt][1], xa[m][kt][2], xa[m][kt][3], b[2 * kt], b[2 * kt + 1]);
      }
    }
    __syncwarp();
    // stash partials (the ring is dead once every consumer warp has left the loop: sync below before reuse)
    asm volatile("bar.sync 1, 256;" ::: "memory");
    float* red = (float*)smem;                      // [8 warps][TOKR][RROWS + 1]
#pragma unroll
    for (int m = 0; m < MT; ++m)
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) {
        float* rb = red + ((size_t)warp * TOKR) * (RROWS + 1);
        const int r0 = 16 * m + g, r1 = r0 + 8;
        if (r0 < TOKR) { rb[r0 * (RROWS + 1) + nt * 8 + 2 * t] = acc[m][nt][0]; rb[r0 * (RROWS + 1) + nt * 8 + 2 * t + 1] = acc[m][nt][1]; }
        if (r1 < TOKR) { rb[r1 * (RROWS + 1) + nt * 8 + 2 * t] = acc[m][nt][2]; rb[r1 * (RROWS + 1) + nt * 8 + 2 * t + 1] = acc[m][nt][3]; }
      }
  }
  for (int i = tid; i < TOKR * RROWS; i += blockDim.x) escsum[i / RROWS][i % RROWS] = 0.f;
  __syncthreads();
#if PDL
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
  {
    const int e0 = esc_off[cta], e1 = esc_off[cta + 1];
    for (int e = e0 + tid; e < e1; e += blockDim.x) {
      const int rk = esc_rk[e];
      const int row = rk >> 16, k = rk & 0xFFFF;
      if (k < kcol0 || k >= kcol1) continue;
      const u32 v = esc_val[e];
      const float wt = bf2f(v & 0xFFFFu), wd = bf2f(v >> 16);
      for (int tok = 0; tok < T; ++tok) {
#if ESCCAP > 0
        const float xv = (e - e0 < ESCCAP) ? escx[e - e0][tok] : bf2f(xg[(size_t)tok * K + k]);
#else
        const float xv = bf2f(xg[(size_t)tok * K + k]);
#endif
        atomicAdd(&escsum[tok][row], fmaf(wt, xv, -wd * xv));
      }
    }
  }
  __syncthreads();
  const float* red = (const float*)smem;
  if (S == 1) {
    for (int i = tid; i < T * RROWS; i += blockDim.x) {
      const int tok = i / RROWS, row = i % RROWS;
      float v = escsum[tok][row];
#pragma unroll
      for (int w = 0; w < 8; ++w) v += red[((size_t)w * TOKR + tok) * (RROWS + 1) + row];
      u32 b = __float_as_uint(v);
      b += 0x7FFFu + ((b >> 16) & 1u);
      out[(size_t)tok * N + (size_t)cta * RROWS + row] = (u16)(b >> 16);
    }
    return;
  }
  float* mine = ws + ((size_t)(blockIdx.y * gridDim.x + cta) * TOKR) * RROWS;
  for (int i = tid; i < T * RROWS; i += blockDim.x) {
    const int tok = i / RROWS, row = i % RROWS;
    float v = escsum[tok][row];
#pragma unroll
    for (int w = 0; w < 8; ++w) v += red[((size_t)w * TOKR + tok) * (RROWS + 1) + row];
    mine[tok * RROWS + row] = v;
  }
  __threadfence();
  __syncthreads();
  if (tid == 0) is_last = (atomicAdd(&cnt[cta], 1) == S - 1);
  __syncthreads();
  if (!is_last) return;
  __threadfence();
  for (int i = tid; i < T * RROWS; i += blockDim.x) {
    const int tok = i / RROWS, row = i % RROWS;
    float v = 0.f;
    for (int q = 0; q < S; ++q) v += __ldcg(ws + ((size_t)(q * gridDim.x + cta) * TOKR + tok) * RROWS + row);
    u32 b = __float_as_uint(v);
    b += 0x7FFFu + ((b >> 16) & 1u);
    out[(size_t)tok * N + (size_t)cta * RROWS + row] = (u16)(b >> 16);
  }
  if (tid == 0) cnt[cta] = 0;
}
"""


def pack_sk2(w, nt=4):
    """w [N, K] bf16 (cuda) -> dict(wq stage-major uint8, esc_off, esc_rk, esc_val, base4, n_escapes, nbytes, ncta, nt)."""
    n, k = w.shape
    rows_cta = nt * 8
    assert n % rows_cta == 0 and k % 512 == 0
    dev = w.device
    nb, ku = n // 8, k // 64
    lane = torch.arange(32, device=dev)
    g, t = lane // 4, lane % 4
    j_off = torch.stack([2 * t, 2 * t + 1, 2 * t + 8, 2 * t + 9], 1)
    kk = (torch.arange(4, device=dev)[None, :, None] * 16 + j_off[:, None, :]).reshape(32, 16)
    a = w.view(nb, 8, ku, 64).permute(0, 2, 1, 3).reshape(nb, ku, 8 * 64)
    idx = (g[:, None] * 64 + kk).reshape(-1)
    wl = a[:, :, idx].reshape(nb, ku, 32, 16)
    bits = wl.view(torch.int16).to(torch.int32) & 0xFFFF
    top7 = (bits >> 8) & 0x7F
    sign = bits >> 15
    counts = torch.bincount(top7.flatten(), minlength=128)
    window = torch.stack([counts[b:b + 8].sum() for b in range(121)])
    base = int(window.argmax())
    off = top7 - base
    inwin = (off >= 0) & (off <= 7)
    code = ((sign << 3) | torch.where(inwin, off, torch.zeros_like(off))).to(torch.int32)
    low = (bits & 0xFF).to(torch.uint8).contiguous()
    cg = code.view(nb, ku, 32, 2, 8)
    word = (cg[..., 0:4] | (cg[..., 4:8] << 4))
    cwords = (word[..., 0] | (word[..., 1] << 8) | (word[..., 2] << 16) | (word[..., 3] << 24)).to(torch.int64)
    cwords = torch.where(cwords >= 2**31, cwords - 2**32, cwords).to(torch.int32)
    blob = torch.cat([low.reshape(nb, ku, 512), cwords.view(torch.uint8).reshape(nb, ku, 256)], 2)
    ncta, ns = n // rows_cta, k // 512
    blob = blob.view(ncta, nt, ns, 8, 768).permute(2, 0, 3, 1, 4).contiguous()
    esc = (~inwin).nonzero()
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
    return dict(wq=blob, esc_off=esc_off, esc_rk=esc_rk, esc_val=esc_val, base4=(base * 0x01010101) & 0xFFFFFFFF,
                n_escapes=int(esc.shape[0]), nbytes=blob.numel(), ncta=ncta, nt=nt, N=n, K=k, base=base)


ESCCAP = 96   # escape x values prefetched into smem by the idle producer lanes (0 = read x after the loop)


class Sk2Launcher:
    """Compiles sk2_gemv variants (cupy RawModule) and launches them through cuLaunchKernelEx (optionally PDL)."""

    def __init__(self):
        import cupy as cp
        from cuda.bindings import driver as cu
        self.cp, self.cu = cp, cu
        self.fns = {}
        attr = cu.CUlaunchAttribute()
        attr.id = cu.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION
        attr.value.programmaticStreamSerializationAllowed = 1
        self.attr = attr

    @staticmethod
    def fptr(fn):
        for obj in (fn, getattr(fn, "kernel", None)):
            ptr = getattr(obj, "ptr", None)
            if ptr is not None:
                return int(ptr)
        raise AttributeError("no CUfunction pointer")

    def fn(self, tokr, nt, pdl, minb=1):
        key = (tokr, nt, int(pdl), minb)
        if key not in self.fns:
            mod = self.cp.RawModule(code=SK2_SRC, options=("--std=c++17", "-arch=sm_90", f"-DTOKR={tokr}", f"-DNT={nt}",
                                                           f"-DPDL={int(pdl)}", f"-DMINB={minb}", f"-DESCCAP={ESCCAP}"))
            f = mod.get_function("sk2_gemv")
            f.max_dynamic_shared_size_bytes = 200 * 1024
            self.fns[key] = f
        return self.fns[key]

    @staticmethod
    def smem_bytes(tokr, nt, ns):
        return ns * (8 * nt * 768 + 8 * tokr * 128) + 2 * ns * 8 + 64

    def tmap(self, x, tokr):
        cu = self.cu
        T, K = x.shape
        res = cu.cuTensorMapEncodeTiled(
            cu.CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, x.data_ptr(),
            [cu.cuuint64_t(K), cu.cuuint64_t(T)], [cu.cuuint64_t(K * 2)],
            [cu.cuuint32_t(64), cu.cuuint32_t(tokr)], [cu.cuuint32_t(1), cu.cuuint32_t(1)],
            cu.CUtensorMapInterleave.CU_TENSOR_MAP_INTERLEAVE_NONE, cu.CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_128B,
            cu.CUtensorMapL2promotion.CU_TENSOR_MAP_L2_PROMOTION_L2_128B, cu.CUtensorMapFloatOOBfill.CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE)
        if int(res[0]) != 0:
            raise RuntimeError(f"tensor map: {res[0]}")
        return np.frombuffer(ctypes.string_at(res[1].getPtr(), 128), dtype=np.uint64).copy()

    def launch(self, pk, x, out, tokr, ns, pdl=False, S=1, minb=1):
        cu = self.cu
        T, K = x.shape
        nt = pk["nt"]
        f = self.fn(tokr, nt, pdl, minb)
        if S > 1:
            key = ("ws", tokr, S)
            if key not in pk:
                pk[key] = (torch.zeros(S * pk["N"] * tokr, dtype=torch.float32, device=x.device), torch.zeros(pk["ncta"], dtype=torch.int32, device=x.device))
            ws, cnt = pk[key]
        else:
            ws = cnt = out
        smem = self.smem_bytes(tokr, nt, ns)
        args = [np.uint64(pk["wq"].data_ptr()), self.tmap(x, tokr), np.uint64(x.data_ptr()), np.uint64(pk["esc_off"].data_ptr()),
                np.uint64(pk["esc_rk"].data_ptr()), np.uint64(pk["esc_val"].data_ptr()), np.uint64(out.data_ptr()),
                np.int32(T), np.int32(pk["N"]), np.int32(K), np.uint32(pk["base4"]), np.int32(ns), np.uint64(ws.data_ptr()), np.uint64(cnt.data_ptr())]
        store = [np.array(a) for a in args]
        params = np.array([v.ctypes.data for v in store], dtype=np.uint64)
        cfg = cu.CUlaunchConfig()
        cfg.gridDimX, cfg.gridDimY, cfg.gridDimZ = pk["ncta"], S, 1
        cfg.blockDimX, cfg.blockDimY, cfg.blockDimZ = 288, 1, 1
        cfg.sharedMemBytes = smem
        cfg.hStream = cu.CUstream(torch.cuda.current_stream().cuda_stream)
        if pdl:
            cfg.attrs = [self.attr]
            cfg.numAttrs = 1
        else:
            cfg.numAttrs = 0
        res = cu.cuLaunchKernelEx(cfg, cu.CUfunction(self.fptr(f)),
                                  params.ctypes.data, 0)
        err = res[0] if isinstance(res, tuple) else res
        if err != cu.CUresult.CUDA_SUCCESS:
            raise RuntimeError(f"cuLaunchKernelEx: {err}")
        return out


# Plans: (layer, N) -> NT, and per-bucket (TOKR, NS); TOKR from the token count, NS by smem.
def tokr_of(t):
    return 8 if t <= 8 else 16 if t <= 16 else 32


def ns_of(tokr, nt, nstg):
    stage = 8 * nt * 768 + 8 * tokr * 128
    return max(2, min(nstg, 6, (200 * 1024) // stage))


SHAPES = {"qkv_gate": (2304, 8192, 3), "o": (8192, 1024, 4), "pooler": (4096, 8192, 4), "unpooler_s": (1024, 4096, 1),
          "unpooler": (8192, 4096, 8)}
NT_OPTIONS = {"qkv_gate": (3, 2), "o": (4, 8), "pooler": (4,), "unpooler_s": (1,), "unpooler": (8, 4)}


def check_correct(launcher, pk, w, T, ns=None, pdl=False, seed=1):
    dev = w.device
    gen = torch.Generator(device=dev).manual_seed(seed)
    x = torch.randn((T, w.shape[1]), generator=gen, device=dev).to(torch.bfloat16).contiguous()
    ref = x.float() @ w.float().T
    out = torch.zeros((T, w.shape[0]), dtype=torch.bfloat16, device=dev)
    tokr = tokr_of(T)
    launcher.launch(pk, x, out, tokr, ns or ns_of(tokr, pk["nt"], w.shape[1] // 512), pdl)
    torch.cuda.synchronize()
    return float((out.float() - ref).norm() / ref.norm())


def bench_table(prod_fn, weights, log=print, reps=30, buckets=(1, 8, 16, 32), layers=None, ns_list=(-1, 0, 1), seed=5):
    """Paired cold-L2 CUDA-graph A/B per (layer, T): production `prod_fn(x, layer, n)` against sk2 (ring depth from ns_of,
    plus +-1 if ns_list has offsets). Prints one line per bucket with the four-GEMM sum. weights: dict of bf16 [N, K]."""
    dev = torch.device("cuda")
    launcher = Sk2Launcher()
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
    packs = {}
    for name, (N, K, nt0) in SHAPES.items():
        if layers is not None and name not in layers:
            continue
        base = "unpooler" if name.startswith("unpooler") else name
        w = weights[base][:N].contiguous()
        packs[name] = ({nt: pack_sk2(w, nt) for nt in NT_OPTIONS[name]}, w, base)
    gen = torch.Generator(device=dev).manual_seed(seed)
    log(f"sk2 bench: replay floor {empty:.2f} us; packs " + ", ".join(f"{n} {next(iter(p[0].values()))['nbytes'] / 1e6:.1f} MB esc {next(iter(p[0].values()))['n_escapes']}" for n, p in packs.items()))
    for T in buckets:
        tokr = tokr_of(T)
        tot_p, tot_s, cells = 0.0, 0.0, []
        for name, (pks, w, base) in packs.items():
            if name == "unpooler" and T <= 8 or name == "unpooler_s" and T > 8:
                continue
            N, K = w.shape
            x = torch.randn((T, K), generator=gen, device=dev).to(torch.bfloat16).contiguous()
            out = torch.zeros((T, N), dtype=torch.bfloat16, device=dev)
            ref = x.float() @ w.float().T
            gs = {"prod": graph(lambda: prod_fn(x, base, N))}
            for nt, pk in pks.items():
                for d in ns_list:
                    ns0 = max(2, min(K // 512, ns_of(tokr, nt, K // 512) + d))
                    if (8 * nt * 768 + 8 * tokr * 128) * ns0 > 200 * 1024:
                        continue
                    launcher.launch(pk, x, out, tokr, ns0, False)
                    torch.cuda.synchronize()
                    err = float((out.float() - ref).norm() / ref.norm())
                    if err > 4e-3:
                        log(f"sk2 WRONG {name} T{T} nt{nt} ns{ns0}: err {err:.2e}")
                        continue
                    gs[f"nt{nt}ns{ns0}"] = graph(lambda ns0=ns0, pk=pk: launcher.launch(pk, x, out, tokr, ns0, False))
            # interleave the variants round-robin, median per variant
            ts = {k: [] for k in gs}
            for _ in range(reps):
                for k, g in gs.items():
                    ts[k].append(replay(g))
            med = {k: statistics.median(v) - empty for k, v in ts.items()}
            best = min((k for k in med if k != "prod"), key=lambda k: med[k])
            tot_p += med["prod"]
            tot_s += med[best]
            cells.append(f"{name} {med['prod']:.1f}/{med[best]:.1f}({best})")
        log(f"sk2 T={T}: prod/sk2 us per GEMM: " + " | ".join(cells) + f" | sum {tot_p:.1f}/{tot_s:.1f}")


def bench():
    import importlib.util
    def load(path, name):
        spec = importlib.util.spec_from_file_location(name, path)
        m = importlib.util.module_from_spec(spec)
        sys.modules[name] = m
        spec.loader.exec_module(m)
        return m
    sys.path.insert(0, "muse_decode_layer")
    ref = load("muse_decode_layer/reference.py", "reference")
    sub = load("muse_decode_layer/dev/h128_compose.py", "submission")
    sub.TUNE_DENSE = False
    weights = ref.generate_weights(ref.WEIGHTS_SEED)
    state = sub.prepare(weights)
    bench_table(lambda x, layer, n: sub._dense(x, layer, n, state), weights, log=lambda m: print(m, flush=True))


def main():
    dev = torch.device("cuda")
    torch.manual_seed(0)
    launcher = Sk2Launcher()
    for name, (N, K, nt) in SHAPES.items():
        w = (torch.randn((N, K), device=dev) / K ** 0.5).to(torch.bfloat16).contiguous()
        pk = pack_sk2(w, nt)
        errs = []
        for T in (1, 8, 16, 32):
            for pdl in (False, True):
                errs.append(f"T{T}{'p' if pdl else ''}:{check_correct(launcher, pk, w, T, pdl=pdl):.2e}")
        print(f"{name} N{N} K{K} NT{nt}: escapes {pk['n_escapes']} ({pk['n_escapes'] / (N * K) * 100:.4f}%) max/CTA "
              f"{int((pk['esc_off'][1:] - pk['esc_off'][:-1]).max())} | rel err " + " ".join(errs), flush=True)


if __name__ == "__main__":
    if "--bench" in sys.argv:
        bench()
    else:
        main()
