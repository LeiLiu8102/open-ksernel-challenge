# okc: problem=muse_moe_w4a16
"""Routed experts, NVFP4 weights, BF16 activations: a fused W4A16 MoE path for small batches.

Four kernels per call (CuPy/NVRTC-compiled CUDA):
1. route:    one CTA buckets the (token, slot) pairs of the 32 local experts.
2. gemm1:    per warp, 16 weight rows (8 gate + 8 up rows of one expert) x full K x up to 8*NT
             tokens: mma.sync m16n8k16 with weights as A (swap-AB), SiLU(gate)*up fused in the
             epilogue, BF16 intermediate per (token, slot) pair.
3. gemm2:    the same kernel for w2; the epilogue scales by (1 + post_norm_w) and accumulates each
             pair's sum of squares.
4. finalize: RMS-normalise each pair's output, weight it and sum the pairs of each token.

Weights stay NVFP4 (E2M1 codes + E4M3 block scales + FP32 global scale). prepare() only
permutes them (lossless): each lane's 16-byte load holds two complete 16-element blocks (rows g
and g+8 of the MMA tile, block t), arranged so a shift and a mask turn 2 codes into a BF16x2 bit
pattern (value e2m1 * 2^-126); one BF16x2 FMA with the block scale (E4M3 bits moved into a BF16
exponent biased by 2^104) gives e2m1 * scale * 2^-22 exactly, and the global scale times 2^22 is
applied to the FP32 accumulator. The same K permutation is applied when loading x.
"""

import math
import statistics
import time
import types
from typing import TypedDict

import numpy as np
import torch

from nvfp4 import dequantize


class Weights(TypedDict):
    w13: torch.Tensor          # uint8 [256, 2I, H/2], gate rows [0, I) then up rows [I, 2I), packed E2M1
    w13_sf: torch.Tensor       # float8_e4m3fn [256, 2I, H/16]
    w13_gs: torch.Tensor       # float32 [256]
    w2: torch.Tensor           # uint8 [256, H, I/2]
    w2_sf: torch.Tensor        # float8_e4m3fn [256, H, I/16]
    w2_gs: torch.Tensor        # float32 [256]
    post_norm_w: torch.Tensor  # bfloat16 [H], the post-expert RMSNorm's weight (applied as 1 + w)


class Config(TypedDict):
    bs: int           # tokens, M
    d_hidden: int     # H = 4096, the width the MoE block runs its experts at
    d_expert: int     # I = 4096
    n_experts: int    # 256 experts in the model
    local_start: int  # this GPU computes experts [local_start, local_start + local_count)
    local_count: int  # 32: one GPU under 8-way expert parallelism
    top_k: int        # 8
    sharding: str     # "ep8"


class Inputs(TypedDict):
    hidden_states: torch.Tensor  # bfloat16 [M, H]
    topk_ids: torch.Tensor       # int32 [M, 8], global expert ids (0-255)
    topk_weights: torch.Tensor   # float32 [M, 8]
    config: Config


TUNE = False       # dev: self-check every variant and benchmark in prepare(), print results
H = 4096
I = 4096
N_LOCAL = 32
TOP_K = 8
N_EXPERTS = 256
POST_NORM_EPS = 1e-8
SCALE_BIAS = 2.0 ** 22   # dequantized weights carry 2^-22; the accumulator gets it back

# --------------------------------------------------------------------------- CUDA source

CUDA_SRC = r"""
typedef unsigned int u32;
typedef unsigned short u16;
struct alignas(16) U4 { u32 x, y, z, w; };
struct alignas(16) F4 { float x, y, z, w; };
#define FULL 0xffffffffu
extern __shared__ U4 dsmem[];

__device__ __forceinline__ U4 ld_stream(const U4* p) {
  U4 r;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
  return r;
}
typedef unsigned long long u64;
__device__ __forceinline__ u64 policy_evict_first() {
  u64 pol;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
  return pol;
}
__device__ __forceinline__ U4 ld_stream_pol(const U4* p, u64 pol) {
  U4 r;
  asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p), "l"(pol));
  return r;
}
__device__ __forceinline__ void prefetch_l2_last(const void* p) {
  asm volatile("prefetch.global.L2::evict_last [%0];" :: "l"(p));
}
__device__ __forceinline__ U4 ld_nc(const void* p) {
  U4 r;
  asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
  return r;
}
__device__ __forceinline__ void prefetch_l2(const void* p) {
  asm volatile("prefetch.global.L2 [%0];" :: "l"(p));
}
__device__ __forceinline__ u32 smem_u32(const void* p) {
  u32 a;
  asm("{ .reg .u64 t; cvta.to.shared.u64 t, %1; cvt.u32.u64 %0, t; }" : "=r"(a) : "l"(p));
  return a;
}
__device__ __forceinline__ void cp_async16(u32 s, const void* g) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" :: "r"(s), "l"(g) : "memory");
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N>
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory"); }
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
__device__ __forceinline__ void mma16816(float* c, u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
               "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ u16 f2bf(float f) {
  u16 r;
  asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(r) : "f"(f));
  return r;
}
__device__ __forceinline__ u32 f2bf2(float lo, float hi) {
  u32 r;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}
__device__ __forceinline__ int ld_cg(const int* p) {
  int v;
  asm volatile("ld.global.cg.s32 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
}
// Programmatic dependent launch: no-ops unless the kernel was launched with the PDL attribute.
__device__ __forceinline__ void griddep_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
__device__ __forceinline__ void griddep_launch() { asm volatile("griddepcontrol.launch_dependents;" :::); }
__device__ __forceinline__ void red_add(float* p, float v) {
  asm volatile("red.global.add.f32 [%0], %1;" :: "l"(p), "f"(v) : "memory");
}

// ---------------------------------------------------------------- routing
extern "C" __global__ void route_kernel(const int* __restrict__ ids, int n, int M, int start,
                                        int* __restrict__ cnt, int* __restrict__ list,
                                        float* __restrict__ ss, int* __restrict__ done, int ndone,
                                        int* __restrict__ pos) {
  __shared__ int sc[32];
  griddep_launch();
  if (threadIdx.x < 32) sc[threadIdx.x] = 0;
  for (int i = threadIdx.x; i < ndone; i += blockDim.x) done[i] = 0;
  __syncthreads();
  for (int i = threadIdx.x; i < n; i += blockDim.x) {
    ss[i] = 0.f;
    const int l = ids[i] - start;
    if ((unsigned)l < 32u) {
      const int k = atomicAdd(&sc[l], 1);
      list[l * M + k] = i;
      pos[i] = k;
    }
  }
  __syncthreads();
  if (threadIdx.x < 32) cnt[threadIdx.x] = sc[threadIdx.x];
}

// ---------------------------------------------------------------- shared GEMM pieces
// Block scales of K group d (0..7) of the current supergroup for A-rows g (lo) and g+8 (hi), as
// BF16x2 {s, s} with the E4M3 exponent rebiased by +224 (value = scale * 2^104).
__device__ __forceinline__ void group_scales(const U4& sc, int d, u32& s_lo, u32& s_hi) {
  const u32 sw = (d < 2) ? sc.x : (d < 4) ? sc.y : (d < 6) ? sc.z : sc.w;
  s_lo = prmt0(sw, (d & 1) ? 0x4242u : 0x4040u) * 16u + 0x70007000u;
  s_hi = prmt0(sw, (d & 1) ? 0x4343u : 0x4141u) * 16u + 0x70007000u;
}

// One 64-wide K group of one 16-row tile: 4 k16 steps; dequantize and MMA against ntl n-tiles.
template <int NT>
__device__ __forceinline__ void group_mma(float (&acc)[NT][4], const U4& w, u32 s_lo, u32 s_hi,
                                          const U4 (&xc)[NT][2], int ntl) {
  const u32 wv[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const u32 q = wv[j];
    u32 a0 = q & 0x81C081C0u;
    u32 a1 = (q << 3) & 0x81C081C0u;
    u32 a2 = ((q << 6) & 0x01C001C0u) | ((q << 2) & 0x80008000u);
    u32 a3 = ((q >> 3) & 0x01C001C0u) | ((q << 1) & 0x80008000u);
    a0 = bmul(a0, s_lo);
    a2 = bmul(a2, s_lo);
    a1 = bmul(a1, s_hi);
    a3 = bmul(a3, s_hi);
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
      if (nt < ntl) {
        const U4& xv = xc[nt][j >> 1];
        const u32 b0 = (j & 1) ? xv.z : xv.x;
        const u32 b1 = (j & 1) ? xv.w : xv.y;
        mma16816(acc[nt], a0, a1, a2, a3, b0, b1);
      }
    }
  }
}

// MODE 1: SiLU(gate) * up -> bf16 intermediate. MODE 2: z = y * gs * (1 + w) -> fp32, sum of squares.
template <int MODE, int NT>
__device__ __forceinline__ void epilogue(const float (&acc)[NT][4], int ntl, int col0, int ce,
                                         const int* __restrict__ lst, int tile, float gs, int g, int t,
                                         u16* __restrict__ inter, float* __restrict__ yout,
                                         float* __restrict__ ss, const float* __restrict__ nw1) {
  if (MODE == 1) {
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
      if (nt < ntl) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int idx = col0 + nt * 8 + 2 * t + h;
          if (idx < ce) {
            const int p = lst[idx];
            const float gt = acc[nt][h] * gs;
            const float up = acc[nt][2 + h] * gs;
            const float hv = gt / (1.f + __expf(-gt)) * up;
            inter[(size_t)p * 4096 + tile * 8 + g] = f2bf(hv);
          }
        }
      }
    }
  } else {
    const float w0 = nw1[tile * 16 + g] * gs;
    const float w1 = nw1[tile * 16 + 8 + g] * gs;
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
      if (nt < ntl) {
        float sq[2];
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int idx = col0 + nt * 8 + 2 * t + h;
          const float z0 = acc[nt][h] * w0;
          const float z1 = acc[nt][2 + h] * w1;
          sq[h] = z0 * z0 + z1 * z1;
          if (idx < ce) {
            const int p = lst[idx];
            yout[(size_t)p * 4096 + tile * 16 + g] = z0;
            yout[(size_t)p * 4096 + tile * 16 + 8 + g] = z1;
          }
        }
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          float v = sq[h];
          v += __shfl_xor_sync(FULL, v, 4);
          v += __shfl_xor_sync(FULL, v, 8);
          v += __shfl_xor_sync(FULL, v, 16);
          sq[h] = v;
        }
        if (g == 0) {
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            const int idx = col0 + nt * 8 + 2 * t + h;
            if (idx < ce) red_add(ss + lst[idx], sq[h]);
          }
        }
      }
    }
  }
}

#define GEMM_PARAMS const U4* __restrict__ wq, const U4* __restrict__ wsf, const float* __restrict__ gsc, \
    const u16* __restrict__ src, const int* __restrict__ cnt, const int* __restrict__ list, int M, int ntiles, \
    u16* __restrict__ inter, float* __restrict__ yout, float* __restrict__ ss, const float* __restrict__ nw1
#define GEMM_PASS wq, wsf, gsc, src, cnt, list, M, ntiles, inter, yout, ss, nw1

// ---------------------------------------------------------------- family A: one item per warp
// Item = (expert, 16-row tile, chunk of 8*NT tokens), full K. XMODE 0: x fragments in registers one
// group ahead; XMODE 1: lane-private cp.async ring, 8 groups deep. ASSIGN 0: items round-robin over
// CTAs; ASSIGN 1: each CTA a contiguous equal range, its warps interleaved within it.
template <int MODE, int NT, int XMODE, int ASSIGN>
__device__ __forceinline__ void gemm_a(GEMM_PARAMS) {
  constexpr int TM = NT * 8;
  constexpr int XD = 8;
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int nwarps = blockDim.x >> 5;
  const int g = lane >> 2, t = lane & 3;

  if (MODE == 1) griddep_wait();
  griddep_launch();
  bool waited = (MODE == 1);
  const int c = ld_cg(cnt + lane);
  const int nch = (c + TM - 1) / TM;
  const int items = nch * ntiles;
  int pre = items;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const int v = __shfl_up_sync(FULL, pre, o);
    if (lane >= o) pre += v;
  }
  const int total = __shfl_sync(FULL, pre, 31);
  int it, iend, istep;
  if (ASSIGN == 0) {
    it = blockIdx.x + gridDim.x * warp; iend = total; istep = gridDim.x * nwarps;
  } else {
    it = (int)(((long long)blockIdx.x * total) / gridDim.x) + warp;
    iend = (int)(((long long)(blockIdx.x + 1) * total) / gridDim.x);
    istep = nwarps;
  }
  char* xs = (char*)dsmem + warp * (XD * NT * 1024);
  const u32 xsu = smem_u32(xs) + lane * 16;

  for (int item = it; item < iend; item += istep) {
    const int e = __popc(__ballot_sync(FULL, pre <= item));
    const int base = __shfl_sync(FULL, pre - items, e);
    const int ne = __shfl_sync(FULL, nch, e);
    const int ce = __shfl_sync(FULL, c, e);
    const int local = item - base;
    const int tile = local / ne;
    const int col0 = (local - tile * ne) * TM;
    const int ntl = min(NT, (ce - col0 + 7) >> 3);
    const int* lst = list + (size_t)e * M;
    const size_t tix = (size_t)e * ntiles + tile;
    const U4* wp = wq + tix * (64 * 32) + lane;
    const U4* sp = wsf + tix * (8 * 32) + lane;
    const char* wbase = (const char*)(wq + tix * (64 * 32));
    prefetch_l2((const char*)(wsf + tix * (8 * 32)) + lane * 128);
    prefetch_l2(wbase + 4096 + lane * 128);

    U4 wb[8];
#pragma unroll
    for (int d = 0; d < 8; ++d) wb[d] = ld_stream(wp + d * 32);
    U4 sc = ld_nc(sp);
    if (!waited) { griddep_wait(); waited = true; }

    const u16* xr[NT];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
      const int idx = min(col0 + nt * 8 + g, ce - 1);
      const int p = lst[idx];
      xr[nt] = src + (size_t)(MODE == 1 ? (p >> 3) : p) * 4096 + 16 * t;
    }
    float acc[NT][4];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) { acc[nt][0] = 0.f; acc[nt][1] = 0.f; acc[nt][2] = 0.f; acc[nt][3] = 0.f; }
    U4 xb[NT][2];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
      xb[nt][0] = U4{0u, 0u, 0u, 0u};
      xb[nt][1] = U4{0u, 0u, 0u, 0u};
    }
    if (XMODE == 0) {
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) {
        if (nt < ntl) { xb[nt][0] = ld_nc(xr[nt]); xb[nt][1] = ld_nc(xr[nt] + 8); }
      }
    } else {
#pragma unroll
      for (int d = 0; d < XD - 1; ++d) {
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
          if (nt < ntl) {
            const u32 so = xsu + (d * NT + nt) * 1024;
            cp_async16(so, xr[nt] + d * 64);
            cp_async16(so + 512, xr[nt] + d * 64 + 8);
          }
        }
        cp_commit();
      }
    }

#pragma unroll 1
    for (int sg = 0; sg < 8; ++sg) {
      if (sg + 2 < 8) prefetch_l2(wbase + (sg + 2) * 4096 + lane * 128);
      U4 scn = sc;
      if (sg + 1 < 8) scn = ld_nc(sp + (sg + 1) * 32);
#pragma unroll
      for (int d = 0; d < 8; ++d) {
        const int grp = sg * 8 + d;
        const U4 w = wb[d];
        if (sg < 7) wb[d] = ld_stream(wp + (grp + 8) * 32);
        U4 xc[NT][2];
        if (XMODE == 0) {
#pragma unroll
          for (int nt = 0; nt < NT; ++nt) { xc[nt][0] = xb[nt][0]; xc[nt][1] = xb[nt][1]; }
          if (grp + 1 < 64) {
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
              if (nt < ntl) {
                xb[nt][0] = ld_nc(xr[nt] + (grp + 1) * 64);
                xb[nt][1] = ld_nc(xr[nt] + (grp + 1) * 64 + 8);
              }
            }
          }
        } else {
          const int ng = grp + XD - 1;
          if (ng < 64) {
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
              if (nt < ntl) {
                const u32 so = xsu + (((d + XD - 1) % XD) * NT + nt) * 1024;
                cp_async16(so, xr[nt] + ng * 64);
                cp_async16(so + 512, xr[nt] + ng * 64 + 8);
              }
            }
          }
          cp_commit();
          cp_wait<XD - 1>();
#pragma unroll
          for (int nt = 0; nt < NT; ++nt) {
            xc[nt][0] = xb[nt][0];
            xc[nt][1] = xb[nt][1];
            if (nt < ntl) {
              const char* rp = xs + (d * NT + nt) * 1024 + lane * 16;
              xc[nt][0] = *(const U4*)rp;
              xc[nt][1] = *(const U4*)(rp + 512);
            }
          }
        }
        u32 s_lo, s_hi;
        group_scales(sc, d, s_lo, s_hi);
        group_mma<NT>(acc, w, s_lo, s_hi, xc, ntl);
      }
      sc = scn;
    }
    epilogue<MODE, NT>(acc, ntl, col0, ce, lst, tile, gsc[e], g, t, inter, yout, ss, nw1);
  }
  if (XMODE == 1) cp_wait<0>();
}

// ---------------------------------------------------------------- family B: one item per CTA
// Item = (expert, chunk of 8*NT tokens, 4*R consecutive tiles); warp w owns tiles [w*R, w*R+R).
// The chunk's x rows are staged per 512-wide supergroup in a 3-stage cp.async ring shared by the
// CTA's 4 warps (row stride 1040 B: conflict-free 16-byte fragment loads).
__device__ __forceinline__ int ld_acquire(const int* p) {
  int v;
  asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}

// One family-B item. If dep is set, wait (after starting the weight loads) until *dep >= need
// before touching src (the intermediate written by GEMM1 items of the merged kernel).
template <int MODE, int NT, int R>
__device__ __forceinline__ void b_item(const U4* __restrict__ wq, const U4* __restrict__ wsf, float gs,
                                       const u16* __restrict__ src, int ntiles, int e, int tgi, int col0, int ce,
                                       const int* __restrict__ lst, u16* __restrict__ inter,
                                       float* __restrict__ yout, float* __restrict__ ss,
                                       const float* __restrict__ nw1, const int* dep, int need, u64 pol = 0,
                                       int pfd = 2) {
  constexpr int TM = NT * 8;
  constexpr int TPC = 4 * R;
  constexpr int RS = 1040;
  constexpr int STAGE = TM * RS;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int g = lane >> 2, t = lane & 3;
  char* smem = (char*)dsmem;
  int* rowoff = (int*)(smem + 3 * STAGE);
  const u32 sb = smem_u32(smem);
  const int ntl = min(NT, (ce - col0 + 7) >> 3);

  const int tile0 = tgi * TPC + warp * R;
  const U4* wp[R];
  const U4* sp[R];
  const char* wbase[R];
#pragma unroll
  for (int r = 0; r < R; ++r) {
    const size_t tix = (size_t)e * ntiles + tile0 + r;
    wp[r] = wq + tix * (64 * 32) + lane;
    sp[r] = wsf + tix * (8 * 32) + lane;
    wbase[r] = (const char*)(wq + tix * (64 * 32));
    prefetch_l2((const char*)(wsf + tix * (8 * 32)) + lane * 128);
    for (int k = 1; k < pfd; ++k) prefetch_l2(wbase[r] + k * 4096 + lane * 128);
  }
  U4 wb[8][R];
#pragma unroll
  for (int d = 0; d < 8; ++d) {
#pragma unroll
    for (int r = 0; r < R; ++r) wb[d][r] = pol ? ld_stream_pol(wp[r] + d * 32, pol) : ld_stream(wp[r] + d * 32);
  }
  if (dep != nullptr) {
    if (tid == 0) {
      while (ld_acquire(dep) < need) asm volatile("nanosleep.u32 128;");
    }
  }
  if (tid < TM) {
    const int idx = min(col0 + tid, ce - 1);
    const int p = lst[idx];
    rowoff[tid] = (MODE == 1) ? (p >> 3) : p;
  }
  __syncthreads();
  // This thread copies 16-byte chunk (tid & 63) of rows (tid >> 6) + 2j, j < 4 * ntl, every stage.
  u32 goff[4 * NT];   // element offsets into src (< 2^31: at most 2056 rows of 4096)
#pragma unroll
  for (int j = 0; j < 4 * NT; ++j) {
    if (j < 4 * ntl) goff[j] = (u32)rowoff[(tid >> 6) + 2 * j] * 4096u + (tid & 63) * 8;
  }
  const u32 sdst = sb + (tid >> 6) * RS + (tid & 63) * 16;
#pragma unroll
  for (int j = 0; j < 4 * NT; ++j) {
    if (j < 4 * ntl) cp_async16(sdst + 2 * j * RS, src + goff[j]);
  }
  cp_commit();
#pragma unroll
  for (int j = 0; j < 4 * NT; ++j) {
    if (j < 4 * ntl) cp_async16(sdst + STAGE + 2 * j * RS, src + goff[j] + 512);
  }
  cp_commit();

  U4 sc[R];
#pragma unroll
  for (int r = 0; r < R; ++r) sc[r] = ld_nc(sp[r]);
  float acc[R][NT][4];
#pragma unroll
  for (int r = 0; r < R; ++r) {
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) { acc[r][nt][0] = 0.f; acc[r][nt][1] = 0.f; acc[r][nt][2] = 0.f; acc[r][nt][3] = 0.f; }
  }

#pragma unroll 1
  for (int sg = 0; sg < 8; ++sg) {
    cp_wait<1>();
    __syncthreads();
    if (sg + 2 < 8) {
      const u32 sd = sdst + ((sg + 2) % 3) * STAGE;
#pragma unroll
      for (int j = 0; j < 4 * NT; ++j) {
        if (j < 4 * ntl) cp_async16(sd + 2 * j * RS, src + goff[j] + (sg + 2) * 512);
      }
    }
    if (sg + pfd < 8) {
#pragma unroll
      for (int r = 0; r < R; ++r) prefetch_l2(wbase[r] + (sg + pfd) * 4096 + lane * 128);
    }
    cp_commit();
    U4 scn[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
      scn[r] = sc[r];
      if (sg + 1 < 8) scn[r] = ld_nc(sp[r] + (sg + 1) * 32);
    }
    const char* xst = smem + (sg % 3) * STAGE + g * RS + 32 * t;
#pragma unroll
    for (int d = 0; d < 8; ++d) {
      const int grp = sg * 8 + d;
      U4 xc[NT][2];
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) {
        if (nt < ntl) {
          const char* rp = xst + nt * 8 * RS + d * 128;
          xc[nt][0] = *(const U4*)rp;
          xc[nt][1] = *(const U4*)(rp + 16);
        }
      }
#pragma unroll
      for (int r = 0; r < R; ++r) {
        const U4 w = wb[d][r];
        if (sg < 7) wb[d][r] = pol ? ld_stream_pol(wp[r] + (grp + 8) * 32, pol) : ld_stream(wp[r] + (grp + 8) * 32);
        u32 s_lo, s_hi;
        group_scales(sc[r], d, s_lo, s_hi);
        group_mma<NT>(acc[r], w, s_lo, s_hi, xc, ntl);
      }
    }
#pragma unroll
    for (int r = 0; r < R; ++r) sc[r] = scn[r];
  }
  __syncthreads();
#pragma unroll
  for (int r = 0; r < R; ++r)
    epilogue<MODE, NT>(acc[r], ntl, col0, ce, lst, tile0 + r, gs, g, t, inter, yout, ss, nw1);
}

// Per-expert item prefix over the 32 local experts: lane e holds the inclusive prefix.
__device__ __forceinline__ void item_prefix(int c, int tm, int units, int lane, int& nch, int& items, int& pre,
                                            int& total) {
  nch = (c + tm - 1) / tm;
  items = nch * units;
  pre = items;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const int v = __shfl_up_sync(FULL, pre, o);
    if (lane >= o) pre += v;
  }
  total = __shfl_sync(FULL, pre, 31);
}

template <int MODE, int NT, int R>
__device__ __forceinline__ void gemm_b(GEMM_PARAMS) {
  constexpr int TM = NT * 8;
  constexpr int TPC = 4 * R;
  const int lane = threadIdx.x & 31;
  griddep_wait();
  griddep_launch();
  const int c = ld_cg(cnt + lane);
  int nch, items, pre, total;
  item_prefix(c, TM, ntiles / TPC, lane, nch, items, pre, total);
  for (int item = blockIdx.x; item < total; item += gridDim.x) {
    const int e = __popc(__ballot_sync(FULL, pre <= item));
    const int local = item - __shfl_sync(FULL, pre - items, e);
    const int ne = __shfl_sync(FULL, nch, e);
    const int ce = __shfl_sync(FULL, c, e);
    const int tgi = local / ne;
    const int col0 = (local - tgi * ne) * TM;
    b_item<MODE, NT, R>(wq, wsf, gsc[e], src, ntiles, e, tgi, col0, ce, list + (size_t)e * M, inter, yout, ss, nw1,
                        nullptr, 0);
  }
  cp_wait<0>();
}

// ---------------------------------------------------------------- family M: GEMM1 + GEMM2 in one kernel
// A persistent grid (all CTAs co-resident: the host caps the grid by occupancy) runs every GEMM1 item
// and then every GEMM2 item. A GEMM2 item (expert e, token chunk k) starts streaming its weights and
// then waits until all GEMM1 items of (e, k) have published their intermediate (done[e*maxch+k]).
__device__ __forceinline__ float ld_cg_f(const float* p) {
  float v;
  asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(v) : "l"(p));
  return v;
}
__device__ __forceinline__ F4 ld_cg_f4(const float* p) {
  F4 v;
  asm volatile("ld.global.cg.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p));
  return v;
}

template <int NT, int R, int FIN>
__device__ __forceinline__ void gemm_m(const U4* __restrict__ w1q, const U4* __restrict__ w1s, const float* __restrict__ g1s,
                                       const U4* __restrict__ w2q, const U4* __restrict__ w2s, const float* __restrict__ g2s,
                                       const u16* __restrict__ x, const int* __restrict__ cnt, const int* __restrict__ list,
                                       int M, u16* __restrict__ inter, float* __restrict__ yout, float* __restrict__ ss,
                                       const float* __restrict__ nw1, int* __restrict__ done, int maxch,
                                       const int* __restrict__ ids, const float* __restrict__ tw, int start,
                                       const int* __restrict__ pos, u16* __restrict__ out, int pf_max) {
  constexpr int TM = NT * 8;
  constexpr int TPC = 4 * R;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  griddep_wait();
  griddep_launch();
  const int c = ld_cg(cnt + lane);
  int nch, items1, pre1, total1, items2, pre2, total2;
  item_prefix(c, TM, 512 / TPC, lane, nch, items1, pre1, total1);
  item_prefix(c, TM, 256 / TPC, lane, nch, items2, pre2, total2);
  const bool interleave = FIN && NT == 1 && M == 1 &&
      __popc(__ballot_sync(FULL, c > 0)) == 2;
  int* done2 = done + 32 * maxch;
  const int pfd = max(2, min(pf_max, 7));   // L2 prefetch lookahead in supergroups
  const int total12 = total1 + total2;
  const int total = total12 + (FIN ? M * 4 : 0);
  for (int item = blockIdx.x; item < total; item += gridDim.x) {
    if (FIN && item >= total12) {
      // phase 3: token t, columns [q*1024, q*1024+1024); 8 per thread
      const int j = item - total12;
      const int tok = j >> 2, q = j & 3;
      if (tid < 8) {
        const int p = tok * 8 + tid;
        const int l = ids[p] - start;
        if ((unsigned)l < 32u) {
          const int* dp2 = done2 + l * maxch + pos[p] / TM;
          while (ld_acquire(dp2) < 256 / TPC) asm volatile("nanosleep.u32 64;");
        }
      }
      __syncthreads();
      const int c0 = q * 1024 + tid * 8;
      float a[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) a[i] = 0.f;
#pragma unroll
      for (int sl = 0; sl < 8; ++sl) {
        const int p = tok * 8 + sl;
        const int l = ids[p] - start;
        if ((unsigned)l < 32u) {
          const float coef = tw[p] * rsqrtf(ld_cg_f(ss + p) * (1.f / 4096.f) + 1e-8f);
          const F4 v0 = ld_cg_f4(yout + (size_t)p * 4096 + c0);
          const F4 v1 = ld_cg_f4(yout + (size_t)p * 4096 + c0 + 4);
          a[0] += coef * v0.x; a[1] += coef * v0.y; a[2] += coef * v0.z; a[3] += coef * v0.w;
          a[4] += coef * v1.x; a[5] += coef * v1.y; a[6] += coef * v1.z; a[7] += coef * v1.w;
        }
      }
      U4 o;
      o.x = f2bf2(a[0], a[1]); o.y = f2bf2(a[2], a[3]); o.z = f2bf2(a[4], a[5]); o.w = f2bf2(a[6], a[7]);
      *(U4*)(out + (size_t)tok * 4096 + c0) = o;
      __syncthreads();
      continue;
    }
    bool first;
    int e, local;
    if (interleave) {
      const int pre = pre1 + pre2;
      const int items = items1 + items2;
      e = __popc(__ballot_sync(FULL, pre <= item));
      const int expert_item = item - __shfl_sync(FULL, pre - items, e);
      const int count1 = __shfl_sync(FULL, items1, e);
      first = expert_item < count1;
      local = first ? expert_item : expert_item - count1;
    } else {
      first = item < total1;
      const int it = first ? item : item - total1;
      const int pre = first ? pre1 : pre2;
      const int items = first ? items1 : items2;
      e = __popc(__ballot_sync(FULL, pre <= it));
      local = it - __shfl_sync(FULL, pre - items, e);
    }
    const int ne = __shfl_sync(FULL, nch, e);
    const int ce = __shfl_sync(FULL, c, e);
    const int tgi = local / ne;
    const int chunk = local - tgi * ne;
    const int col0 = chunk * TM;
    const int* lst = list + (size_t)e * M;
    int* dp = done + e * maxch + chunk;
    if (first) {
      b_item<1, NT, R>(w1q, w1s, g1s[e], x, 512, e, tgi, col0, ce, lst, inter, yout, ss, nw1, nullptr, 0, 0, pfd);
      __threadfence();
      __syncthreads();
      if (tid == 0) atomicAdd(dp, 1);
    } else {
      b_item<2, NT, R>(w2q, w2s, g2s[e], inter, 256, e, tgi, col0, ce, lst, inter, yout, ss, nw1, dp, 512 / TPC, 0, pfd);
      if (FIN) {
        __threadfence();
        __syncthreads();
        if (tid == 0) atomicAdd(done2 + e * maxch + chunk, 1);
      }
    }
  }
  cp_wait<0>();
}

// ---------------------------------------------------------------- family C: split-K CTA, continuous stream
// CTA item = (expert, chunk of 8*NT tokens, 4/KS consecutive tiles). Warp w works on tile w/KS and K
// slice w%KS (64/KS groups). Each warp streams its units back to back: during the last supergroup of
// a unit its weight ring (8 groups in registers), scale prefetch and lane-private x ring (cp.async, 8
// deep) already load the next unit, so the reduction/epilogue overlaps the next unit's loads.
template <int NT>
struct UnitC {
  int e, tile, col0, ce, ntl;
  const U4* wp;
  const U4* sp;
  const int* lst;
  const u16* xr[NT];
};

template <int MODE, int NT, int KS>
__device__ __forceinline__ void gemm_c(GEMM_PARAMS) {
  constexpr int TM = NT * 8;
  constexpr int TPC = 4 / KS;
  constexpr int NSG = 8 / KS;
  constexpr int GPU_ = 64 / KS;   // groups per unit
  constexpr int XD = 8;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int g = lane >> 2, t = lane & 3;
  const int wt = warp / KS;
  const int ks = warp % KS;
  char* xs = (char*)dsmem + warp * (XD * NT * 1024);
  float* red = (float*)((char*)dsmem + 4 * XD * NT * 1024);
  const u32 xsu = smem_u32(xs) + lane * 16;

  griddep_wait();
  griddep_launch();
  const int c = ld_cg(cnt + lane);
  const int nch = (c + TM - 1) / TM;
  const int items = nch * (ntiles / TPC);
  int pre = items;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const int v = __shfl_up_sync(FULL, pre, o);
    if (lane >= o) pre += v;
  }
  const int total = __shfl_sync(FULL, pre, 31);

  auto decode = [&](int item, UnitC<NT>& u) {
    const int e = __popc(__ballot_sync(FULL, pre <= item));
    const int base = __shfl_sync(FULL, pre - items, e);
    const int ne = __shfl_sync(FULL, nch, e);
    const int ce = __shfl_sync(FULL, c, e);
    const int local = item - base;
    const int tg = local / ne;
    u.e = e;
    u.ce = ce;
    u.col0 = (local - tg * ne) * TM;
    u.tile = tg * TPC + wt;
    u.ntl = min(NT, (ce - u.col0 + 7) >> 3);
    u.lst = list + (size_t)e * M;
    const size_t tix = (size_t)e * ntiles + u.tile;
    u.wp = wq + (tix * 64 + ks * GPU_) * 32 + lane;
    u.sp = wsf + (tix * 8 + ks * NSG) * 32 + lane;
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
      const int idx = min(u.col0 + nt * 8 + g, ce - 1);
      const int p = u.lst[idx];
      u.xr[nt] = src + (size_t)(MODE == 1 ? (p >> 3) : p) * 4096 + 16 * t + ks * GPU_ * 64;
    }
  };
  auto issue_x = [&](const UnitC<NT>& u, int grp, int slot) {
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
      if (nt < u.ntl) {
        const u32 so = xsu + (slot * NT + nt) * 1024;
        cp_async16(so, u.xr[nt] + grp * 64);
        cp_async16(so + 512, u.xr[nt] + grp * 64 + 8);
      }
    }
  };

  int item = blockIdx.x;
  if (item >= total) return;
  UnitC<NT> cur, nxt;
  decode(item, cur);
  bool nv = item + (int)gridDim.x < total;
  if (nv) decode(item + gridDim.x, nxt);

  float acc[NT][4];
#pragma unroll
  for (int nt = 0; nt < NT; ++nt) { acc[nt][0] = 0.f; acc[nt][1] = 0.f; acc[nt][2] = 0.f; acc[nt][3] = 0.f; }
  U4 wb[8];
#pragma unroll
  for (int d = 0; d < 8; ++d) wb[d] = ld_stream(cur.wp + d * 32);
  U4 sc = ld_nc(cur.sp);
#pragma unroll
  for (int d = 0; d < XD - 1; ++d) { issue_x(cur, d, d); cp_commit(); }
  int parity = 0;

  while (true) {
    if (nv) {
      prefetch_l2((const char*)(nxt.wp - lane) + lane * 128);
      if (lane < NSG * 4) prefetch_l2((const char*)(nxt.sp - lane) + lane * 128);
    }
#pragma unroll 1
    for (int sgl = 0; sgl < NSG; ++sgl) {
      const bool last = (sgl == NSG - 1);
      const bool nvalid = last ? nv : true;
      const U4* nwp = last ? nxt.wp : cur.wp + (sgl + 1) * 8 * 32;
      const U4* nsp = last ? nxt.sp : cur.sp + (sgl + 1) * 32;
      const int ngrp0 = last ? 0 : (sgl + 1) * 8;
      if (sgl + 2 < NSG) prefetch_l2((const char*)(cur.wp - lane) + (sgl + 2) * 4096 + lane * 128);
      U4 scn = sc;
      if (nvalid) scn = ld_nc(nsp);
#pragma unroll
      for (int d = 0; d < 8; ++d) {
        const U4 w = wb[d];
        if (nvalid) wb[d] = ld_stream(nwp + d * 32);
        if (d == 0) {
          issue_x(cur, sgl * 8 + 7, 7);
        } else if (nvalid) {
          if (last) issue_x(nxt, ngrp0 + d - 1, d - 1);
          else issue_x(cur, ngrp0 + d - 1, d - 1);
        }
        cp_commit();
        cp_wait<XD - 1>();
        U4 xc[NT][2];
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
          if (nt < cur.ntl) {
            const char* rp = xs + (d * NT + nt) * 1024 + lane * 16;
            xc[nt][0] = *(const U4*)rp;
            xc[nt][1] = *(const U4*)(rp + 512);
          }
        }
        u32 s_lo, s_hi;
        group_scales(sc, d, s_lo, s_hi);
        group_mma<NT>(acc, w, s_lo, s_hi, xc, cur.ntl);
      }
      sc = scn;
    }
    // unit done: reduce the K slices of each tile and run the epilogue
    if (KS > 1) {
      float* rb = red + (parity * 4 + warp) * (NT * 4 * 32);
      if (ks != 0) {
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
#pragma unroll
          for (int i = 0; i < 4; ++i) rb[(nt * 4 + i) * 32 + lane] = acc[nt][i];
        }
      }
      __syncthreads();
      if (ks == 0) {
#pragma unroll
        for (int j = 1; j < KS; ++j) {
          const float* ob = rb + j * (NT * 4 * 32);
#pragma unroll
          for (int nt = 0; nt < NT; ++nt) {
#pragma unroll
            for (int i = 0; i < 4; ++i) acc[nt][i] += ob[(nt * 4 + i) * 32 + lane];
          }
        }
      }
      parity ^= 1;
    }
    if (ks == 0)
      epilogue<MODE, NT>(acc, cur.ntl, cur.col0, cur.ce, cur.lst, cur.tile, gsc[cur.e], g, t, inter, yout, ss, nw1);
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) { acc[nt][0] = 0.f; acc[nt][1] = 0.f; acc[nt][2] = 0.f; acc[nt][3] = 0.f; }
    if (!nv) break;
    cur = nxt;
    item += gridDim.x;
    nv = item + (int)gridDim.x < total;
    if (nv) decode(item + gridDim.x, nxt);
  }
  cp_wait<0>();
}

// ---------------------------------------------------------------- family MC: merged, split-K items
// Item = (expert, chunk, 4/KS tiles); warp w works on tile w/KS, K slice w%KS (64/KS groups), with its
// own weight ring and a lane-private 8-deep cp.async x ring; slices are reduced in shared memory.
template <int MODE, int NT, int KS>
__device__ __forceinline__ void c_item(const U4* __restrict__ wq, const U4* __restrict__ wsf, float gs,
                                       const u16* __restrict__ src, int ntiles, int e, int tg, int col0, int ce,
                                       const int* __restrict__ lst, u16* __restrict__ inter,
                                       float* __restrict__ yout, float* __restrict__ ss,
                                       const float* __restrict__ nw1, const int* dep, int need) {
  constexpr int TPC = 4 / KS;
  constexpr int GPW = 64 / KS;
  constexpr int NSG = 8 / KS;
  constexpr int XD = 8;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int g = lane >> 2, t = lane & 3;
  const int ks = warp % KS;
  const int tile = tg * TPC + warp / KS;
  char* xs = (char*)dsmem + warp * (XD * NT * 1024);
  float* red = (float*)((char*)dsmem + 4 * XD * NT * 1024);
  const u32 xsu = smem_u32(xs) + lane * 16;
  const int ntl = min(NT, (ce - col0 + 7) >> 3);

  const size_t tix = (size_t)e * ntiles + tile;
  const U4* wp = wq + (tix * 64 + ks * GPW) * 32 + lane;
  const U4* sp = wsf + (tix * 8 + ks * NSG) * 32 + lane;
  const char* wbase = (const char*)(wp - lane);
  if (lane < NSG * 4) prefetch_l2((const char*)(sp - lane) + lane * 128);
  if (NSG > 1) prefetch_l2(wbase + 4096 + lane * 128);
  U4 wb[8];
#pragma unroll
  for (int d = 0; d < 8; ++d) wb[d] = ld_stream(wp + d * 32);
  U4 sc = ld_nc(sp);
  if (dep != nullptr && tid == 0) {
    while (ld_acquire(dep) < need) asm volatile("nanosleep.u32 128;");
  }
  __syncthreads();

  const u16* xr[NT];
#pragma unroll
  for (int nt = 0; nt < NT; ++nt) {
    const int idx = min(col0 + nt * 8 + g, ce - 1);
    const int p = lst[idx];
    xr[nt] = src + (size_t)(MODE == 1 ? (p >> 3) : p) * 4096 + 16 * t + ks * GPW * 64;
  }
#pragma unroll
  for (int d = 0; d < XD - 1; ++d) {
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
      if (nt < ntl) {
        const u32 so = xsu + (d * NT + nt) * 1024;
        cp_async16(so, xr[nt] + d * 64);
        cp_async16(so + 512, xr[nt] + d * 64 + 8);
      }
    }
    cp_commit();
  }
  float acc[NT][4];
#pragma unroll
  for (int nt = 0; nt < NT; ++nt) { acc[nt][0] = 0.f; acc[nt][1] = 0.f; acc[nt][2] = 0.f; acc[nt][3] = 0.f; }

#pragma unroll 1
  for (int sgl = 0; sgl < NSG; ++sgl) {
    U4 scn = sc;
    if (sgl + 1 < NSG) scn = ld_nc(sp + (sgl + 1) * 32);
    if (sgl + 2 < NSG) prefetch_l2(wbase + (sgl + 2) * 4096 + lane * 128);
#pragma unroll
    for (int d = 0; d < 8; ++d) {
      const int grp = sgl * 8 + d;
      const U4 w = wb[d];
      if (sgl + 1 < NSG) wb[d] = ld_stream(wp + (grp + 8) * 32);
      const int ng = grp + XD - 1;
      if (ng < GPW) {
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
          if (nt < ntl) {
            const u32 so = xsu + (((d + XD - 1) % XD) * NT + nt) * 1024;
            cp_async16(so, xr[nt] + ng * 64);
            cp_async16(so + 512, xr[nt] + ng * 64 + 8);
          }
        }
      }
      cp_commit();
      cp_wait<XD - 1>();
      U4 xc[NT][2];
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) {
        if (nt < ntl) {
          const char* rp = xs + (d * NT + nt) * 1024 + lane * 16;
          xc[nt][0] = *(const U4*)rp;
          xc[nt][1] = *(const U4*)(rp + 512);
        }
      }
      u32 s_lo, s_hi;
      group_scales(sc, d, s_lo, s_hi);
      group_mma<NT>(acc, w, s_lo, s_hi, xc, ntl);
    }
    sc = scn;
  }
  if (KS > 1) {
    float* rb = red + warp * (NT * 4 * 32);
    if (ks != 0) {
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) {
#pragma unroll
        for (int i = 0; i < 4; ++i) rb[(nt * 4 + i) * 32 + lane] = acc[nt][i];
      }
    }
    __syncthreads();
    if (ks == 0) {
#pragma unroll
      for (int j = 1; j < KS; ++j) {
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
#pragma unroll
          for (int i = 0; i < 4; ++i) acc[nt][i] += rb[j * (NT * 4 * 32) + (nt * 4 + i) * 32 + lane];
        }
      }
    }
  }
  if (ks == 0) epilogue<MODE, NT>(acc, ntl, col0, ce, lst, tile, gs, g, t, inter, yout, ss, nw1);
}

template <int NT, int KS, int FIN>
__device__ __forceinline__ void gemm_mc(const U4* __restrict__ w1q, const U4* __restrict__ w1s, const float* __restrict__ g1s,
                                        const U4* __restrict__ w2q, const U4* __restrict__ w2s, const float* __restrict__ g2s,
                                        const u16* __restrict__ x, const int* __restrict__ cnt, const int* __restrict__ list,
                                        int M, u16* __restrict__ inter, float* __restrict__ yout, float* __restrict__ ss,
                                        const float* __restrict__ nw1, int* __restrict__ done, int maxch,
                                        const int* __restrict__ ids, const float* __restrict__ tw, int start,
                                        const int* __restrict__ pos, u16* __restrict__ out) {
  constexpr int TM = NT * 8;
  constexpr int TPC = 4 / KS;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  griddep_wait();
  griddep_launch();
  const int c = ld_cg(cnt + lane);
  int nch, items1, pre1, total1, items2, pre2, total2;
  item_prefix(c, TM, 512 / TPC, lane, nch, items1, pre1, total1);
  item_prefix(c, TM, 256 / TPC, lane, nch, items2, pre2, total2);
  int* done2 = done + 32 * maxch;
  const int total12 = total1 + total2;
  const int total = total12 + (FIN ? M * 4 : 0);
  for (int item = blockIdx.x; item < total; item += gridDim.x) {
    if (FIN && item >= total12) {
      const int j = item - total12;
      const int tok = j >> 2, q = j & 3;
      if (tid < 8) {
        const int p = tok * 8 + tid;
        const int l = ids[p] - start;
        if ((unsigned)l < 32u) {
          const int* dp2 = done2 + l * maxch + pos[p] / TM;
          while (ld_acquire(dp2) < 256 / TPC) asm volatile("nanosleep.u32 64;");
        }
      }
      __syncthreads();
      const int c0 = q * 1024 + tid * 8;
      float a[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) a[i] = 0.f;
#pragma unroll
      for (int sl = 0; sl < 8; ++sl) {
        const int p = tok * 8 + sl;
        const int l = ids[p] - start;
        if ((unsigned)l < 32u) {
          const float coef = tw[p] * rsqrtf(ld_cg_f(ss + p) * (1.f / 4096.f) + 1e-8f);
          const F4 v0 = ld_cg_f4(yout + (size_t)p * 4096 + c0);
          const F4 v1 = ld_cg_f4(yout + (size_t)p * 4096 + c0 + 4);
          a[0] += coef * v0.x; a[1] += coef * v0.y; a[2] += coef * v0.z; a[3] += coef * v0.w;
          a[4] += coef * v1.x; a[5] += coef * v1.y; a[6] += coef * v1.z; a[7] += coef * v1.w;
        }
      }
      U4 o;
      o.x = f2bf2(a[0], a[1]); o.y = f2bf2(a[2], a[3]); o.z = f2bf2(a[4], a[5]); o.w = f2bf2(a[6], a[7]);
      *(U4*)(out + (size_t)tok * 4096 + c0) = o;
      __syncthreads();
      continue;
    }
    const bool first = item < total1;
    const int it = first ? item : item - total1;
    const int pre = first ? pre1 : pre2;
    const int items = first ? items1 : items2;
    const int e = __popc(__ballot_sync(FULL, pre <= it));
    const int local = it - __shfl_sync(FULL, pre - items, e);
    const int ne = __shfl_sync(FULL, nch, e);
    const int ce = __shfl_sync(FULL, c, e);
    const int tg = local / ne;
    const int chunk = local - tg * ne;
    const int col0 = chunk * TM;
    const int* lst = list + (size_t)e * M;
    if (first) {
      c_item<1, NT, KS>(w1q, w1s, g1s[e], x, 512, e, tg, col0, ce, lst, inter, yout, ss, nw1, nullptr, 0);
      __threadfence();
      __syncthreads();
      if (tid == 0) atomicAdd(done + e * maxch + chunk, 1);
    } else {
      c_item<2, NT, KS>(w2q, w2s, g2s[e], inter, 256, e, tg, col0, ce, lst, inter, yout, ss, nw1,
                        done + e * maxch + chunk, 512 / TPC);
      if (FIN) {
        __threadfence();
        __syncthreads();
        if (tid == 0) atomicAdd(done2 + e * maxch + chunk, 1);
      }
    }
  }
  cp_wait<0>();
}

#define DEF_A(MODE, NT, XM, AS) \
  extern "C" __global__ void __launch_bounds__(128) ga##MODE##_n##NT##_x##XM##_a##AS(GEMM_PARAMS) { \
    gemm_a<MODE, NT, XM, AS>(GEMM_PASS); }
#define DEF_B(MODE, NT, R) \
  extern "C" __global__ void __launch_bounds__(128) gb##MODE##_n##NT##_r##R(GEMM_PARAMS) { \
    gemm_b<MODE, NT, R>(GEMM_PASS); }
#define DEF_A_ALL(MODE) \
  DEF_A(MODE, 1, 0, 0) DEF_A(MODE, 1, 0, 1) DEF_A(MODE, 1, 1, 0) DEF_A(MODE, 1, 1, 1) \
  DEF_A(MODE, 2, 0, 0) DEF_A(MODE, 2, 0, 1) DEF_A(MODE, 2, 1, 0) DEF_A(MODE, 2, 1, 1)
#define DEF_B_ALL(MODE) \
  DEF_B(MODE, 1, 1) DEF_B(MODE, 2, 1) DEF_B(MODE, 2, 2) DEF_B(MODE, 4, 1) DEF_B(MODE, 4, 2)
DEF_A_ALL(1)
DEF_A_ALL(2)
DEF_B_ALL(1)
DEF_B_ALL(2)
#define DEF_C(MODE, NT, KS) \
  extern "C" __global__ void __launch_bounds__(128) gc##MODE##_n##NT##_k##KS(GEMM_PARAMS) { \
    gemm_c<MODE, NT, KS>(GEMM_PASS); }
#define DEF_C_ALL(MODE) \
  DEF_C(MODE, 1, 1) DEF_C(MODE, 1, 2) DEF_C(MODE, 1, 4) DEF_C(MODE, 2, 1) DEF_C(MODE, 2, 2) DEF_C(MODE, 2, 4)
DEF_C_ALL(1)
DEF_C_ALL(2)
#define DEF_M(NAME, NT, R, FIN) \
  extern "C" __global__ void __launch_bounds__(128) NAME##_n##NT##_r##R( \
      const U4* __restrict__ w1q, const U4* __restrict__ w1s, const float* __restrict__ g1s, \
      const U4* __restrict__ w2q, const U4* __restrict__ w2s, const float* __restrict__ g2s, \
      const u16* __restrict__ x, const int* __restrict__ cnt, const int* __restrict__ list, int M, \
      u16* __restrict__ inter, float* __restrict__ yout, float* __restrict__ ss, const float* __restrict__ nw1, \
      int* __restrict__ done, int maxch, const int* __restrict__ ids, const float* __restrict__ tw, int start, \
      const int* __restrict__ pos, u16* __restrict__ out, int pf_max) { \
    gemm_m<NT, R, FIN>(w1q, w1s, g1s, w2q, w2s, g2s, x, cnt, list, M, inter, yout, ss, nw1, done, maxch, ids, tw, \
                       start, pos, out, pf_max); }
DEF_M(gm, 1, 1, 0) DEF_M(gm, 2, 1, 0) DEF_M(gm, 2, 2, 0) DEF_M(gm, 4, 1, 0) DEF_M(gm, 4, 2, 0)
DEF_M(gmf, 1, 1, 1) DEF_M(gmf, 2, 1, 1) DEF_M(gmf, 2, 2, 1) DEF_M(gmf, 4, 1, 1) DEF_M(gmf, 4, 2, 1)
#define DEF_MC(NT, KS) \
  extern "C" __global__ void __launch_bounds__(128) gmcf_n##NT##_k##KS( \
      const U4* __restrict__ w1q, const U4* __restrict__ w1s, const float* __restrict__ g1s, \
      const U4* __restrict__ w2q, const U4* __restrict__ w2s, const float* __restrict__ g2s, \
      const u16* __restrict__ x, const int* __restrict__ cnt, const int* __restrict__ list, int M, \
      u16* __restrict__ inter, float* __restrict__ yout, float* __restrict__ ss, const float* __restrict__ nw1, \
      int* __restrict__ done, int maxch, const int* __restrict__ ids, const float* __restrict__ tw, int start, \
      const int* __restrict__ pos, u16* __restrict__ out) { \
    gemm_mc<NT, KS, 1>(w1q, w1s, g1s, w2q, w2s, g2s, x, cnt, list, M, inter, yout, ss, nw1, done, maxch, ids, tw, \
                       start, pos, out); }
DEF_MC(1, 1) DEF_MC(1, 2) DEF_MC(1, 4) DEF_MC(2, 1) DEF_MC(2, 2) DEF_MC(2, 4)

// ---------------------------------------------------------------- normalise + weighted sum
extern "C" __global__ void __launch_bounds__(256) finalize_kernel(
    const int* __restrict__ ids, const float* __restrict__ tw, int start, const float* __restrict__ y,
    const float* __restrict__ ss, u16* __restrict__ out) {
  griddep_wait();
  const int tok = blockIdx.x;
  const int c0 = threadIdx.x * 16;
  float acc[16];
#pragma unroll
  for (int i = 0; i < 16; ++i) acc[i] = 0.f;
  for (int s = 0; s < 8; ++s) {
    const int p = tok * 8 + s;
    const int l = ids[p] - start;
    if ((unsigned)l < 32u) {
      const float coef = tw[p] * rsqrtf(ss[p] * (1.f / 4096.f) + 1e-8f);
      const F4* yr = (const F4*)(y + (size_t)p * 4096 + c0);
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const F4 v = yr[q];
        acc[4 * q + 0] += coef * v.x;
        acc[4 * q + 1] += coef * v.y;
        acc[4 * q + 2] += coef * v.z;
        acc[4 * q + 3] += coef * v.w;
      }
    }
  }
  U4 o0, o1;
  o0.x = f2bf2(acc[0], acc[1]);   o0.y = f2bf2(acc[2], acc[3]);
  o0.z = f2bf2(acc[4], acc[5]);   o0.w = f2bf2(acc[6], acc[7]);
  o1.x = f2bf2(acc[8], acc[9]);   o1.y = f2bf2(acc[10], acc[11]);
  o1.z = f2bf2(acc[12], acc[13]); o1.w = f2bf2(acc[14], acc[15]);
  U4* op = (U4*)(out + (size_t)tok * 4096 + c0);
  op[0] = o0;
  op[1] = o1;
}
"""

A_SPECS = [(nt, xm, asg) for nt in (1, 2) for xm in (0, 1) for asg in (0, 1)]
B_SPECS = [(1, 1), (2, 1), (2, 2), (4, 1), (4, 2)]
C_SPECS = [(nt, ks) for nt in (1, 2) for ks in (1, 2, 4)]
KERNEL_NAMES = (["route_kernel", "finalize_kernel"]
                + [f"ga{m}_n{nt}_x{xm}_a{asg}" for m in (1, 2) for nt, xm, asg in A_SPECS]
                + [f"gb{m}_n{nt}_r{r}" for m in (1, 2) for nt, r in B_SPECS]
                + [f"gc{m}_n{nt}_k{ks}" for m in (1, 2) for nt, ks in C_SPECS]
                + [f"gm_n{nt}_r{r}" for nt, r in B_SPECS] + [f"gmf_n{nt}_r{r}" for nt, r in B_SPECS]
                + [f"gmcf_n{nt}_k{ks}" for nt, ks in C_SPECS])

# --------------------------------------------------------------------------- weight packing
# --- pack begin
# Per (tile of 16 A-rows, 64-wide K group, lane): one uint4 = 4 words, word j = MMA k-step j.
# Lane (g, t) owns A-rows g and g+8 and the 16-element NVFP4 block t of the group, so a K step j
# covers physical k = 64*grp + 16*t + 4*j + {0,1,2,3} (the same permutation is applied to x).
# Each word holds 8 E2M1 codes placed so a shift + mask yields BF16x2 bit patterns
# (sign at 15/31, 3 magnitude bits at 6..8 / 22..24): value = e2m1 * 2^-126.
# slot = (A-row +8?, k offset, half, magnitude bit, sign bit)
SLOTS = (
    (0, 0, 0, 6, 15), (0, 0, 1, 22, 31),   # a0: row g,   k+0 / k+1   -> q & mask
    (1, 0, 0, 3, 12), (1, 0, 1, 19, 28),   # a1: row g+8, k+0 / k+1   -> (q << 3) & mask
    (0, 2, 0, 0, 13), (0, 2, 1, 16, 29),   # a2: row g,   k+2 / k+3   -> mag q << 6, sign q << 2
    (1, 2, 0, 9, 14), (1, 2, 1, 25, 30),   # a3: row g+8, k+2 / k+3   -> mag q >> 3, sign q << 1
)


def rowmap13(tau, r):
    """A-row r of GEMM1 tile tau -> w13 row: rows 0-7 gate 8*tau+r, rows 8-15 up 4096+8*tau+r-8."""
    return (r >> 3) * 4096 + 8 * tau + (r & 7)


def rowmap2(tau, r):
    return 16 * tau + r


def pack_codes(xp, codes, rowmap, ntiles, tile0=0):
    """codes: int64 [rows, 4096] E2M1 codes -> int64 words [ntiles, 64, 32, 4]."""
    tau = xp.arange(ntiles).reshape(-1, 1, 1, 1) + tile0
    grp = xp.arange(64).reshape(1, -1, 1, 1)
    lane = xp.arange(32).reshape(1, 1, -1, 1)
    j = xp.arange(4).reshape(1, 1, 1, -1)
    g, t = lane >> 2, lane & 3
    word = None
    for hi8, koff, h, vb, sb in SLOTS:
        rows = rowmap(tau, g + 8 * hi8)
        k = 64 * grp + 16 * t + 4 * j + koff + h
        c = codes[rows, k]
        v = ((c & 7) << vb) | ((c >> 3) << sb)
        word = v if word is None else (word | v)
    return word


def pack_scales(xp, sf, rowmap, ntiles, tile0=0):
    """sf: int64 [rows, 256] E4M3 bytes -> int64 bytes [ntiles, 8, 32, 16]; byte 2i+h of a lane's
    16 = scale of A-row g+8h, block 4*(8*sg+i)+t (group i of supergroup sg)."""
    tau = xp.arange(ntiles).reshape(-1, 1, 1, 1) + tile0
    sg = xp.arange(8).reshape(1, -1, 1, 1)
    lane = xp.arange(32).reshape(1, 1, -1, 1)
    bi = xp.arange(16).reshape(1, 1, 1, -1)
    g, t = lane >> 2, lane & 3
    rows = rowmap(tau, g + 8 * (bi & 1))
    blk = 4 * (8 * sg + (bi >> 1)) + t
    return sf[rows, blk]
# --- pack end


def _codes(packed):
    """uint8 [rows, K/2] -> int64 [rows, K] E2M1 codes, element 2i in the low nibble."""
    p = packed.to(torch.int64)
    return torch.stack((p & 15, p >> 4), dim=-1).reshape(p.shape[0], -1)


def _scales_ok(sf_u8, codes):
    """Fast path needs every block scale to be a positive normal E4M3 (or 0 over an all-zero block)."""
    b = sf_u8.to(torch.int32)
    normal = ((b & 0x80) == 0) & ((b >> 3) >= 1) & (b != 0x7F)
    if bool(normal.all()):
        return True
    zero = b == 0
    if bool((~normal & ~zero).any()):
        return False
    mag = (codes & 7).reshape(codes.shape[0], -1, 16).amax(-1)
    return not bool((zero & (mag != 0)).any())


def _to_i32(word):
    return (word - ((word >> 31) & 1) * (1 << 32)).to(torch.int32)


def _pack_bank(w, sf, gs, rowmap, ntiles, start):
    """Pack experts [start, start+32) of one weight: words int32 [32, ntiles, 64, 32, 4],
    scales uint8 [32, ntiles, 8, 32, 16]; returns None if a scale is outside the fast path."""
    dev = w.device
    words = torch.empty((N_LOCAL, ntiles, 64, 32, 4), dtype=torch.int32, device=dev)
    scales = torch.empty((N_LOCAL, ntiles, 8, 32, 16), dtype=torch.uint8, device=dev)
    for e in range(N_LOCAL):
        codes = _codes(w[start + e])
        sfe = sf[start + e].view(torch.uint8)
        if not _scales_ok(sfe, codes):
            return None
        words[e] = _to_i32(pack_codes(torch, codes, rowmap, ntiles))
        scales[e] = pack_scales(torch, sfe.to(torch.int64), rowmap, ntiles).to(torch.uint8)
    gsc = (gs[start:start + N_LOCAL].float() * SCALE_BIAS).contiguous()
    return words, scales, gsc


# --------------------------------------------------------------------------- kernel runner
# A GEMM spec is ("a", NT, XMODE, ASSIGN, CTAs per SM) or ("b", NT, R, CTAs per SM); a plan is
# {"g1": spec, "g2": spec}. Plans are keyed by the bucket of M (BUCKETS).


# --------------------------------------------------------------------------- family WT (TMA + mbarrier + wgmma)
import ctypes

WT_MIN_TOKENS = 128
WT_STAGES = 8
WT_DIST = 6
WT_CLASSES = (16, 32, 64, 128)
WT_MAXROWS = 2304
WT_NMAX = 64

WT_SRC = r"""
// ---------------------------------------------------------------- family WT: TMA + mbarrier + wgmma
__device__ __forceinline__ u64 desc_sw128(u32 saddr) {
  return (u64)((saddr & 0x3FFFF) >> 4) | ((u64)1 << 16) | ((u64)(1024 >> 4) << 32) | ((u64)1 << 62);
}
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N>
__device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory"); }
__device__ __forceinline__ U4 lds128(u32 a) {
  U4 r;
  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "r"(a) : "memory");
  return r;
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
__device__ __forceinline__ void prefetch_tmap(const void* tmap) {
  asm volatile("prefetch.tensormap [%0];" :: "l"(tmap) : "memory");
}

template <int NTOK> struct Wg;
WGMMA_STRUCTS

__device__ __forceinline__ void w_group_scales(const U4& sc, int d, u32& s_lo, u32& s_hi) {
  const u32 sw = (d < 2) ? sc.x : (d < 4) ? sc.y : (d < 6) ? sc.z : sc.w;
  s_lo = prmt0(sw, (d & 1) ? 0x4242u : 0x4040u) * 16u + 0x70007000u;
  s_hi = prmt0(sw, (d & 1) ? 0x4343u : 0x4141u) * 16u + 0x70007000u;
}
__device__ __forceinline__ int perm_pos(int q) {
  return 16 * ((q & 15) >> 2) + 8 * ((q >> 1) & 1) + 2 * (q >> 4) + (q & 1);
}

// Gather + K-permute the routed x rows into expert-sorted xs; xoff[e] = exclusive prefix of cnt.
// grid = 32 * GB blocks, 256 threads; block (e, part) handles tasks (row k, group) of expert e.
extern "C" __global__ void __launch_bounds__(256) gather_x_kernel(const U4* __restrict__ x, const int* __restrict__ cnt,
                                                                  const int* __restrict__ list, int M, int GB,
                                                                  U4* __restrict__ xs, int* __restrict__ xoff) {
  const int e = blockIdx.x / GB, part = blockIdx.x - e * GB;
  __shared__ int s_off;
  if (threadIdx.x < 32) {
    int v = cnt[threadIdx.x];
    int pre = v;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int u = __shfl_up_sync(FULL, pre, o);
      if ((int)threadIdx.x >= o) pre += u;
    }
    const int excl = pre - v;
    if ((int)threadIdx.x == e) s_off = excl;
    if (part == 0) xoff[threadIdx.x] = excl;
  }
  __syncthreads();
  const int c = cnt[e];
  const int off = s_off;
  const int* lst = list + (size_t)e * M;
  for (int task = part * 256 + threadIdx.x; task < c * 64; task += GB * 256) {
    const int k = task >> 6, grp = task & 63;
    const int tok = lst[k] >> 3;
    U4 v[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) v[i] = ld_nc(x + (size_t)tok * 512 + grp * 8 + i);
    const u16* in = (const u16*)v;
    u16 out[64];
#pragma unroll
    for (int q = 0; q < 64; ++q) out[perm_pos(q)] = in[q];
    const U4* o = (const U4*)out;
    U4* dst = xs + (size_t)(off + k) * 512 + grp * 8;
#pragma unroll
    for (int i = 0; i < 8; ++i) dst[i] = o[i];
  }
}

// MODE 1: SiLU(gate)*up -> bf16 intermediate, expert-sorted rows (row0 + n), permuted columns.
// MODE 2: z = y * gs * (1 + w) -> fp32 rows by route slot, sum of squares.
template <int MODE, int NT>
__device__ __forceinline__ void w_epilogue(const float* __restrict__ acc, int ntl, int col0, int ce, int row0,
                                           const int* __restrict__ lst, int tile, float gs, int g, int t,
                                           u16* __restrict__ inter, float* __restrict__ yout,
                                           float* __restrict__ ss, const float* __restrict__ nw1) {
  if (MODE == 1) {
    const int q = tile * 8 + g;
    const int colp = (q >> 6) * 64 + perm_pos(q & 63);
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
      if (nt < ntl) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int n = nt * 8 + 2 * t + h;
          if (col0 + n < ce) {
            const float gt = acc[4 * nt + h] * gs;
            const float up = acc[4 * nt + 2 + h] * gs;
            const float hv = gt / (1.f + __expf(-gt)) * up;
            inter[(size_t)(row0 + n) * 4096 + colp] = f2bf(hv);
          }
        }
      }
    }
  } else {
    const float w0 = nw1[tile * 16 + g] * gs;
    const float w1 = nw1[tile * 16 + 8 + g] * gs;
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
      if (nt < ntl) {
        float sq[2];
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int idx = col0 + nt * 8 + 2 * t + h;
          const float z0 = acc[4 * nt + h] * w0;
          const float z1 = acc[4 * nt + 2 + h] * w1;
          sq[h] = z0 * z0 + z1 * z1;
          if (idx < ce) {
            const int p = lst[idx];
            yout[(size_t)p * 4096 + tile * 16 + g] = z0;
            yout[(size_t)p * 4096 + tile * 16 + 8 + g] = z1;
          }
        }
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          float v = sq[h];
          v += __shfl_xor_sync(FULL, v, 4);
          v += __shfl_xor_sync(FULL, v, 8);
          v += __shfl_xor_sync(FULL, v, 16);
          sq[h] = v;
        }
        if (g == 0) {
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            const int idx = col0 + nt * 8 + 2 * t + h;
            if (idx < ce) red_add(ss + lst[idx], sq[h]);
          }
        }
      }
    }
  }
}

// Ring layout (dynamic shared, 1024-aligned): X stages [8][NMAX*128], W stages [8][4096], full[8], empty[8].
template <int MODE, int NTOK, int NMAX, int ABL>
__device__ __forceinline__ void wt_item(const char* __restrict__ wrep, const U4* __restrict__ wsf, float gs,
                                        const void* __restrict__ tmap, int ntiles, int e, int tgi, int col0, int ce,
                                        int row0, const int* __restrict__ lst, u16* __restrict__ inter,
                                        float* __restrict__ yout, float* __restrict__ ss,
                                        const float* __restrict__ nw1, u32 ring, u32 gbase) {
  constexpr int NT = NTOK / 8;
  constexpr int XB = NMAX * 128;                 // X stage stride (ring sized for NMAX)
  constexpr int XBYTES = NTOK * 128;             // bytes actually delivered per X stage
  constexpr int WB = 8 * 512;                    // W stage: 8 tiles x 32 lanes x 16 B
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int g = lane >> 2, t = lane & 3;
  const int ntl = min(NT, (ce - col0 + 7) >> 3);
  const u32 wring = ring + 8 * XB;
  const u32 full0 = wring + 8 * WB;
  const u32 empty0 = full0 + 64;
  const int tile = tgi * 8 + warp;
  const size_t tix = (size_t)e * ntiles + tile;
  const U4* sp = wsf + tix * (8 * 32) + lane;
  const char* wsrc = wrep + ((size_t)e * (ntiles / 8) + tgi) * (64 * WB);   // + grp * WB
  const u32 wdst = wring + warp * 512 + lane * 16;

  // producer (thread 0): stage s of group G; wait for the consumers to have released its previous use
  auto issue = [&](int grp) {
    const u32 G = gbase + grp;
    const u32 s = G & 7u;
    mbar_wait(empty0 + 8 * s, ((G >> 3) & 1u) ^ 1u);
    if (ABL == 3) {
      mbar_expect_tx(full0 + 8 * s, WB);
    } else {
      mbar_expect_tx(full0 + 8 * s, XBYTES + WB);
      tma_load_2d(ring + s * XB, tmap, grp * 64, row0, full0 + 8 * s);
    }
    bulk_load(wring + s * WB, wsrc + grp * WB, WB, full0 + 8 * s);
  };
  if (tid == 0) {
#pragma unroll
    for (int j = 0; j < DIST; ++j) issue(j);
  }

  float acc[NT * 4];
#pragma unroll
  for (int i = 0; i < NT * 4; ++i) acc[i] = 0.f;
  U4 sc = ld_nc(sp);
  u32 a[2][4][4];
  const u32 one = 1u;
  const u64 desc0 = desc_sw128(ring);

#pragma unroll 1
  for (int sg = 0; sg < 8; ++sg) {
    U4 scn = sc;
    if (sg + 1 < 8) scn = ld_nc(sp + (sg + 1) * 32);
    const u32 parity = ((gbase >> 3) + sg) & 1u;
#pragma unroll
    for (int d = 0; d < 8; ++d) {
      const int grp = sg * 8 + d;
      if (tid == 0 && grp + DIST < 64) issue(grp + DIST);
      mbar_wait(full0 + 8 * d, parity);
      const U4 w = lds128(wdst + d * WB);
      u32 s_lo, s_hi;
      w_group_scales(sc, d, s_lo, s_hi);
      const u32 wv[4] = {w.x, w.y, w.z, w.w};
      if (ABL == 3) {
        acc[0] += __uint_as_float(w.x ^ w.y ^ w.z ^ w.w ^ s_lo);
      } else
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const u32 q = wv[j];
        if (ABL == 1) {
          a[d & 1][j][0] = q; a[d & 1][j][1] = q ^ s_lo; a[d & 1][j][2] = q ^ s_hi; a[d & 1][j][3] = q + s_lo;
        } else {
          u32 a0 = q & 0x81C081C0u;
          u32 a1 = (q << 3) & 0x81C081C0u;
          u32 a2 = ((q << 6) & 0x01C001C0u) | ((q << 2) & 0x80008000u);
          u32 a3 = ((q >> 3) & 0x01C001C0u) | ((q << 1) & 0x80008000u);
          a[d & 1][j][0] = bmul(a0, s_lo);
          a[d & 1][j][1] = bmul(a1, s_hi);
          a[d & 1][j][2] = bmul(a2, s_lo);
          a[d & 1][j][3] = bmul(a3, s_hi);
        }
      }
      if (ABL == 3) {
      } else {
        wg_fence();
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          Wg<NTOK>::mma(acc, a[d & 1][j][0], a[d & 1][j][1], a[d & 1][j][2], a[d & 1][j][3],
                        desc0 + (u64)((d * XB + 32 * j) >> 4), one);
        }
        wg_commit();
        wg_wait<1>();
      }
      // group grp-1 is complete for this warpgroup: release its stage (one arrive per warp)
      if (lane == 0 && grp >= 1) mbar_arrive(empty0 + 8 * ((d + 7) & 7));
    }
    sc = scn;
  }
  wg_wait<0>();
  if (lane == 0) mbar_arrive(empty0 + 8 * 7);
  w_epilogue<MODE, NT>(acc, ntl, col0, ce, row0, lst, tile, gs, g, t, inter, yout, ss, nw1);
}

__device__ __forceinline__ void w_item_prefix(int c, int tm, int units, int lane, int& nch, int& items, int& pre,
                                              int& total) {
  nch = (c + tm - 1) / tm;
  items = nch * units;
  pre = items;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const int v = __shfl_up_sync(FULL, pre, o);
    if (lane >= o) pre += v;
  }
  total = __shfl_sync(FULL, pre, 31);
}

// tmaps: 4 x 128-byte CUtensorMap (classes 16/32/64/128) over the expert-sorted source of this GEMM.
template <int MODE, int NMAX, int ABL>
__device__ __forceinline__ void gemm_wt(const char* __restrict__ wrep, const U4* __restrict__ wsf, const float* __restrict__ gsc,
                                        const char* __restrict__ tmaps, const int* __restrict__ cnt, const int* __restrict__ xoff,
                                        const int* __restrict__ list, int M, int ntiles, u16* __restrict__ inter,
                                        float* __restrict__ yout, float* __restrict__ ss, const float* __restrict__ nw1,
                                        int clsmask) {
  constexpr int XB = NMAX * 128;
  constexpr int WB = 8 * 512;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  char* smem = (char*)dsmem;
  const u32 sbase = smem_u32(smem);
  const u32 ring = (sbase + 1023u) & ~1023u;
  const u32 full0 = ring + 8 * XB + 8 * WB;
  const u32 empty0 = full0 + 64;
  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < 8; ++s) {
      mbar_init(full0 + 8 * s, 1);
      mbar_init(empty0 + 8 * s, 8);
    }
    fence_barrier_init();
#pragma unroll
    for (int k = 0; k < 4; ++k) prefetch_tmap(tmaps + 128 * k);
  }
  __syncthreads();
  const int c = ld_cg(cnt + lane);
  const int cls = (c <= 16) ? 0 : (c <= 32) ? 1 : (c <= 64 || NMAX == 64) ? 2 : 3;
  const int tm = 16 << cls;
  const int ceff = ((clsmask >> cls) & 1) ? c : 0;
  const int xo = ld_cg(xoff + lane);
  int nch, items, pre, total;
  w_item_prefix(ceff, tm, ntiles / 8, lane, nch, items, pre, total);
  u32 gbase = 0;
  for (int item = blockIdx.x; item < total; item += gridDim.x) {
    const int e = __popc(__ballot_sync(FULL, pre <= item));
    const int local = item - __shfl_sync(FULL, pre - items, e);
    const int ne = __shfl_sync(FULL, nch, e);
    const int ce = __shfl_sync(FULL, c, e);
    const int tme = __shfl_sync(FULL, tm, e);
    const int clse = __shfl_sync(FULL, cls, e);
    const int row0 = __shfl_sync(FULL, xo, e);
    const int tgi = local / ne;
    const int col0 = (local - tgi * ne) * tme;
    const int* lst = list + (size_t)e * M;
    const void* tmap = tmaps + 128 * clse;
    if (clse == 0) {
      wt_item<MODE, 16, NMAX, ABL>(wrep, wsf, gsc[e], tmap, ntiles, e, tgi, col0, ce, row0 + col0, lst, inter, yout, ss, nw1, ring, gbase);
    } else if (clse == 1) {
      wt_item<MODE, 32, NMAX, ABL>(wrep, wsf, gsc[e], tmap, ntiles, e, tgi, col0, ce, row0 + col0, lst, inter, yout, ss, nw1, ring, gbase);
    } else if (clse == 2 || NMAX == 64) {
      wt_item<MODE, 64, NMAX, ABL>(wrep, wsf, gsc[e], tmap, ntiles, e, tgi, col0, ce, row0 + col0, lst, inter, yout, ss, nw1, ring, gbase);
    } else {
      wt_item<MODE, (NMAX == 64 ? 64 : 128), NMAX, ABL>(wrep, wsf, gsc[e], tmap, ntiles, e, tgi, col0, ce, row0 + col0, lst, inter, yout, ss, nw1, ring, gbase);
    }
    gbase += 64;
  }
}

#define WT_PARAMS const char* __restrict__ wrep, const U4* __restrict__ wsf, const float* __restrict__ gsc, \
    const char* __restrict__ tmaps, const int* __restrict__ cnt, const int* __restrict__ xoff, const int* __restrict__ list, \
    int M, int ntiles, u16* __restrict__ inter, float* __restrict__ yout, float* __restrict__ ss, \
    const float* __restrict__ nw1, int clsmask
#define WT_PASS wrep, wsf, gsc, tmaps, cnt, xoff, list, M, ntiles, inter, yout, ss, nw1, clsmask
#define WT_KERNELS(NMAX, MINB, ABL, SUFFIX) \
  extern "C" __global__ void __launch_bounds__(256, MINB) gt1_##SUFFIX(WT_PARAMS) { gemm_wt<1, NMAX, ABL>(WT_PASS); } \
  extern "C" __global__ void __launch_bounds__(256, MINB) gt2_##SUFFIX(WT_PARAMS) { gemm_wt<2, NMAX, ABL>(WT_PASS); }
WT_INSTANCES
"""


def _wt_wgmma_struct(n):
    nacc = n // 2
    d = ",".join(f"%{i}" for i in range(nacc))
    a = ",".join(f"%{nacc + i}" for i in range(4))
    outs = ", ".join(f'"+f"(acc[{i}])' for i in range(nacc))
    return (
        f"template <> struct Wg<{n}> {{\n"
        f"  static __device__ __forceinline__ void mma(float* acc, u32 a0, u32 a1, u32 a2, u32 a3, u64 desc, u32 sd) {{\n"
        f'    asm volatile("{{\\n.reg .pred p;\\nsetp.ne.b32 p, %{nacc + 5}, 0;\\n'
        f"wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 {{{d}}}, {{{a}}}, %{nacc + 4}, p, 1, 1, 0;\\n}}\\n\"\n"
        f'      : {outs}\n'
        f'      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc), "r"(sd));\n'
        f"  }}\n}};\n"
    )


def _wt_source():
    marker = "// ---------------------------------------------------------------- routing"
    preamble = CUDA_SRC.split(marker)[0]
    body = WT_SRC.replace("WGMMA_STRUCTS", "".join(_wt_wgmma_struct(n) for n in WT_CLASSES))
    body = body.replace("WT_INSTANCES", f"WT_KERNELS({WT_NMAX}, 2, 0, main)\n").replace("DIST", str(WT_DIST))
    return preamble + body


def _wt_smem_bytes():
    return 1024 + WT_STAGES * (WT_NMAX * 128 + 4096) + 128


def _wt_repack(words):
    n_e, ntiles = words.shape[0], words.shape[1]
    return words.view(n_e, ntiles // 8, 8, 64, 32, 4).permute(0, 1, 3, 2, 4, 5).contiguous()


def _wt_tensor_maps(t):
    from cuda.bindings import driver as cu

    maps = []
    for ntok in WT_CLASSES:
        res = cu.cuTensorMapEncodeTiled(
            cu.CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, t.data_ptr(),
            [cu.cuuint64_t(4096), cu.cuuint64_t(t.shape[0])], [cu.cuuint64_t(t.stride(0) * 2)],
            [cu.cuuint32_t(64), cu.cuuint32_t(ntok)], [cu.cuuint32_t(1), cu.cuuint32_t(1)],
            cu.CUtensorMapInterleave.CU_TENSOR_MAP_INTERLEAVE_NONE,
            cu.CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_128B,
            cu.CUtensorMapL2promotion.CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
            cu.CUtensorMapFloatOOBfill.CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE)
        err, tmap = res[0], res[1]
        if err != cu.CUresult.CUDA_SUCCESS:
            raise RuntimeError(f"cuTensorMapEncodeTiled: {err}")
        maps.append(bytes(ctypes.string_at(tmap.getPtr(), 128)))
    host = torch.frombuffer(bytearray(b"".join(maps)), dtype=torch.uint8).clone()
    return host.view(4, 128).to(t.device)


class _WtKernels:
    """TMA/mbarrier wgmma grouped GEMM path for M >= WT_MIN_TOKENS (uses production route/finalize)."""

    def __init__(self, state):
        import cupy as cp
        self.cp = cp
        t0 = time.time()
        self.mod = cp.RawModule(code=_wt_source(), options=("--std=c++17", "-arch=sm_90a"))
        self.fn = {name: self.mod.get_function(name) for name in ("gather_x_kernel", "gt1_main", "gt2_main")}
        self.smem = _wt_smem_bytes()
        for name in ("gt1_main", "gt2_main"):
            self.fn[name].max_dynamic_shared_size_bytes = self.smem
        occ = min(int(cp.cuda.driver.occupancyMaxActiveBlocksPerMultiprocessor(self.fn[n].kernel.ptr, 256, self.smem))
                  for n in ("gt1_main", "gt2_main"))
        if occ <= 0:
            raise RuntimeError("family WT not launchable")
        self.grid = state["sms"] * occ
        self.w13r = _wt_repack(state["w13q"])
        self.w2r = _wt_repack(state["w2q"])
        dev = state["w13q"].device
        self.xs = torch.zeros((WT_MAXROWS, 4096), dtype=torch.bfloat16, device=dev)
        self.hs = torch.zeros((WT_MAXROWS, 4096), dtype=torch.bfloat16, device=dev)
        self.xoff = torch.zeros(32, dtype=torch.int32, device=dev)
        self.tmap_x = _wt_tensor_maps(self.xs)
        self.tmap_h = _wt_tensor_maps(self.hs)
        self.compile_s = time.time() - t0
        print(f"OKC| WT compiled in {self.compile_s:.1f}s, occupancy {occ} CTA/SM, grid {self.grid}", flush=True)

    def _launch(self, name, grid, block, args, smem=0):
        stream = torch.cuda.current_stream().cuda_stream
        with self.cp.cuda.ExternalStream(stream):
            self.fn[name]((grid,), (block,), args, shared_mem=smem)

    def run(self, state, inp, b):
        x = inp[0]
        m = x.shape[0]
        gb = 4
        _launch_route(state, inp, b)
        self._launch("gather_x_kernel", 32 * gb, 256,
                     (_p(x), _p(b["cnt"]), _p(b["lst"]), _i(m), _i(gb), _p(self.xs), _p(self.xoff)))
        for mode in (1, 2):
            if mode == 1:
                w, sf, gs, ntiles, tm = self.w13r, state["w13s"], state["g13"], 512, self.tmap_x
            else:
                w, sf, gs, ntiles, tm = self.w2r, state["w2s"], state["g2"], 256, self.tmap_h
            self._launch(f"gt{mode}_main", self.grid, 256,
                         (_p(w), _p(sf), _p(gs), _p(tm), _p(b["cnt"]), _p(self.xoff), _p(b["lst"]), _i(m), _i(ntiles),
                          _p(self.hs), _p(b["y"]), _p(b["ss"]), _p(state["nw1"]), _i(15)), self.smem)
        _launch_fin(state, inp, b)
        return b["out"]


BUCKETS = (1, 8, 16, 32, 128, 256)
DEFAULT_PLANS = {   # H100: H05 per-GEMM sweeps (g1/g2 fallback) and H07 merged sweep ("m")
    1: {"m": ("mf", 1, 1, 3, 2), "g1": ("b", 1, 1, 2), "g2": ("c", 1, 2, 3)},
    8: {"m": ("mf", 1, 1, 4, 2), "g1": ("b", 1, 1, 4), "g2": ("b", 1, 1, 4)},
    16: {"m": ("m", 1, 1, 4), "g1": ("b", 1, 1, 4), "g2": ("b", 1, 1, 4)},
    32: {"m": ("m", 2, 1, 4), "g1": ("b", 2, 1, 4), "g2": ("b", 2, 1, 4)},
    128: {"m": ("m", 2, 1, 4), "g1": ("b", 2, 1, 4), "g2": ("b", 2, 1, 4)},
    256: {"m": ("m", 2, 1, 4), "g1": ("b", 4, 2, 2), "g2": ("b", 2, 1, 4)},
}


def _bucket(m):
    for b in BUCKETS:
        if m <= b:
            return b
    return BUCKETS[-1]


def _kname(mode, spec):
    if spec[0] == "a":
        return f"ga{mode}_n{spec[1]}_x{spec[2]}_a{spec[3]}"
    if spec[0] == "c":
        return f"gc{mode}_n{spec[1]}_k{spec[2]}"
    return f"gb{mode}_n{spec[1]}_r{spec[2]}"


def _smem_bytes(spec):
    if spec[0] == "a":
        return 4 * 8 * spec[1] * 1024 if spec[2] else 0
    if spec[0] == "c":
        return 4 * 8 * spec[1] * 1024 + 2 * 4 * spec[1] * 4 * 32 * 4
    tm = 8 * spec[1]
    return 3 * tm * 1040 + tm * 4


class _Kernels:
    def __init__(self):
        import cupy as cp
        self.cp = cp
        t0 = time.time()
        self.mod = cp.RawModule(code=CUDA_SRC, options=("--std=c++17",))
        self.fn = {name: self.mod.get_function(name) for name in KERNEL_NAMES}
        for mode in (1, 2):
            for nt, xm, asg in A_SPECS:
                n = _smem_bytes(("a", nt, xm, asg, 1))
                if n > 48 * 1024:
                    self._set_smem(self.fn[_kname(mode, ("a", nt, xm, asg))], n)
            for nt, r in B_SPECS:
                n = _smem_bytes(("b", nt, r, 1))
                if n > 48 * 1024:
                    self._set_smem(self.fn[_kname(mode, ("b", nt, r))], n)
            for nt, ks in C_SPECS:
                n = _smem_bytes(("c", nt, ks, 1))
                if n > 48 * 1024:
                    self._set_smem(self.fn[_kname(mode, ("c", nt, ks))], n)
                    if mode == 1:
                        self._set_smem(self.fn[f"gmcf_n{nt}_k{ks}"], n)
        for nt, r in B_SPECS:
            n = _smem_bytes(("b", nt, r, 1))
            if n > 48 * 1024:
                self._set_smem(self.fn[f"gm_n{nt}_r{r}"], n)
                self._set_smem(self.fn[f"gmf_n{nt}_r{r}"], n)
        self.compile_s = time.time() - t0
        self.pdl = None
        try:
            self.pdl = _PDL()
        except Exception as exc:  # noqa: BLE001
            print(f"OKC| PDL unavailable: {exc!r}", flush=True)

    def _set_smem(self, fn, n):
        try:
            fn.max_dynamic_shared_size_bytes = n
        except Exception:  # noqa: BLE001
            drv = self.cp.cuda.driver
            drv.funcSetAttribute(_fptr(fn), getattr(drv, "CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES", 8), n)

    def occupancy(self, name, smem):
        try:
            return int(self.cp.cuda.driver.occupancyMaxActiveBlocksPerMultiprocessor(_fptr(self.fn[name]), 128, smem))
        except Exception:  # noqa: BLE001
            return -1

    def launch(self, name, grid, block, args, smem=0, pdl=False):
        stream = torch.cuda.current_stream().cuda_stream
        if pdl and self.pdl is not None:
            self.pdl.launch(_fptr(self.fn[name]), grid, block, smem, stream, args)
            return
        cp = self.cp
        with cp.cuda.ExternalStream(stream):
            self.fn[name]((grid,), (block,), args, shared_mem=smem)


def _fptr(fn):
    for obj in (fn, getattr(fn, "kernel", None)):
        ptr = getattr(obj, "ptr", None)
        if ptr is not None:
            return int(ptr)
    raise AttributeError("no CUfunction pointer")


class _PDL:
    """Launch with programmatic stream serialization (cuLaunchKernelEx): the kernel may start while
    the previous one in the stream finishes; it calls griddepcontrol.wait before reading its results."""

    def __init__(self):
        from cuda.bindings import driver as cu
        self.cu = cu
        attr = cu.CUlaunchAttribute()
        attr.id = cu.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION
        attr.value.programmaticStreamSerializationAllowed = 1
        self.attr = attr

    def launch(self, fptr, grid, block, smem, stream, args):
        cu = self.cu
        cfg = cu.CUlaunchConfig()
        cfg.gridDimX, cfg.gridDimY, cfg.gridDimZ = grid, 1, 1
        cfg.blockDimX, cfg.blockDimY, cfg.blockDimZ = block, 1, 1
        cfg.sharedMemBytes = smem
        cfg.hStream = cu.CUstream(stream)
        cfg.attrs = [self.attr]
        cfg.numAttrs = 1
        store = [np.array([a]) for a in args]
        params = np.array([v.ctypes.data for v in store], dtype=np.uint64)
        res = cu.cuLaunchKernelEx(cfg, cu.CUfunction(fptr), params.ctypes.data, 0)
        err = res[0] if isinstance(res, tuple) else res
        if err != cu.CUresult.CUDA_SUCCESS:
            raise RuntimeError(f"cuLaunchKernelEx: {err}")


def _p(t):
    return np.uint64(t.data_ptr())


def _i(v):
    return np.int32(v)


def _alloc(m, dev, ndone=0):
    return {
        "ndone": ndone,
        "done": torch.empty(max(ndone, 1), dtype=torch.int32, device=dev),
        "cnt": torch.empty(N_LOCAL, dtype=torch.int32, device=dev),
        "pos": torch.empty(m * TOP_K, dtype=torch.int32, device=dev),
        "lst": torch.empty(N_LOCAL * m, dtype=torch.int32, device=dev),
        "ss": torch.empty(m * TOP_K, dtype=torch.float32, device=dev),
        "inter": torch.empty((m * TOP_K, I), dtype=torch.bfloat16, device=dev),
        "y": torch.empty((m * TOP_K, H), dtype=torch.float32, device=dev),
        "out": torch.empty((m, H), dtype=torch.bfloat16, device=dev),
    }


def _prep_inputs(data):
    return (data["hidden_states"].contiguous(), data["topk_ids"].to(torch.int32).contiguous(),
            data["topk_weights"].to(torch.float32).contiguous(), data["config"]["local_start"])


def _launch_route(state, inp, b):
    x, ids, tw, start = inp
    m = x.shape[0]
    state["k"].launch("route_kernel", 1, 1024, (_p(ids), _i(m * TOP_K), _i(m), _i(start), _p(b["cnt"]), _p(b["lst"]),
                                                _p(b["ss"]), _p(b["done"]), _i(b["ndone"]), _p(b["pos"])))


def _launch_gemm(state, mode, spec, inp, b):
    x = inp[0]
    m = x.shape[0]
    if mode == 1:
        w, sf, gs, src, ntiles = state["w13q"], state["w13s"], state["g13"], x, 512
    else:
        w, sf, gs, src, ntiles = state["w2q"], state["w2s"], state["g2"], b["inter"], 256
    state["k"].launch(_kname(mode, spec), state["sms"] * spec[-1], 128,
                      (_p(w), _p(sf), _p(gs), _p(src), _p(b["cnt"]), _p(b["lst"]), _i(m), _i(ntiles),
                       _p(b["inter"]), _p(b["y"]), _p(b["ss"]), _p(state["nw1"])), _smem_bytes(spec),
                      pdl=state["pdl"])


def _launch_fin(state, inp, b):
    x, ids, tw, start = inp
    state["k"].launch("finalize_kernel", x.shape[0], 256, (_p(ids), _p(tw), _i(start), _p(b["y"]), _p(b["ss"]),
                                                           _p(b["out"])), pdl=state["pdl"])


def _merged_name(kind, nt, r):
    if kind == "mc":
        return f"gmcf_n{nt}_k{r}", _smem_bytes(("c", nt, r, 1))
    return f"{'gmf' if kind == 'mf' else 'gm'}_n{nt}_r{r}", _smem_bytes(("b", nt, r, 1))


def _merged_grid(state, nt, r, bps, name="gm", kind=None):
    """CTAs for the merged kernel: all must be co-resident (GEMM2 items spin on GEMM1 items)."""
    kname, smem = _merged_name(kind, nt, r) if kind else (f"{name}_n{nt}_r{r}", _smem_bytes(("b", nt, r, 1)))
    occ = state["k"].occupancy(kname, smem)
    if occ <= 0:
        raise RuntimeError("occupancy unknown: merged kernel unsafe")
    return state["sms"] * min(bps, occ)


def _launch_merged(state, spec, inp, b):
    kind, nt, r, bps = spec[:4]
    pf = spec[4] if len(spec) > 4 else 0
    kname, smem = _merged_name(kind, nt, r)
    x, ids, tw, start = inp
    m = x.shape[0]
    maxch = b["ndone"] // (2 * N_LOCAL)
    state["k"].launch(kname, _merged_grid(state, nt, r, bps, kind=kind), 128,
                      (_p(state["w13q"]), _p(state["w13s"]), _p(state["g13"]), _p(state["w2q"]), _p(state["w2s"]),
                       _p(state["g2"]), _p(x), _p(b["cnt"]), _p(b["lst"]), _i(m), _p(b["inter"]), _p(b["y"]),
                       _p(b["ss"]), _p(state["nw1"]), _p(b["done"]), _i(maxch), _p(ids), _p(tw), _i(start),
                       _p(b["pos"]), _p(b["out"])) + ((_i(pf),) if kind != "mc" else ()), smem)


def _run_mine(data, state, plan=None):
    inp = _prep_inputs(data)
    m = inp[0].shape[0]
    if plan is None and state.get("wt") is not None and m >= WT_MIN_TOKENS:
        return state["wt"].run(state, inp, _alloc(m, inp[0].device))
    if plan is None:
        plan = state["plans"][_bucket(m)]
    if "m" in plan and state.get("merged", True):
        tm = 8 * plan["m"][1]
        b = _alloc(m, inp[0].device, 2 * N_LOCAL * ((m + tm - 1) // tm))
        _launch_route(state, inp, b)
        _launch_merged(state, plan["m"], inp, b)
        if plan["m"][0] in ("mf", "mc"):
            return b["out"]
    else:
        b = _alloc(m, inp[0].device)
        _launch_route(state, inp, b)
        _launch_gemm(state, 1, plan["g1"], inp, b)
        _launch_gemm(state, 2, plan["g2"], inp, b)
    _launch_fin(state, inp, b)
    return b["out"]


# --------------------------------------------------------------------------- SGLang fallback (= baseline.py)

BLOCK_SIZE_M_CANDIDATES = (8, 16, 32, 48, 64)


def _sgl_prepare(weights):
    from sglang.srt.layers.quantization.marlin_utils import marlin_make_workspace
    from sglang.srt.layers.quantization.marlin_utils_fp4 import prepare_moe_nvfp4_layer_for_marlin
    device = weights["w13"].device
    start, count = 0, N_LOCAL
    sl = slice(start, start + count)
    layer = types.SimpleNamespace(
        quant_config=types.SimpleNamespace(group_size=16),
        moe_runner_config=types.SimpleNamespace(is_gated=True),
        intermediate_size_per_partition=weights["w13"].shape[1] // 2,
        params_dtype=torch.bfloat16,
        w13_weight=weights["w13"][sl].contiguous(),
        w2_weight=weights["w2"][sl].contiguous(),
        w13_weight_scale=weights["w13_sf"][sl].contiguous(),
        w2_weight_scale=weights["w2_sf"][sl].contiguous(),
        w13_weight_scale_2=weights["w13_gs"][sl].contiguous(),
        w2_weight_scale_2=weights["w2_gs"][sl].contiguous(),
    )
    prepare_moe_nvfp4_layer_for_marlin(layer)
    expert_map = torch.full((N_EXPERTS,), -1, dtype=torch.int32, device=device)
    expert_map[start:start + count] = torch.arange(count, dtype=torch.int32, device=device)
    bank = {
        "w13": layer.w13_weight.data, "w13_s": layer.w13_weight_scale.data, "w13_gs": layer.w13_weight_scale_2.data,
        "w2": layer.w2_weight.data, "w2_s": layer.w2_weight_scale.data, "w2_gs": layer.w2_weight_scale_2.data,
        "expert_map": expert_map, "count": count, "size_n": layer.intermediate_size_per_partition,
    }
    return {"bank": bank, "workspace": marlin_make_workspace(device, max_blocks_per_sm=4),
            "norm_w": (weights["post_norm_w"].float() + 1.0).to(torch.bfloat16)}


def _run_sgl(data, sgl):
    from sgl_kernel.scalar_type import scalar_types
    from sglang.kernels.ops.activation.activation import silu_and_mul
    from sglang.kernels.ops.moe.moe_wna16_marlin import moe_wna16_marlin_gemm
    from sglang.kernels.ops.muse_spark_v12.fused_post_expert_norm_weighted_sum_triton import (
        fused_post_expert_norm_weighted_sum,
    )
    from sglang.srt.layers.moe.fused_moe_triton import moe_align_block_size
    bank = sgl["bank"]
    x = data["hidden_states"].contiguous()
    num_tokens, size_k = x.shape
    size_n = bank["size_n"]
    gemm1_n = 2 * size_n
    local_ids = bank["expert_map"][data["topk_ids"].to(torch.int32)].contiguous()
    topk_weights = data["topk_weights"].to(torch.float32).contiguous()
    for block_size_m in BLOCK_SIZE_M_CANDIDATES:
        if num_tokens * TOP_K / bank["count"] / block_size_m < 0.9:
            break
    sorted_ids, block_experts, n_padded = moe_align_block_size(local_ids, block_size_m, N_EXPERTS)
    cache2 = torch.empty((num_tokens * TOP_K, size_n), device=x.device, dtype=x.dtype)
    cache13 = torch.empty((num_tokens * TOP_K * max(gemm1_n, size_k),), device=x.device, dtype=x.dtype)
    cache1 = cache13[: num_tokens * TOP_K * gemm1_n].view(-1, gemm1_n)
    cache3 = cache13[: num_tokens * TOP_K * size_k].view(-1, size_k)
    common = dict(moe_block_size=block_size_m, mul_topk_weights=False, is_ep=True,
                  b_q_type=scalar_types.float4_e2m1f, is_k_full=True, use_atomic_add=False,
                  use_fp32_reduce=True, is_zp_float=False)
    ws = sgl["workspace"]
    cache1 = moe_wna16_marlin_gemm(
        x, cache1, bank["w13"], None, bank["w13_s"], bank["w13_gs"], None, None, None, ws,
        sorted_ids, block_experts, n_padded, topk_weights, top_k=TOP_K,
        size_m=num_tokens, size_n=gemm1_n, size_k=size_k, **common)
    silu_and_mul(cache1.view(-1, gemm1_n), cache2, expert_ids=local_ids.view(-1), expert_step=1)
    y = moe_wna16_marlin_gemm(
        cache2, cache3, bank["w2"], None, bank["w2_s"], bank["w2_gs"], None, None, None, ws,
        sorted_ids, block_experts, n_padded, topk_weights, top_k=1,
        size_m=num_tokens * TOP_K, size_n=size_k, size_k=size_n, **common).view(num_tokens, TOP_K, size_k)
    return fused_post_expert_norm_weighted_sum(
        y, topk_weights, norm_weight=sgl["norm_w"], eps=POST_NORM_EPS, weight_first=True,
        slot_expert_ids=local_ids)


# --------------------------------------------------------------------------- generic slow path

def _run_torch(data, weights):
    cfg = data["config"]
    x = data["hidden_states"]
    ids = data["topk_ids"].long()
    out = torch.zeros(x.shape, dtype=torch.float32, device=x.device)
    for e in range(cfg["local_start"], cfg["local_start"] + cfg["local_count"]):
        g = (data["topk_weights"] * (ids == e)).sum(-1)
        w13 = dequantize(weights["w13"][e], weights["w13_sf"][e], weights["w13_gs"][e]).to(torch.bfloat16)
        h = x @ w13.T
        inter = torch.nn.functional.silu(h[:, :I]) * h[:, I:]
        w2 = dequantize(weights["w2"][e], weights["w2_sf"][e], weights["w2_gs"][e]).to(torch.bfloat16)
        y = (inter @ w2.T).float() * (1.0 + weights["post_norm_w"].float())
        y = y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + POST_NORM_EPS)
        out += g[:, None] * y
    return out.to(torch.bfloat16)


# --------------------------------------------------------------------------- dev harness (TUNE)

def _gen_input(bs, seed, dist="normal", device="cuda"):
    """Same construction as the task's input generator (ep8, this GPU the busiest)."""
    gen = torch.Generator(device=device).manual_seed(seed)
    x = torch.randn((bs, H), generator=gen, device=device).to(torch.bfloat16)
    scores = torch.rand((bs, N_EXPERTS), generator=gen, device=device)
    if dist == "normal":
        z = torch.randn((N_EXPERTS,), generator=gen, device=device)
        u = torch.rand((N_EXPERTS,), generator=gen, device=device).clamp(min=1e-12)
        scores = scores + 0.03 * z / (-u.log()).sqrt()
    if dist == "skewed":
        heat = torch.rand((N_EXPERTS,), generator=gen, device=device).pow(6) * 4
        scores = scores + heat
        n = max(1, int(H * 0.01))
        idx = torch.randperm(H, generator=gen, device=device)[:n]
        x = x.clone()
        x[..., idx] = (x[..., idx].float() * 30.0).to(x.dtype)
    routed = scores.topk(TOP_K, dim=-1)
    ids = routed.indices
    pairs = torch.bincount((ids // N_LOCAL).flatten(), minlength=N_EXPERTS // N_LOCAL)
    ids = (ids - N_LOCAL * pairs.argmax()) % N_EXPERTS
    return {
        "hidden_states": x,
        "topk_ids": ids.to(torch.int32),
        "topk_weights": (routed.values / routed.values.sum(-1, keepdim=True)).float(),
        "config": {"bs": bs, "d_hidden": H, "d_expert": I, "n_experts": N_EXPERTS, "local_start": 0,
                   "local_count": N_LOCAL, "top_k": TOP_K, "sharding": "ep8"},
    }


def _ref(data, deq):
    x = data["hidden_states"].float()
    ids = data["topk_ids"].long()
    out = torch.zeros(x.shape, dtype=torch.float32, device=x.device)
    for e in range(N_LOCAL):
        tok, slot = (ids == e).nonzero(as_tuple=True)
        if tok.numel() == 0:
            continue
        w13, w2, nw = deq[e]
        h = x[tok] @ w13.T
        inter = torch.nn.functional.silu(h[:, :I]) * h[:, I:]
        y = (inter @ w2.T) * nw
        y = y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + POST_NORM_EPS)
        out.index_add_(0, tok, y * data["topk_weights"][tok, slot].unsqueeze(1))
    return out.to(torch.bfloat16)


def _compare(out, ref, tol=1.5e-2):
    o, r = out.float(), ref.float()
    if not torch.isfinite(o).all():
        return False, float("nan"), float("nan")
    d = o - r
    err = float(d.norm() / r.norm().clamp(min=1e-12))
    rows_ref = r.norm(dim=-1)
    row_err = d.norm(dim=-1) / torch.maximum(rows_ref, (0.1 * rows_ref.mean()).clamp(min=1e-12))
    worst = float(row_err.max())
    return err <= tol and worst <= 5 * tol, err, worst


def _bench_us(fn, flush, reps=25):
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        fn()
        fn()
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        fn()
    starts = [torch.cuda.Event(enable_timing=True) for _ in range(reps)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(reps)]
    for i in range(reps):
        flush.zero_()
        starts[i].record()
        graph.replay()
        ends[i].record()
    torch.cuda.synchronize()
    del graph
    return 1000 * statistics.median(s.elapsed_time(e) for s, e in zip(starts, ends))


def _routing_stats(data):
    ids = data["topk_ids"].long()
    local = ids[(ids >= 0) & (ids < N_LOCAL)]
    cnt = torch.bincount(local, minlength=N_LOCAL)
    return int(local.numel()), int((cnt > 0).sum()), int(cnt.max())


def _quick_check(state, weights):
    """Untimed guard for the hardcoded plans: run each plan bucket once (plus a 33- and 257-token
    case) against an FP32 reference over the touched experts only; any failure means SGLang."""
    nw = 1.0 + weights["post_norm_w"].float()
    ok_all = True
    for bs, seed in ((1, 11), (8, 12), (16, 13), (33, 14), (128, 15), (257, 16)):
        data = _gen_input(bs, seed)
        ids = data["topk_ids"]
        deq = {}
        for e in torch.unique(ids[(ids >= 0) & (ids < N_LOCAL)]).tolist():
            deq[e] = (dequantize(weights["w13"][e], weights["w13_sf"][e], weights["w13_gs"][e]),
                      dequantize(weights["w2"][e], weights["w2_sf"][e], weights["w2_gs"][e]), nw)
        ref = _ref(data, _DeqView(deq))
        _run_mine(data, state)
        ok, err, worst = _compare(_run_mine(data, state), ref)
        ok_all &= ok
        print(f"OKC| quick check bs{bs}: {'ok' if ok else 'FAIL'} {err:.2e}/{worst:.2e}", flush=True)
        del deq
    torch.cuda.empty_cache()
    return ok_all


class _DeqView:
    """deq[e] for touched experts; _ref skips the others (no routes)."""

    def __init__(self, d):
        self.d = d

    def __getitem__(self, e):
        return self.d[e]


def _check_specs(state, weights, specs):
    """Run the full path with each spec on both GEMMs on the test shapes; return the passing specs."""
    t0 = time.time()
    nw = 1.0 + weights["post_norm_w"].float()
    deq = [(dequantize(weights["w13"][e], weights["w13_sf"][e], weights["w13_gs"][e]),
            dequantize(weights["w2"][e], weights["w2_sf"][e], weights["w2_gs"][e]), nw) for e in range(N_LOCAL)]
    cases = [(4, "normal"), (33, "normal"), (257, "normal"), (128, "skewed"), (1, "normal"), (16, "normal")]
    datas = [(_gen_input(bs, 1000 + bs, dist), bs, dist) for bs, dist in cases]
    refs = [_ref(d, deq) for d, _, _ in datas]
    del deq
    torch.cuda.empty_cache()
    good = []
    for spec in specs:
        plan = {"g1": spec, "g2": spec}
        worst_err, ok_all = 0.0, True
        for (data, bs, dist), ref in zip(datas, refs):
            try:
                _run_mine(data, state, plan)
                out = _run_mine(data, state, plan)  # twice: buffers and accumulators must reset
                ok, err, worst = _compare(out, ref)
            except Exception as exc:  # noqa: BLE001
                ok, err, worst = False, float("nan"), float("nan")
                print(f"OKC| spec {spec} bs{bs}: {type(exc).__name__} {str(exc)[:200]}", flush=True)
            worst_err = max(worst_err, worst) if worst == worst else float("nan")
            if not ok:
                ok_all = False
                print(f"OKC| FAIL spec {spec} bs{bs} {dist}: err {err:.3e} worst {worst:.3e}", flush=True)
        if ok_all:
            good.append(spec)
    torch.cuda.synchronize()
    print(f"OKC| checked {len(specs)} specs, {len(good)} pass ({time.time() - t0:.1f}s) pdl={state['pdl']}", flush=True)
    return good, datas, refs


def _graph_check(state, datas, refs):
    """Replay kernel_fn's CUDA graph (chosen plans, PDL as configured) and check its output."""
    ok_all = True
    for (data, bs, dist), ref in zip(datas, refs):
        holder = {}
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            _run_mine(data, state)
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            holder["out"] = _run_mine(data, state)
        for _ in range(3):
            graph.replay()
        torch.cuda.synchronize()
        ok, err, worst = _compare(holder["out"], ref)
        ok_all &= ok
        print(f"OKC| graph check bs{bs} {dist}: {'ok' if ok else 'FAIL'} {err:.2e}/{worst:.2e}", flush=True)
        del graph
    return ok_all


def _tune(state, weights):
    t0 = time.time()
    dev = weights["w13"].device
    k = state["k"]
    a_all = [("a", nt, xm, asg) for nt, xm, asg in A_SPECS]
    b_all = [("b", nt, r) for nt, r in B_SPECS]
    for base in a_all + b_all:
        name = _kname(1, base)
        f1, f2 = k.fn[name], k.fn[_kname(2, base)]
        smem = _smem_bytes(base + (1,))
        print(f"OKC| {name}: regs {f1.num_regs}/{f2.num_regs} local {f1.local_size_bytes}/{f2.local_size_bytes} "
              f"smem {smem} occ {k.occupancy(name, smem)}/{k.occupancy(_kname(2, base), smem)}", flush=True)
    good, cdatas, crefs = _check_specs(state, weights, [sp + (4,) for sp in a_all] + [sp + (2,) for sp in b_all])
    good = set(good)
    good_base = {sp[:-1] for sp in good}
    if not good_base:
        return False

    flush = torch.empty(512 << 20, dtype=torch.uint8, device=dev)
    cand = {
        1: [("a", 1, xm, asg, bps) for xm in (0, 1) for asg in (0, 1) for bps in (2, 4)] + [("b", 1, 1, 2), ("b", 1, 1, 4)],
        8: [("a", 1, xm, asg, bps) for xm in (0, 1) for asg in (0, 1) for bps in (2, 4)] + [("b", 1, 1, 2), ("b", 1, 1, 4)],
        16: [("a", nt, 1, asg, bps) for nt in (1, 2) for asg in (0, 1) for bps in (2, 4)] + [("a", 1, 0, 0, 4)]
            + [("b", nt, r, bps) for nt, r in ((1, 1), (2, 1), (2, 2)) for bps in (2, 4)],
        32: [("a", nt, 1, asg, bps) for nt in (1, 2) for asg in (0, 1) for bps in (2, 4)] + [("a", 1, 0, 0, 4)]
            + [("b", nt, r, bps) for nt, r in ((1, 1), (2, 1), (2, 2), (4, 1)) for bps in (2, 4)],
        128: [("a", 1, 1, 1, 4), ("a", 2, 1, 1, 4), ("a", 2, 0, 0, 4)]
             + [("b", nt, r, bps) for nt, r in B_SPECS for bps in (1, 2, 3, 4)],
        256: [("a", 1, 1, 1, 4), ("a", 2, 1, 1, 4), ("a", 2, 0, 0, 4)]
             + [("b", nt, r, bps) for nt, r in B_SPECS for bps in (1, 2, 3, 4)],
    }
    plans = {}
    for bs, cands in cand.items():
        cands = [c for c in cands if c[:-1] in good_base]
        runs = []
        for seed in (7 + bs, 1007 + bs):
            data = _gen_input(bs, seed)
            inp = _prep_inputs(data)
            bufs = _alloc(bs, dev)
            _launch_route(state, inp, bufs)
            _launch_gemm(state, 1, cands[0], inp, bufs)
            runs.append((data, inp, bufs, _routing_stats(data)))
        torch.cuda.synchronize()
        stats = " ".join(f"{r}/{a}/{m}" for _, _, _, (r, a, m) in runs)
        mbs = {1: sum(st[1] for *_, st in runs) * 18.87, 2: sum(st[1] for *_, st in runs) * 9.44}
        best = {}
        for mode in (1, 2):
            res = []
            for spec in cands:
                occ = k.occupancy(_kname(mode, spec), _smem_bytes(spec))
                if 0 < occ < spec[-1]:
                    continue
                us = sum(_bench_us(lambda: _launch_gemm(state, mode, spec, inp, bufs), flush) for _, inp, bufs, _ in runs)
                res.append((us, spec))
            res.sort()
            best[mode] = res[0][1]
            print(f"OKC| bs{bs} g{mode} [{stats}]: "
                  + " ".join(f"{''.join(str(v) for v in sp)}={us:.1f}({mbs[mode] / us:.2f})" for us, sp in res[:8]),
                  flush=True)
        plan = {"g1": best[1], "g2": best[2]}
        plans[bs] = plan
        r_us = sum(_bench_us(lambda: _launch_route(state, inp, bufs), flush) for _, inp, bufs, _ in runs)
        f_us = sum(_bench_us(lambda: _launch_fin(state, inp, bufs), flush) for _, inp, bufs, _ in runs)
        base = sum(_bench_us(lambda: _run_sgl(data, state["sgl"]), flush) for data, *_ in runs)
        pdl_saved = state["pdl"]
        full = {}
        for pdl in ((False, True) if pdl_saved else (False,)):
            state["pdl"] = pdl
            full[pdl] = sum(_bench_us(lambda: _run_mine(data, state, plan), flush) for data, *_ in runs)
        state["pdl"] = pdl_saved
        print(f"OKC| bs{bs} full(2 seeds) {' '.join(f'pdl{int(k_)}={v:.1f}' for k_, v in full.items())} vs sgl {base:.1f}"
              f" (x{base / min(full.values()):.2f}); route {r_us:.1f} fin {f_us:.1f} plan {plan}", flush=True)
    state["plans"].update(plans)
    print(f"OKC| PLANS {plans} tuned {time.time() - t0:.1f}s", flush=True)
    del flush
    torch.cuda.empty_cache()
    if not _graph_check(state, cdatas, crefs):
        if state["pdl"]:
            state["pdl"] = False
            print("OKC| graph check failed with PDL; retrying without", flush=True)
            return _graph_check(state, cdatas, crefs)
        return False
    return True


# --------------------------------------------------------------------------- interface

def prepare(weights: Weights) -> dict:
    t0 = time.time()
    dev = weights["w13"].device
    props = torch.cuda.get_device_properties(dev)
    state = {"weights": weights, "sms": props.multi_processor_count, "mine": False, "pdl": False,
             "plans": {b: dict(p) for b, p in DEFAULT_PLANS.items()}}
    try:
        import cupy
        print(f"OKC| torch {torch.__version__} cupy {cupy.__version__} {props.name} sms {props.multi_processor_count}",
              flush=True)
    except Exception as exc:  # noqa: BLE001
        print(f"OKC| cupy import failed: {exc!r}", flush=True)
    state["sgl"] = _sgl_prepare(weights)
    print(f"OKC| sgl prepared {time.time() - t0:.1f}s", flush=True)
    try:
        k = _Kernels()
        print(f"OKC| compiled {len(KERNEL_NAMES)} kernels in {k.compile_s:.1f}s", flush=True)
        state["k"] = k
        state["pdl"] = k.pdl is not None
        b13 = _pack_bank(weights["w13"], weights["w13_sf"], weights["w13_gs"], rowmap13, 512, 0)
        b2 = _pack_bank(weights["w2"], weights["w2_sf"], weights["w2_gs"], rowmap2, 256, 0)
        if b13 is None or b2 is None:
            print("OKC| scales outside the fast path: using SGLang", flush=True)
        else:
            state["w13q"], state["w13s"], state["g13"] = b13
            state["w2q"], state["w2s"], state["g2"] = b2
            state["nw1"] = (1.0 + weights["post_norm_w"].float()).contiguous()
            try:
                for plan in state["plans"].values():
                    if "m" in plan:
                        _merged_grid(state, *plan["m"][1:4], kind=plan["m"][0])
                state["merged"] = True
            except Exception as exc:  # noqa: BLE001
                state["merged"] = False
                print(f"OKC| merged kernel disabled: {exc}", flush=True)
            torch.cuda.synchronize()
            print(f"OKC| packed {time.time() - t0:.1f}s", flush=True)
            try:
                state["wt"] = _WtKernels(state)
            except Exception as exc:  # noqa: BLE001
                import traceback
                state["wt"] = None
                print("OKC| WT disabled: " + "".join(traceback.format_exception(exc))[-1500:], flush=True)
            state["mine"] = _tune(state, weights) if TUNE else _quick_check(state, weights)
            if not state["mine"] and state.get("wt") is not None:
                print("OKC| WT quick check failed; retrying production-only", flush=True)
                state["wt"] = None
                state["mine"] = _quick_check(state, weights)
    except Exception as exc:  # noqa: BLE001
        import traceback
        print("OKC| mine failed: " + "".join(traceback.format_exception(exc))[-3000:], flush=True)
        state["mine"] = False
    torch.cuda.synchronize()
    print(f"OKC| prepare done {time.time() - t0:.1f}s mine={state['mine']}", flush=True)
    return state


def kernel_fn(data: Inputs, state: dict) -> torch.Tensor:
    cfg = data["config"]
    if cfg["local_count"] != N_LOCAL:
        return _run_torch(data, state["weights"])
    if state["mine"]:
        return _run_mine(data, state)
    if cfg["local_start"] == 0:
        return _run_sgl(data, state["sgl"])
    return _run_torch(data, state["weights"])
