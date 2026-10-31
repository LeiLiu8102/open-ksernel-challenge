"""Family WT: NVFP4 W4A16 grouped GEMM on Hopper WGMMA with a TMA/mbarrier pipeline.

Data movement (per CTA = 2 warpgroups = 8 production 16-row tiles = 128 weight rows, one token chunk):
- X rows are gathered once per call into `xs` (expert-sorted, K-permuted, bf16 [rows, 4096]) by
  `gather_x_kernel`; every item's chunk is then a contiguous [NTOK, 4096] block and each 64-wide K
  group is ONE 2D TMA load (box 64 x NTOK, 128-byte swizzle) into the wgmma B layout.
- Weights are repacked in prepare() so that a CTA's 8 tiles x 512 B of one K group are contiguous:
  one 4 KiB bulk copy per group. Lanes read their 16 B from shared memory, dequantize with the
  production shift/mask/bf16x2 sequence into the wgmma A fragment, and the warpgroup issues four
  m64nNk16 RS wgmmas per group.
- 8-stage ring, prefetch distance 6, full/empty mbarriers (producer = thread 0), no __syncthreads
  in the main loop. GEMM1's epilogue writes the intermediate expert-sorted and K-permuted, so GEMM2
  reads it with the same TMA path. Outputs (y rows by route slot) are unchanged from production.
"""
from __future__ import annotations

import ctypes

import numpy as np

STAGES = 8
DIST = 6
CLASSES = (16, 32, 64, 128)
MAXROWS = 2304   # >= 257 * 8 local routes, multiple of 128


def perm_pos():
    pos = np.empty(64, dtype=np.int64)
    for q in range(64):
        t, rem = q >> 4, q & 15
        j, half, h = rem >> 2, (rem >> 1) & 1, rem & 1
        pos[q] = 16 * j + 8 * half + 2 * t + h
    return pos


def wgmma_struct(n):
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

# (nmax, min_blocks, suffix, ablation: 0 normal, 1 no dequant [timing only], 2 no wgmma [timing only])
VARIANTS = [
    (64, 2, "n64_b2", 0),
    (64, 2, "n64_b2_nodq", 1),
    (64, 2, "n64_b2_wonly", 3),
]


def smem_bytes(nmax):
    return 1024 + STAGES * (nmax * 128 + 4096) + 128


def kernel_names(variants=VARIANTS):
    return ["gather_x_kernel"] + [f"gt{m}_{v[2]}" for v in variants for m in (1, 2)]


def build_source(production_src: str, variants=VARIANTS) -> str:
    marker = "// ---------------------------------------------------------------- routing"
    preamble = production_src.split(marker)[0]
    body = WT_SRC.replace("WGMMA_STRUCTS", "".join(wgmma_struct(n) for n in CLASSES))
    body = body.replace("WT_INSTANCES", "".join(f"WT_KERNELS({nmax}, {minb}, {abl}, {suf})\n" for nmax, minb, suf, abl in variants))
    body = body.replace("DIST", str(DIST))
    return preamble + body


def repack_w(words):
    """Production words int32 [32, ntiles, 64, 32, 4] -> [32, ntiles/8, 64, 8, 32, 4] contiguous (4 KiB per CTA group)."""
    n_e, ntiles = words.shape[0], words.shape[1]
    return words.view(n_e, ntiles // 8, 8, 64, 32, 4).permute(0, 1, 3, 2, 4, 5).contiguous()


def make_tensor_maps(t):
    """4 CUtensorMaps (box 64 x NTOK for each class) over t: bf16 [rows, 4096] contiguous -> uint8 [4, 128] cuda."""
    import torch
    from cuda.bindings import driver as cu

    maps = []
    for ntok in CLASSES:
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
        maps.append(bytearray(ctypes.string_at(tmap.getPtr(), 128)))
    host = torch.frombuffer(b"".join(bytes(m) for m in maps), dtype=torch.uint8).clone()
    return host.view(4, 128).cuda()


class WtKernels:
    """Compile family WT next to a loaded production submission module `sub` and its prepared `state`."""

    def __init__(self, sub, state, variants=VARIANTS, options=("--std=c++17", "-arch=sm_90a")):
        import cupy as cp
        import torch
        self.cp, self.torch, self.sub = cp, torch, sub
        self.variants = {v[2]: v for v in variants}
        self.src = build_source(sub.CUDA_SRC, variants)
        self.mod = cp.RawModule(code=self.src, options=options)
        self.fn = {name: self.mod.get_function(name) for name in kernel_names(variants)}
        self.sms = torch.cuda.get_device_properties(0).multi_processor_count
        self.occ = {}
        for nmax, minb, suf, abl in variants:
            for m in (1, 2):
                name = f"gt{m}_{suf}"
                self.fn[name].max_dynamic_shared_size_bytes = smem_bytes(nmax)
                self.occ[name] = int(cp.cuda.driver.occupancyMaxActiveBlocksPerMultiprocessor(
                    self.fn[name].kernel.ptr, 256, smem_bytes(nmax)))
        # weights: repack once; persistent sorted buffers and their tensor maps
        self.w13r = repack_w(state["w13q"])
        self.w2r = repack_w(state["w2q"])
        dev = state["w13q"].device
        self.xs = torch.zeros((MAXROWS, 4096), dtype=torch.bfloat16, device=dev)
        self.hs = torch.zeros((MAXROWS, 4096), dtype=torch.bfloat16, device=dev)
        self.xoff = torch.zeros(32, dtype=torch.int32, device=dev)
        self.tmap_x = make_tensor_maps(self.xs)
        self.tmap_h = make_tensor_maps(self.hs)

    def launch(self, name, grid, block, args, smem=0):
        stream = self.torch.cuda.current_stream().cuda_stream
        with self.cp.cuda.ExternalStream(stream):
            self.fn[name]((grid,), (block,), args, shared_mem=smem)

    def gather(self, x, b, m, gb=4):
        p = lambda t: np.uint64(t.data_ptr())  # noqa: E731
        self.launch("gather_x_kernel", 32 * gb, 256, (p(x), p(b["cnt"]), p(b["lst"]), np.int32(m), np.int32(gb), p(self.xs), p(self.xoff)))

    def gemm(self, mode, state, b, m, variant="n64_b2", clsmask=15, grid=None):
        if mode == 1:
            w, sf, gs, ntiles, tm = self.w13r, state["w13s"], state["g13"], 512, self.tmap_x
        else:
            w, sf, gs, ntiles, tm = self.w2r, state["w2s"], state["g2"], 256, self.tmap_h
        nmax = self.variants[variant][0]
        name = f"gt{mode}_{variant}"
        if grid is None:
            grid = self.sms * max(1, self.occ[name])
        p = lambda t: np.uint64(t.data_ptr())  # noqa: E731
        self.launch(name, grid, 256,
                    (p(w), p(sf), p(gs), p(tm), p(b["cnt"]), p(self.xoff), p(b["lst"]), np.int32(m), np.int32(ntiles),
                     p(self.hs), p(b["y"]), p(b["ss"]), p(state["nw1"]), np.int32(clsmask)), smem_bytes(nmax))

    def run_full(self, state, inp, b, variant="n64_b2"):
        """route -> gather -> G1 -> G2 -> finalize (production route/finalize kernels)."""
        x = inp[0]
        m = x.shape[0]
        self.sub._launch_route(state, inp, b)
        self.gather(x, b, m)
        self.gemm(1, state, b, m, variant)
        self.gemm(2, state, b, m, variant)
        self.sub._launch_fin(state, inp, b)
        return b["out"]
