"""H93: g17 for both GEMMs (MODE 1/2; ILP 1 = both tiles dequantized, then 8 HGMMA, one commit) and the complete
MoE path (route -> gather -> g17 G1 -> g17 G2 -> finalize) vs production at calibrated T=256/128.
H92: g17 = g16 rebuilt CUTLASS-style: 384 threads (1 producer WG, 2 consumer WGs at setmaxnreg 40/232), CTA tile
256 W rows (each consumer warp dequantizes 2 tiles: one per m64 wgmma of its WG), ring slots compile-time (WS | 16,
XS | WS), one fence/commit/wait per K group for 8 HGMMA. Harness = h90_g16.py.
H90 (copy of c2_gate2.py, H87): g16 vs production G1 on synthetic hot (4 experts x 64 routes: prod 4 passes,
g16 1) and cold (16 x 2) T=256 routings plus calibrated T=256, and ncu per-opcode counts (--ncu).
Stage C gate 2 (H87): G1 of the hot-expert large-N-tile kernel. Family WT's dequant -> wgmma fragment core
(muse_moe_w4a16/dev/wg_tma.py, bit-exact with production) with the H200's bytes-in-flight requirement designed in:
a producer warpgroup (setmaxnreg.dec 40; one thread issues) and two consumer warpgroups (setmaxnreg.inc 232),
a W ring of 16 KiB stages (4 K groups x 8 tiles x 512 B, one cp.async.bulk each) WS deep and a separate X ring of
XS stages (4 TMA boxes of 64 K x NTOK tokens each), full/empty mbarriers per ring. CTA tile = 128 W rows x NTOK.

Checks G1 against WT's gt1 (same expert-sorted, K-permuted intermediate layout) and times G1 vs WT and production
on calibrated T=256/128 routing (cold L2, CUDA graph); TB/s = active experts x G1 bytes / time.
    OKC_WS=decode-h79 tools/h100/run.sh --lock python muse_decode_layer/dev/c2_gate2.py"""
import importlib.util
import statistics
import sys

import numpy as np
import torch

sys.path.insert(0, "muse_decode_layer")


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


G2_SRC = r"""
// ---------------------------------------------------------------- stage C gate 2: warp-specialized G1 (H87)
template <int N> __device__ __forceinline__ void g16_setmaxnreg_dec() { asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" :: "n"(N)); }
template <int N> __device__ __forceinline__ void g16_setmaxnreg_inc() { asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" :: "n"(N)); }

// smem: [X ring XS x (4 * NMAX * 128)] [W ring WS x 16384] [Wfull WS][Wempty WS][Xfull XS][Xempty XS] (8 B each)
template <int NTOK, int NMAX, int WS, int XS, int TPG>
__device__ __forceinline__ void g16_item(const char* __restrict__ wrep, const U4* __restrict__ wsf, float gs,
                                         const void* __restrict__ tmap, int ntiles, int e, int tgi, int col0, int ce,
                                         int row0, const int* __restrict__ lst, u16* __restrict__ inter,
                                         u32 xring, u32 wring, u32 wfull, u32 wempty, u32 xfull, u32 xempty,
                                         u32& gw, u32& gx, bool producer) {
  constexpr int NT = NTOK / 8;
  constexpr int XG = NTOK * 128;            // bytes of one 64-K group of X
  constexpr int XSTG = 4 * NMAX * 128;      // X stage stride
  constexpr int GB = TPG * 512;             // one K group of the CTA's TPG tiles
  constexpr int WSTG = 4 * GB;
  if (producer) {
    if ((threadIdx.x & 127) == 0) {
      const char* wsrc = wrep + ((size_t)e * (ntiles / TPG) + tgi) * (WG_STRIDE * GB);
#pragma unroll 1
      for (int s = 0; s < 16; ++s) {
        const u32 bw = gw % WS, bx = gx % XS;
        mbar_wait(wempty + 8 * bw, ((gw / WS) & 1u) ^ 1u);
        mbar_expect_tx(wfull + 8 * bw, WSTG);
        bulk_load(wring + bw * WSTG, wsrc + s * WSTG, WSTG, wfull + 8 * bw);
        mbar_wait(xempty + 8 * bx, ((gx / XS) & 1u) ^ 1u);
        mbar_expect_tx(xfull + 8 * bx, 4 * XG);
#pragma unroll
        for (int d = 0; d < 4; ++d) tma_load_2d(xring + bx * XSTG + d * XG, tmap, (4 * s + d) * 64, row0, xfull + 8 * bx);
        ++gw; ++gx;
      }
    } else {
      gw += 16; gx += 16;
    }
    return;
  }
  const int ctid = threadIdx.x - 128;        // consumer thread
  const int cw = ctid >> 5;                  // consumer warp = tile within the CTA's TPG tiles
  const int lane = ctid & 31;
  const int g = lane >> 2, t = lane & 3;
  const int ntl = min(NT, (ce - col0 + 7) >> 3);
  const int tile = tgi * TPG + cw;
  const size_t tix = (size_t)e * ntiles + tile;
  const U4* sp = wsf + tix * (8 * 32) + lane;
  float acc[NT * 4];
#pragma unroll
  for (int i = 0; i < NT * 4; ++i) acc[i] = 0.f;
  U4 sc = ld_nc(sp);
  const u32 one = 1u;
  u32 a[2][4][4];                 // double-buffered A fragments: group d's registers stay live until wait_group 1
  u32 pw = 0xffffffffu, px = 0;   // previous stage's ring slots, released after the next stage's first group
#pragma unroll 1
  for (int s = 0; s < 16; ++s) {
    const u32 bw = gw % WS, bx = gx % XS;
    if ((s & 1) == 0 && s > 0) sc = ld_nc(sp + (s >> 1) * 32);
    mbar_wait(wfull + 8 * bw, (gw / WS) & 1u);
    mbar_wait(xfull + 8 * bx, (gx / XS) & 1u);
    const u64 desc0 = desc_sw128(xring + bx * XSTG);
#pragma unroll
    for (int d = 0; d < 4; ++d) {
      const U4 w = lds128(wring + bw * WSTG + d * GB + cw * 512 + lane * 16);
      u32 s_lo, s_hi;
      w_group_scales(sc, (s & 1) * 4 + d, s_lo, s_hi);
      const u32 wv[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const u32 q = wv[j];
        u32 a0 = q & 0x81C081C0u;
        u32 a1 = (q << 3) & 0x81C081C0u;
        u32 a2 = ((q << 6) & 0x01C001C0u) | ((q << 2) & 0x80008000u);
        u32 a3 = ((q >> 3) & 0x01C001C0u) | ((q << 1) & 0x80008000u);
        a[d & 1][j][0] = bmul(a0, s_lo);
        a[d & 1][j][1] = bmul(a1, s_hi);
        a[d & 1][j][2] = bmul(a2, s_lo);
        a[d & 1][j][3] = bmul(a3, s_hi);
      }
      wg_fence();
#pragma unroll
      for (int j = 0; j < 4; ++j)
        Wg<NTOK>::mma(acc, a[d & 1][j][0], a[d & 1][j][1], a[d & 1][j][2], a[d & 1][j][3],
                      desc0 + (u64)((d * XG + 32 * j) >> 4), one);
      wg_commit();
      wg_wait<1>();
      if (d == 0 && pw != 0xffffffffu && lane == 0) {   // the previous stage's last group is complete
        mbar_arrive(wempty + 8 * pw);
        mbar_arrive(xempty + 8 * px);
      }
    }
    pw = bw; px = bx;
    ++gw; ++gx;
  }
  wg_wait<0>();
  if (lane == 0) {
    mbar_arrive(wempty + 8 * pw);
    mbar_arrive(xempty + 8 * px);
  }
  w_epilogue<1, NT>(acc, ntl, col0, ce, row0, lst, tile, gs, g, t, inter, nullptr, nullptr, nullptr);
}

template <int NMAX, int WS, int XS, int PREG, int CREG, int TPG>
__device__ __forceinline__ void gemm_g16(const char* __restrict__ wrep, const U4* __restrict__ wsf,
                                         const float* __restrict__ gsc, const char* __restrict__ tmaps,
                                         const int* __restrict__ cnt, const int* __restrict__ xoff,
                                         const int* __restrict__ list, int M, u16* __restrict__ inter) {
  constexpr int XSTG = 4 * NMAX * 128;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  char* smem = (char*)dsmem;
  const u32 sbase = smem_u32(smem);
  const u32 xring = (sbase + 1023u) & ~1023u;
  const u32 wring = xring + XS * XSTG;
  const u32 wfull = wring + WS * 4 * TPG * 512;
  const u32 wempty = wfull + 8 * WS;
  const u32 xfull = wempty + 8 * WS;
  const u32 xempty = xfull + 8 * XS;
  if (tid == 0) {
    for (int s = 0; s < WS; ++s) { mbar_init(wfull + 8 * s, 1); mbar_init(wempty + 8 * s, TPG); }
    for (int s = 0; s < XS; ++s) { mbar_init(xfull + 8 * s, 1); mbar_init(xempty + 8 * s, TPG); }
    fence_barrier_init();
#pragma unroll
    for (int k = 0; k < 4; ++k) prefetch_tmap(tmaps + 128 * k);
  }
  __syncthreads();
  const bool producer = tid < 128;
  if (producer) g16_setmaxnreg_dec<PREG>(); else g16_setmaxnreg_inc<CREG>();
  const int c = ld_cg(cnt + lane);
  const int cls = (c <= 16) ? 0 : (c <= 32 || NMAX == 32) ? 1 : (c <= 64 || NMAX == 64) ? 2 : 3;
  const int tm = 16 << cls;
  const int xo = ld_cg(xoff + lane);
  int nch, items, pre, total;
  w_item_prefix(c, tm, 512 / TPG, lane, nch, items, pre, total);
  u32 gw = 0, gx = 0;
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
#define G16_CALL(NTK) g16_item<NTK, NMAX, WS, XS, TPG>(wrep, wsf, gsc[e], tmap, 512, e, tgi, col0, ce, row0 + col0, lst, inter, \
                                                  xring, wring, wfull, wempty, xfull, xempty, gw, gx, producer)
    if (clse == 0) G16_CALL(16);
    else if (clse == 1 || NMAX == 32) G16_CALL(32);
    else if (clse == 2 || NMAX == 64) G16_CALL(64);
    else G16_CALL(NMAX < 128 ? 64 : 128);
#undef G16_CALL
  }
}
#define G16_KERNEL(NMAX, WS, XS, MINB, PREG, CREG, TPG) \
  extern "C" __global__ void __launch_bounds__(128 + 32 * TPG, MINB) g16_n##NMAX##_w##WS##_x##XS##_b##MINB##_t##TPG( \
      const char* __restrict__ wrep, const U4* __restrict__ wsf, const float* __restrict__ gsc, \
      const char* __restrict__ tmaps, const int* __restrict__ cnt, const int* __restrict__ xoff, \
      const int* __restrict__ list, int M, u16* __restrict__ inter) { \
    gemm_g16<NMAX, WS, XS, PREG, CREG, TPG>(wrep, wsf, gsc, tmaps, cnt, xoff, list, M, inter); }
G16_KERNEL(64, 8, 3, 1, 40, 232, 8)
G16_KERNEL(32, 4, 2, 2, 24, 104, 8)
G16_KERNEL(64, 4, 3, 1, 24, 120, 16)
G16_KERNEL(32, 5, 3, 1, 24, 120, 16)
G16_KERNEL(128, 3, 2, 1, 24, 120, 16)

// ---------------------------------------------------------------- H92: g17 (2 consumer WGs x 128 rows, 384 threads)
// Stage = GPS K groups (GPS x 8 KiB of W for the CTA's 16 tiles, GPS TMA boxes of X); W ring WS deep, X ring XS deep.
template <int NTOK, int NMAX, int WS, int XS, int GPS>
__device__ __forceinline__ void g17_prod(const char* __restrict__ wrep, const void* __restrict__ tmap, int ntiles,
                                         int e, int tgi, int row0, u32 xring, u32 wring, u32 wfull, u32 wempty,
                                         u32 xfull, u32 xempty, u32& gw, u32& gx) {
  constexpr int TPG = 16, NS = 64 / GPS;
  constexpr int XG = NTOK * 128, XSTG = GPS * NMAX * 128, GB = TPG * 512, WSTG = GPS * GB;
  if ((threadIdx.x & 127) == 0) {
    const char* wsrc = wrep + ((size_t)e * (ntiles / TPG) + tgi) * (WG_STRIDE * GB);
#pragma unroll 1
    for (int s = 0; s < NS; ++s) {
      const u32 bw = gw % WS, bx = gx % XS;
      mbar_wait(wempty + 8 * bw, ((gw / WS) & 1u) ^ 1u);
      mbar_expect_tx(wfull + 8 * bw, WSTG);
      bulk_load(wring + bw * WSTG, wsrc + s * WSTG, WSTG, wfull + 8 * bw);
      mbar_wait(xempty + 8 * bx, ((gx / XS) & 1u) ^ 1u);
      mbar_expect_tx(xfull + 8 * bx, GPS * XG);
#pragma unroll
      for (int d = 0; d < GPS; ++d) tma_load_2d(xring + bx * XSTG + d * XG, tmap, (GPS * s + d) * 64, row0, xfull + 8 * bx);
      ++gw; ++gx;
    }
  } else {
    gw += NS; gx += NS;
  }
}

__device__ __forceinline__ void g17_deq(u32 (&a)[4][4], const U4& w, u32 s_lo, u32 s_hi) {
  const u32 v[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const u32 q = v[j];
    a[j][0] = bmul(q & 0x81C081C0u, s_lo);
    a[j][1] = bmul((q << 3) & 0x81C081C0u, s_hi);
    a[j][2] = bmul(((q << 6) & 0x01C001C0u) | ((q << 2) & 0x80008000u), s_lo);
    a[j][3] = bmul(((q >> 3) & 0x01C001C0u) | ((q << 1) & 0x80008000u), s_hi);
  }
}

template <int MODE, int ILP, int NTOK, int NMAX, int WS, int XS, int GPS>
__device__ __forceinline__ void g17_cons(const U4* __restrict__ wsf, float gs, int ntiles, int e, int tgi, int col0,
                                         int ce, int row0, const int* __restrict__ lst, u16* __restrict__ inter,
                                         float* __restrict__ yout, float* __restrict__ ss, const float* __restrict__ nw1,
                                         u32 xring, u32 wring, u32 wfull, u32 wempty, u32 xfull, u32 xempty,
                                         u32& gw, u32& gx) {
  constexpr int TPG = 16, NS = 64 / GPS, NT = NTOK / 8;
  constexpr int XG = NTOK * 128, XSTG = GPS * NMAX * 128, GB = TPG * 512, WSTG = GPS * GB;
  const int ctid = threadIdx.x - 128;
  const int cw = ctid >> 5;                  // consumer warp 0..7
  const int lane = ctid & 31;
  const int g = lane >> 2, t = lane & 3;
  const int ntl = min(NT, (ce - col0 + 7) >> 3);
  const int tA = 4 * (cw >> 2) + (cw & 3);   // WG w: m64 tile A = tiles 4w..4w+3, m64 tile B = tiles 8+4w..
  const int tB = tA + 8;
  const U4* spA = wsf + ((size_t)e * ntiles + tgi * TPG + tA) * (8 * 32) + lane;
  const U4* spB = spA + 8 * (8 * 32);
  float accA[NT * 4], accB[NT * 4];
#pragma unroll
  for (int i = 0; i < NT * 4; ++i) { accA[i] = 0.f; accB[i] = 0.f; }
  U4 scA = ld_nc(spA), scB = ld_nc(spB);
  U4 scAn = ld_nc(spA + 32), scBn = ld_nc(spB + 32);
  const u32 one = 1u;
  const u32 gw0 = gw, gx0 = gx;
  const u32 wA_off = wring + tA * 512 + lane * 16, wB_off = wring + tB * 512 + lane * 16;
#pragma unroll 1
  for (int s = 0; s < NS; ++s) {
    const u32 bw = (gw0 + s) % WS, bx = (gx0 + s) % XS;
    const int g0 = s * GPS;
    if ((g0 & 7) == 0 && s > 0) {
      scA = scAn; scB = scBn;
      if ((g0 >> 3) + 1 < 8) { scAn = ld_nc(spA + ((g0 >> 3) + 1) * 32); scBn = ld_nc(spB + ((g0 >> 3) + 1) * 32); }
    }
    mbar_wait(wfull + 8 * bw, ((gw0 + s) / WS) & 1u);
    mbar_wait(xfull + 8 * bx, ((gx0 + s) / XS) & 1u);
    const u64 desc0 = desc_sw128(xring + bx * XSTG);
    const u32 wsl = bw * WSTG;
#pragma unroll
    for (int d = 0; d < GPS; ++d) {
      const U4 wa = lds128(wA_off + wsl + d * GB);
      const U4 wb = lds128(wB_off + wsl + d * GB);
      const int gi = (g0 + d) & 7;
      u32 sa_lo, sa_hi, sb_lo, sb_hi;
      w_group_scales(scA, gi, sa_lo, sa_hi);
      w_group_scales(scB, gi, sb_lo, sb_hi);
      u32 aa[4][4], ab[4][4];
      if (ILP) {
        g17_deq(aa, wa, sa_lo, sa_hi);
        g17_deq(ab, wb, sb_lo, sb_hi);
        wg_wait<0>();   // the previous group is done
        if (d == 0 && s > 0 && lane == 0) {
          mbar_arrive(wempty + 8 * ((gw0 + s - 1) % WS));
          mbar_arrive(xempty + 8 * ((gx0 + s - 1) % XS));
        }
        wg_fence();
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const u64 dj = desc0 + (u64)((d * XG + 32 * j) >> 4);
          Wg<NTOK>::mma(accA, aa[j][0], aa[j][1], aa[j][2], aa[j][3], dj, one);
          Wg<NTOK>::mma(accB, ab[j][0], ab[j][1], ab[j][2], ab[j][3], dj, one);
        }
      } else {
      wg_wait<1>();   // A of the previous group done (pending: B of the previous group)
      g17_deq(aa, wa, sa_lo, sa_hi);
      wg_fence();
#pragma unroll
      for (int j = 0; j < 4; ++j)
        Wg<NTOK>::mma(accA, aa[j][0], aa[j][1], aa[j][2], aa[j][3], desc0 + (u64)((d * XG + 32 * j) >> 4), one);
      wg_commit();
      wg_wait<1>();   // the previous group is fully done
      if (d == 0 && s > 0 && lane == 0) {   // the previous stage is fully consumed
        mbar_arrive(wempty + 8 * ((gw0 + s - 1) % WS));
        mbar_arrive(xempty + 8 * ((gx0 + s - 1) % XS));
      }
      g17_deq(ab, wb, sb_lo, sb_hi);
      wg_fence();
#pragma unroll
      for (int j = 0; j < 4; ++j)
        Wg<NTOK>::mma(accB, ab[j][0], ab[j][1], ab[j][2], ab[j][3], desc0 + (u64)((d * XG + 32 * j) >> 4), one);
      }
      wg_commit();
    }
  }
  wg_wait<0>();
  if (lane == 0) {
    mbar_arrive(wempty + 8 * ((gw0 + NS - 1) % WS));
    mbar_arrive(xempty + 8 * ((gx0 + NS - 1) % XS));
  }
  gw = gw0 + NS; gx = gx0 + NS;
  w_epilogue<MODE, NT>(accA, ntl, col0, ce, row0, lst, tgi * TPG + tA, gs, g, t, inter, yout, ss, nw1);
  w_epilogue<MODE, NT>(accB, ntl, col0, ce, row0, lst, tgi * TPG + tB, gs, g, t, inter, yout, ss, nw1);
}

template <int MODE, int ILP, int NMAX, int WS, int XS, int GPS>
__device__ __forceinline__ void gemm_g17(const char* __restrict__ wrep, const U4* __restrict__ wsf,
                                         const float* __restrict__ gsc, const char* __restrict__ tmaps,
                                         const int* __restrict__ cnt, const int* __restrict__ xoff,
                                         const int* __restrict__ list, int M, u16* __restrict__ inter, int ntiles,
                                         float* __restrict__ yout, float* __restrict__ ss, const float* __restrict__ nw1) {
  constexpr int TPG = 16;
  constexpr int XSTG = GPS * NMAX * 128;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  char* smem = (char*)dsmem;
  const u32 sbase = smem_u32(smem);
  const u32 xring = (sbase + 1023u) & ~1023u;
  const u32 wring = xring + XS * XSTG;
  const u32 wfull = wring + WS * GPS * TPG * 512;
  const u32 wempty = wfull + 8 * WS;
  const u32 xfull = wempty + 8 * WS;
  const u32 xempty = xfull + 8 * XS;
  if (tid == 0) {
    for (int s = 0; s < WS; ++s) { mbar_init(wfull + 8 * s, 1); mbar_init(wempty + 8 * s, 8); }
    for (int s = 0; s < XS; ++s) { mbar_init(xfull + 8 * s, 1); mbar_init(xempty + 8 * s, 8); }
    fence_barrier_init();
#pragma unroll
    for (int k = 0; k < 4; ++k) prefetch_tmap(tmaps + 128 * k);
  }
  __syncthreads();
  const int c = ld_cg(cnt + lane);
  const int cls = (c <= 16) ? 0 : (c <= 32 || NMAX == 32) ? 1 : (c <= 64 || NMAX == 64) ? 2 : 3;
  const int tm = 16 << cls;
  const int xo = ld_cg(xoff + lane);
  int nch, items, pre, total;
  w_item_prefix(c, tm, ntiles / TPG, lane, nch, items, pre, total);
  u32 gw = 0, gx = 0;
#define G17_ITEM \
    const int e = __popc(__ballot_sync(FULL, pre <= item)); \
    const int local = item - __shfl_sync(FULL, pre - items, e); \
    const int ne = __shfl_sync(FULL, nch, e); \
    const int ce = __shfl_sync(FULL, c, e); \
    const int tme = __shfl_sync(FULL, tm, e); \
    const int clse = __shfl_sync(FULL, cls, e); \
    const int row0 = __shfl_sync(FULL, xo, e) + (local - (local / ne) * ne) * tme; \
    const int tgi = local / ne; \
    const int col0 = (local - tgi * ne) * tme;
  if (tid < 128) {
    g16_setmaxnreg_dec<56>();
    for (int item = blockIdx.x; item < total; item += gridDim.x) {
      G17_ITEM
      const void* tmap = tmaps + 128 * clse;
      if (clse == 0) g17_prod<16, NMAX, WS, XS, GPS>(wrep, tmap, ntiles, e, tgi, row0, xring, wring, wfull, wempty, xfull, xempty, gw, gx);
      else if (clse == 1 || NMAX == 32) g17_prod<32, NMAX, WS, XS, GPS>(wrep, tmap, ntiles, e, tgi, row0, xring, wring, wfull, wempty, xfull, xempty, gw, gx);
      else g17_prod<64, NMAX, WS, XS, GPS>(wrep, tmap, ntiles, e, tgi, row0, xring, wring, wfull, wempty, xfull, xempty, gw, gx);
    }
    return;
  }
  g16_setmaxnreg_inc<224>();
  for (int item = blockIdx.x; item < total; item += gridDim.x) {
    G17_ITEM
    const int* lst = list + (size_t)e * M;
    if (clse == 0) g17_cons<MODE, ILP, 16, NMAX, WS, XS, GPS>(wsf, gsc[e], ntiles, e, tgi, col0, ce, row0, lst, inter, yout, ss, nw1, xring, wring, wfull, wempty, xfull, xempty, gw, gx);
    else if (clse == 1 || NMAX == 32) g17_cons<MODE, ILP, 32, NMAX, WS, XS, GPS>(wsf, gsc[e], ntiles, e, tgi, col0, ce, row0, lst, inter, yout, ss, nw1, xring, wring, wfull, wempty, xfull, xempty, gw, gx);
    else g17_cons<MODE, ILP, 64, NMAX, WS, XS, GPS>(wsf, gsc[e], ntiles, e, tgi, col0, ce, row0, lst, inter, yout, ss, nw1, xring, wring, wfull, wempty, xfull, xempty, gw, gx);
  }
#undef G17_ITEM
}
#define G17_KERNEL(MODE, ILP, NMAX, WS, XS, GPS) \
  extern "C" __global__ void __launch_bounds__(384, 1) g17m##MODE##_i##ILP##_n##NMAX##_w##WS##_x##XS##_g##GPS( \
      const char* __restrict__ wrep, const U4* __restrict__ wsf, const float* __restrict__ gsc, \
      const char* __restrict__ tmaps, const int* __restrict__ cnt, const int* __restrict__ xoff, \
      const int* __restrict__ list, int M, u16* __restrict__ inter, int ntiles, float* __restrict__ yout, \
      float* __restrict__ ss, const float* __restrict__ nw1) { \
    gemm_g17<MODE, ILP, NMAX, WS, XS, GPS>(wrep, wsf, gsc, tmaps, cnt, xoff, list, M, inter, ntiles, yout, ss, nw1); }
#define G17_BOTH(ILP, NMAX, WS, XS, GPS) G17_KERNEL(1, ILP, NMAX, WS, XS, GPS) G17_KERNEL(2, ILP, NMAX, WS, XS, GPS)
G17_BOTH(0, 64, 4, 4, 2)
G17_BOTH(1, 64, 4, 4, 2)
G17_BOTH(1, 64, 2, 2, 4)
G17_BOTH(0, 64, 8, 4, 2)

// ---------------------------------------------------------------- g18: 4 consumer WGs x 64 rows (one tile per warp), 640 threads
template <int MODE, int NTOK, int NMAX, int WS, int XS, int GPS>
__device__ __forceinline__ void g18_cons(const U4* __restrict__ wsf, float gs, int ntiles, int e, int tgi, int col0,
                                         int ce, int row0, const int* __restrict__ lst, u16* __restrict__ inter,
                                         float* __restrict__ yout, float* __restrict__ ss, const float* __restrict__ nw1,
                                         u32 xring, u32 wring, u32 wfull, u32 wempty, u32 xfull, u32 xempty,
                                         u32& gw, u32& gx) {
  constexpr int TPG = 16, NS = 64 / GPS, NT = NTOK / 8;
  constexpr int XG = NTOK * 128, XSTG = GPS * NMAX * 128, GB = TPG * 512, WSTG = GPS * GB;
  const int ctid = threadIdx.x - 128;
  const int tA = ctid >> 5;                  // consumer warp = tile 0..15 (WG w holds tiles 4w..4w+3)
  const int lane = ctid & 31;
  const int g = lane >> 2, t = lane & 3;
  const int ntl = min(NT, (ce - col0 + 7) >> 3);
  const U4* spA = wsf + ((size_t)e * ntiles + tgi * TPG + tA) * (8 * 32) + lane;
  float accA[NT * 4];
#pragma unroll
  for (int i = 0; i < NT * 4; ++i) accA[i] = 0.f;
  U4 scA = ld_nc(spA), scAn = ld_nc(spA + 32);
  const u32 one = 1u;
  const u32 gw0 = gw, gx0 = gx;
  const u32 wA_off = wring + tA * 512 + lane * 16;
#pragma unroll 1
  for (int s = 0; s < NS; ++s) {
    const u32 bw = (gw0 + s) % WS, bx = (gx0 + s) % XS;
    const int g0 = s * GPS;
    if ((g0 & 7) == 0 && s > 0) {
      scA = scAn;
      if ((g0 >> 3) + 1 < 8) scAn = ld_nc(spA + ((g0 >> 3) + 1) * 32);
    }
    mbar_wait(wfull + 8 * bw, ((gw0 + s) / WS) & 1u);
    mbar_wait(xfull + 8 * bx, ((gx0 + s) / XS) & 1u);
    const u64 desc0 = desc_sw128(xring + bx * XSTG);
    const u32 wsl = bw * WSTG;
#pragma unroll
    for (int d = 0; d < GPS; ++d) {
      const U4 wa = lds128(wA_off + wsl + d * GB);
      u32 sa_lo, sa_hi;
      w_group_scales(scA, (g0 + d) & 7, sa_lo, sa_hi);
      u32 aa[4][4];
      g17_deq(aa, wa, sa_lo, sa_hi);
      wg_fence();
#pragma unroll
      for (int j = 0; j < 4; ++j)
        Wg<NTOK>::mma(accA, aa[j][0], aa[j][1], aa[j][2], aa[j][3], desc0 + (u64)((d * XG + 32 * j) >> 4), one);
      wg_commit();
      wg_wait<1>();   // the previous group is done
      if (d == 0 && s > 0 && lane == 0) {
        mbar_arrive(wempty + 8 * ((gw0 + s - 1) % WS));
        mbar_arrive(xempty + 8 * ((gx0 + s - 1) % XS));
      }
    }
  }
  wg_wait<0>();
  if (lane == 0) {
    mbar_arrive(wempty + 8 * ((gw0 + NS - 1) % WS));
    mbar_arrive(xempty + 8 * ((gx0 + NS - 1) % XS));
  }
  gw = gw0 + NS; gx = gx0 + NS;
  w_epilogue<MODE, NT>(accA, ntl, col0, ce, row0, lst, tgi * TPG + tA, gs, g, t, inter, yout, ss, nw1);
}

template <int MODE, int NMAX, int WS, int XS, int GPS>
__device__ __forceinline__ void gemm_g18(const char* __restrict__ wrep, const U4* __restrict__ wsf,
                                         const float* __restrict__ gsc, const char* __restrict__ tmaps,
                                         const int* __restrict__ cnt, const int* __restrict__ xoff,
                                         const int* __restrict__ list, int M, u16* __restrict__ inter, int ntiles,
                                         float* __restrict__ yout, float* __restrict__ ss, const float* __restrict__ nw1) {
  constexpr int TPG = 16;
  constexpr int XSTG = GPS * NMAX * 128;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  char* smem = (char*)dsmem;
  const u32 sbase = smem_u32(smem);
  const u32 xring = (sbase + 1023u) & ~1023u;
  const u32 wring = xring + XS * XSTG;
  const u32 wfull = wring + WS * GPS * TPG * 512;
  const u32 wempty = wfull + 8 * WS;
  const u32 xfull = wempty + 8 * WS;
  const u32 xempty = xfull + 8 * XS;
  if (tid == 0) {
    for (int s = 0; s < WS; ++s) { mbar_init(wfull + 8 * s, 1); mbar_init(wempty + 8 * s, 16); }
    for (int s = 0; s < XS; ++s) { mbar_init(xfull + 8 * s, 1); mbar_init(xempty + 8 * s, 16); }
    fence_barrier_init();
#pragma unroll
    for (int k = 0; k < 4; ++k) prefetch_tmap(tmaps + 128 * k);
  }
  __syncthreads();
  const int c = ld_cg(cnt + lane);
  const int cls = (c <= 16) ? 0 : (c <= 32 || NMAX == 32) ? 1 : (c <= 64 || NMAX == 64) ? 2 : 3;
  const int tm = 16 << cls;
  const int xo = ld_cg(xoff + lane);
  int nch, items, pre, total;
  w_item_prefix(c, tm, ntiles / TPG, lane, nch, items, pre, total);
  u32 gw = 0, gx = 0;
#define G18_ITEM \
    const int e = __popc(__ballot_sync(FULL, pre <= item)); \
    const int local = item - __shfl_sync(FULL, pre - items, e); \
    const int ne = __shfl_sync(FULL, nch, e); \
    const int ce = __shfl_sync(FULL, c, e); \
    const int tme = __shfl_sync(FULL, tm, e); \
    const int clse = __shfl_sync(FULL, cls, e); \
    const int row0 = __shfl_sync(FULL, xo, e) + (local - (local / ne) * ne) * tme; \
    const int tgi = local / ne; \
    const int col0 = (local - tgi * ne) * tme;
  if (tid < 128) {
    g16_setmaxnreg_dec<24>();
    for (int item = blockIdx.x; item < total; item += gridDim.x) {
      G18_ITEM
      const void* tmap = tmaps + 128 * clse;
      if (clse == 0) g17_prod<16, NMAX, WS, XS, GPS>(wrep, tmap, ntiles, e, tgi, row0, xring, wring, wfull, wempty, xfull, xempty, gw, gx);
      else if (clse == 1 || NMAX == 32) g17_prod<32, NMAX, WS, XS, GPS>(wrep, tmap, ntiles, e, tgi, row0, xring, wring, wfull, wempty, xfull, xempty, gw, gx);
      else g17_prod<64, NMAX, WS, XS, GPS>(wrep, tmap, ntiles, e, tgi, row0, xring, wring, wfull, wempty, xfull, xempty, gw, gx);
    }
    return;
  }
  g16_setmaxnreg_inc<120>();
  for (int item = blockIdx.x; item < total; item += gridDim.x) {
    G18_ITEM
    const int* lst = list + (size_t)e * M;
    if (clse == 0) g18_cons<MODE, 16, NMAX, WS, XS, GPS>(wsf, gsc[e], ntiles, e, tgi, col0, ce, row0, lst, inter, yout, ss, nw1, xring, wring, wfull, wempty, xfull, xempty, gw, gx);
    else if (clse == 1 || NMAX == 32) g18_cons<MODE, 32, NMAX, WS, XS, GPS>(wsf, gsc[e], ntiles, e, tgi, col0, ce, row0, lst, inter, yout, ss, nw1, xring, wring, wfull, wempty, xfull, xempty, gw, gx);
    else g18_cons<MODE, 64, NMAX, WS, XS, GPS>(wsf, gsc[e], ntiles, e, tgi, col0, ce, row0, lst, inter, yout, ss, nw1, xring, wring, wfull, wempty, xfull, xempty, gw, gx);
  }
#undef G18_ITEM
}
#define G18_KERNEL(MODE, NMAX, WS, XS, GPS) \
  extern "C" __global__ void __launch_bounds__(640, 1) g18m##MODE##_n##NMAX##_w##WS##_x##XS##_g##GPS( \
      const char* __restrict__ wrep, const U4* __restrict__ wsf, const float* __restrict__ gsc, \
      const char* __restrict__ tmaps, const int* __restrict__ cnt, const int* __restrict__ xoff, \
      const int* __restrict__ list, int M, u16* __restrict__ inter, int ntiles, float* __restrict__ yout, \
      float* __restrict__ ss, const float* __restrict__ nw1) { \
    gemm_g18<MODE, NMAX, WS, XS, GPS>(wrep, wsf, gsc, tmaps, cnt, xoff, list, M, inter, ntiles, yout, ss, nw1); }
G18_KERNEL(1, 64, 4, 4, 2) G18_KERNEL(2, 64, 4, 4, 2)
G18_KERNEL(1, 64, 6, 4, 2) G18_KERNEL(2, 64, 6, 4, 2)
"""
# g17 variants: (ILP, NMAX, WS, XS, GPS)
G17S = [(1, 64, 4, 4, 2), (-1, 64, 4, 4, 2), (-1, 64, 6, 4, 2)]   # ILP -1 = g18 (4 consumer WGs)


def g17_smem(ilp, nmax, ws, xs, gps):
    return 1024 + xs * gps * nmax * 128 + ws * gps * 16 * 512 + 16 * (ws + xs)


def repack16(words, wg):
    """Production words [32, ntiles, 64, 32, 4] -> [32, ntiles/16, WG_STRIDE, 16, 32, 4]: 8 KiB per 16-tile K group."""
    n_e, ntiles = words.shape[0], words.shape[1]
    r = words.view(n_e, ntiles // 16, 16, 64, 32, 4).permute(0, 1, 3, 2, 4, 5)
    out = torch.zeros((n_e, ntiles // 16, wg.WG_STRIDE, 16, 32, 4), dtype=words.dtype, device=words.device)
    out[:, :, :64] = r
    return out


def main():
    ref = load("muse_decode_layer/reference.py", "reference")
    sub = load("muse_decode_layer/dev/h79_wip.py", "submission")
    wg = load("muse_moe_w4a16/dev/wg_tma.py", "wg_tma")
    import cupy as cp
    sub.BENCH_H79 = sub.BENCH_D19 = sub.BENCH_H80V = sub.BENCH_H84 = sub.BENCH_C2 = False
    sub.CALIB_ROUTING = False
    weights = ref.generate_weights(ref.WEIGHTS_SEED)
    state = sub.prepare(weights)
    mw = state["mw"]
    if "typedef unsigned long long u64;" not in sub.CUDA_SRC:
        sub.CUDA_SRC = "typedef unsigned long long u64;\n" + sub.CUDA_SRC
    wk = wg.WtKernels(sub, mw)
    src = wk.src + G2_SRC.replace("WG_STRIDE", str(wg.WG_STRIDE))
    mod = cp.RawModule(code=src, options=("--std=c++17", "-arch=sm_90a"))
    fns = {}
    for v in G17S:
        for mode in (1, 2):
            fn = mod.get_function(("g18m%d_n%d_w%d_x%d_g%d" % ((mode,) + v[1:])) if v[0] < 0 else
                                  ("g17m%d_i%d_n%d_w%d_x%d_g%d" % ((mode,) + v)))
            fn.max_dynamic_shared_size_bytes = g17_smem(*v)
            fns[(mode,) + v] = fn
        a = fns[(1,) + v].attributes
        print(f"g17 {v}: regs {a['num_regs']} local {a['local_size_bytes']} smem {g17_smem(*v)}", flush=True)
    sms = torch.cuda.get_device_properties(0).multi_processor_count
    w13r16, w2r16 = repack16(mw["w13q"], wg), repack16(mw["w2q"], wg)
    dev = "cuda"
    flush = torch.empty(512 << 20, dtype=torch.uint8, device=dev)
    p = lambda t: np.uint64(t.data_ptr())  # noqa: E731

    def calib(batch, q_len, seed):
        gen = torch.Generator(device=dev).manual_seed(7800 + seed)
        data = sub._gen_layer_data(batch, q_len, True, gen, dev)
        stream = sub._calib_stream(batch, q_len, gen, dev)
        data["stream"] = stream
        data["attn_input"] = (stream * torch.rsqrt(stream.pow(2).mean(-1, keepdim=True) + sub.RMS_EPS)).to(torch.bfloat16)
        ids = sub.kernel_fn(data, state)[2].to(torch.int32).contiguous()
        pairs = torch.bincount((ids.long() // 32).flatten(), minlength=8)
        start = 32 * int(pairs.argmax())
        return ids, torch.tensor([start], dtype=torch.int32, device=dev), sub._route_stats(ids, start)

    def graph(fn):
        st_ = torch.cuda.Stream()
        st_.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(st_):
            fn(); fn()
        torch.cuda.current_stream().wait_stream(st_)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            fn()
        return g

    def timed(g, reps=15):
        ts = []
        for _ in range(reps):
            flush.zero_()
            a_, b_ = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a_.record(); g.replay(); b_.record()
            torch.cuda.synchronize()
            ts.append(1000 * a_.elapsed_time(b_))
        return statistics.median(ts)

    empty = timed(graph(lambda: torch.cuda._sleep(0)))
    nonlocal_ = [64 + 9 * j for j in range(8)]
    hot = torch.tensor([[t % 4] + nonlocal_[:7] for t in range(256)], dtype=torch.int32, device=dev)
    z = torch.zeros((1,), dtype=torch.int32, device=dev)
    for name, T, batch, q_len, seed in (("cal", 256, 32, 8, 1), ("cal", 256, 32, 8, 0), ("cal", 128, 16, 8, 1),
                                        ("cal", 128, 16, 8, 0), ("hot", 256, 0, 0, 0)):
        if name == "hot":
            ids, start, st = hot, z, sub._route_stats(hot, z)
        else:
            ids, start, st = calib(batch, q_len, seed)
        m = ids.shape[0]
        x = torch.randn((m, 4096), device=dev)
        x = (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-5)).to(torch.bfloat16)
        w = torch.rand((m, 8), device=dev) + 0.1
        w = (w / w.sum(-1, keepdim=True)).float().contiguous()
        inp = (x, ids, w, start)
        prod = dict(sub.HARD["mw_plans"][T], pdl=False)

        def run_prod():
            bp = sub._cuda_moe_route(x, ids, w, start, prod, state)
            return sub._cuda_moe(x, w, ids, start, bp, prod, state)
        out_p = run_prod().clone()
        b = sub._alloc(m, dev, 32 * 64)

        def run_g17(v):
            sub._launch_route(mw, inp, b)
            wk.gather(x, b, m)
            for mode, wr, sf, gs, tm, nt in ((1, w13r16, mw["w13s"], mw["g13"], wk.tmap_x, 512),
                                            (2, w2r16, mw["w2s"], mw["g2"], wk.tmap_h, 256)):
                args = (p(wr), p(sf), p(gs), p(tm), p(b["cnt"]), p(wk.xoff), p(b["lst"]), np.int32(m), p(wk.hs),
                        np.int32(nt), p(b["y"]), p(b["ss"]), p(mw["nw1"]))
                with cp.cuda.ExternalStream(torch.cuda.current_stream().cuda_stream):
                    fns[(mode,) + v]((sms,), (640 if v[0] < 0 else 384,), args, shared_mem=g17_smem(*v))
            sub._launch_fin(mw, inp, b)
            return b["out"]
        cells = []
        u_p = timed(graph(run_prod)) - empty
        u_wt = timed(graph(lambda: wk.run_full(mw, inp, b, "n32_b3"))) - empty
        err_wt = sub._rel(wk.run_full(mw, inp, b, "n32_b3"), out_p)
        for v in G17S:
            out = run_g17(v)
            torch.cuda.synchronize()
            err = sub._rel(out, out_p)
            u = timed(graph(lambda v=v: run_g17(v))) - empty
            cells.append(f"g17 i{v[0]} w{v[2]} x{v[3]} g{v[4]}: {u:.1f}us ({100 * (u / u_p - 1):+.1f}%) err {err:.1e}")
        print(f"{name} T{T} seed{seed} act {st['active']} max {st['max']} routes {st['routes']} | MoE prod {u_p:.1f}us "
              f"| WT {u_wt:.1f}us err {err_wt:.1e} | " + " | ".join(cells), flush=True)


METRICS = ["gpu__time_duration.sum", "sm__inst_executed.sum", "smsp__issue_active.avg.pct_of_peak_sustained_active",
           "sm__inst_executed_pipe_alu.sum", "sm__inst_executed_pipe_fma.sum", "sm__inst_executed_pipe_lsu.sum",
           "sm__inst_executed_pipe_uniform.sum", "sm__inst_executed_pipe_tensor_op_hmma.sum",
           "sm__inst_executed_pipe_tensor_op_gmma.sum", "sm__pipe_alu_cycles_active.avg.pct_of_peak_sustained_active",
           "sm__pipe_fmaheavy_cycles_active.avg.pct_of_peak_sustained_active",
           "sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active",
           "sm__warps_active.avg.pct_of_peak_sustained_active", "dram__bytes_read.sum", "lts__t_bytes.sum",
           "smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio",
           "smsp__average_warps_issue_stalled_math_pipe_throttle_per_issue_active.ratio",
           "smsp__average_warps_issue_stalled_wait_per_issue_active.ratio",
           "smsp__average_warps_issue_stalled_barrier_per_issue_active.ratio",
           "smsp__average_warps_issue_stalled_gmma_per_issue_active.ratio",
           "smsp__average_warps_issue_stalled_short_scoreboard_per_issue_active.ratio",
           "smsp__average_warps_issue_stalled_dispatch_stall_per_issue_active.ratio",
           "smsp__average_warps_issue_stalled_not_selected_per_issue_active.ratio",
           "smsp__average_warps_issue_stalled_sleeping_per_issue_active.ratio",
           "smsp__average_warps_issue_stalled_branch_resolving_per_issue_active.ratio",
           "smsp__average_warps_issue_stalled_no_instruction_per_issue_active.ratio",
           "sass__inst_executed_per_opcode"]


def ncu_parent():
    import csv
    import io
    import subprocess
    from pathlib import Path
    out = Path("h100_out/h92")
    out.mkdir(parents=True, exist_ok=True)
    for case in ("hot", "cal"):
        log = out / f"ncu_{case}.csv"
        cmd = ["/usr/local/cuda/bin/ncu", "--profile-from-start", "off", "--target-processes", "all",
               "--kernel-name", "regex:gb1_|g16_n64_w4_x3_b1_t16|g17_", "--cache-control", "all",
               "--metrics", ",".join(METRICS), "--print-metric-instances", "values", "--csv", "--page", "raw",
               "--log-file", str(log), sys.executable, __file__, "--child", case]
        run = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, check=False)
        print(run.stdout[-600:])
        lines = [ln for ln in log.read_text().splitlines() if ln.startswith('"')]
        rows = list(csv.reader(io.StringIO("\n".join(lines))))
        header, units, data = rows[0], rows[1], rows[2:]
        k = header.index("Kernel Name")
        print(f"[{case}] {'metric':64s} " + " ".join(f"{r[k][:22]:>22s}" for r in data))
        for mname in METRICS:
            if mname in header:
                i = header.index(mname)
                if mname == "sass__inst_executed_per_opcode":
                    for r in data:
                        print(f"[{case}] opcodes {r[k][:22]}: {r[i][:3000]}")
                else:
                    print(f"[{case}] {mname[:64]:64s} " + " ".join(f"{r[i][:22]:>22s}" for r in data) + f" [{units[i]}]")


if __name__ == "__main__":
    main()
