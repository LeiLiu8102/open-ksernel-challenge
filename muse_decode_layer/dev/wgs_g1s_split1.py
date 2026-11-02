"""FROZEN (W02 negative result): SPLIT=1 build of wgs_g1s.py = cost-table stream-K over all CTAs with split-unit fixups (every CTA
holds one trailing and one leading partial unit). Kept for the record; the live code is dev/wgs_g1s.py (SPLIT 0/2).
"""
"""W02: WGS G1 with stream-K over 16-stage units, split-unit fp32 fixups and the x write inside the kernel.

Builds on W01 (dev/wgs_g1.py: device preamble, W repack, harness pieces). New here:
- Job table (expert chunks of <= 64 tokens) and a per-stage cost table c(N) + per-unit overhead U; CTA c owns the cost
  interval [TOT*c/G, TOT*(c+1)/G) mapped back to global stages g = job*512 + unit*16 + stage (every G1 job has 32 units x 16
  stages). All tables are built once per CTA by warp 0 into shared memory (job table, cost prefix, G+1 cut positions P[b],
  the CTA's segment list, the CTA's x rows).
- A CTA runs its trailing partial unit FIRST, then its leading partial unit, then whole units. A partial segment never
  waits except the finisher (the share holding stage 15), which waits for the other shares' fp32 reds (red.global.add into
  fix[slot][WG][n-tile][thread], then red.release.gpu.add of the stage count). Slot = first cut inside the unit. The
  finisher zeroes what it reads, so the buffers are self-cleaning.
- x rows (gather + K-permute into the stage layout) are written by the 512 consumer threads at kernel start while the W
  producer already streams; per-job counters xready[gen][job] (red.release) gate the x producer (ld.acquire spin).
  Counters are double-buffered by a launch parity read from an exit counter that wraps at 2G (each CTA zeroes the other parity).
- SPLIT=0 builds the same kernel with W01's static round-robin whole units (A/B of the scheduling alone).
- Optional per-CTA stats (globaltimer start/end, stages, units) for the balance evidence.

    OKC_WS=decode-wgs-w02 tools/h100/run.sh --lock python muse_decode_layer/dev/wgs_g1s.py
"""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, "muse_decode_layer/dev")
import wgs_common as C  # noqa: E402
import wgs_g1 as W1  # noqa: E402

GMAX = 160
PRE = W1.SRC.split("// ---------------------------------------------------------------- job tables")[0]

BODY = r"""
struct I2 { int x, y; };
struct F4 { float x, y, z, w; };
__device__ __forceinline__ I2 make_i2(int a, int b) { I2 r; r.x = a; r.y = b; return r; }
#ifndef SPLIT
#define SPLIT 1
#endif
#ifndef SMAXS
#define SMAXS 4
#endif
#ifndef SNAP
#define SNAP 0
#endif
#ifndef L2PF
#define L2PF 0
#endif
#ifndef UOVH
#define UOVH 100
#endif
#define GMAXI 160
#define BAR_OFF (3 * W_STAGE + 3 * X_STAGE)
#ifndef COSTS
#define COSTS 112, 116, 130, 147, 151, 155, 170, 185
#endif
__device__ __constant__ int c_cost[8] = {COSTS};   // per-stage cost by n8 tiles (rounded variant)
__device__ __forceinline__ int nv_of(int rows) { const int n8 = (rows + 7) >> 3; return n8 <= 2 ? n8 : ((n8 + 1) & ~1); }
__device__ __forceinline__ void pin(u32& v) { asm volatile("" : "+r"(v)); }
__device__ __forceinline__ int ld_acq(const int* p) {
  int v;
  asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ int atom_acqrel(int* p, int v) {
  int r;
  asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;" : "=r"(r) : "l"(p), "r"(v) : "memory");
  return r;
}
__device__ __forceinline__ void red_rel(int* p, int v) {
  asm volatile("red.release.gpu.global.add.s32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ void red_rlx(int* p, int v) {
  asm volatile("red.relaxed.gpu.global.add.s32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ void red4(float* p, float a, float b, float c, float d) {
  asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};" :: "l"(p), "f"(a), "f"(b), "f"(c), "f"(d) : "memory");
}
__device__ __forceinline__ F4 ldcg4(const float* p) {
  F4 r;
  asm volatile("ld.global.cg.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(r.x), "=f"(r.y), "=f"(r.z), "=f"(r.w) : "l"(p));
  return r;
}
__device__ __forceinline__ void fence_gpu() { asm volatile("fence.acq_rel.gpu;" ::: "memory"); }
__device__ __forceinline__ void fence_proxy_async_g() { asm volatile("fence.proxy.async.global;" ::: "memory"); }
__device__ __forceinline__ void bar_sync(int id, int n) { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ long long gtimer() { long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
template <int N> __device__ __forceinline__ void smr_dec() { asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" :: "n"(N)); }
template <int N> __device__ __forceinline__ void smr_inc() { asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" :: "n"(N)); }
#ifndef SMR_PROD
#define SMR_PROD 24
#endif
#ifndef SMR_CONS
#define SMR_CONS 112
#endif

// one segment (stages s0..s1-1 of one unit) of one warpgroup; finisher/sharer handling of split units
__device__ unsigned long long g_fw[8];
template <int NT>
__device__ __forceinline__ void g1_seg(float* __restrict__ fix, int* __restrict__ fcnt, const int* __restrict__ lst,
                                       u16* __restrict__ inter, u32 sb, u32& ws, u32& wph, u32& xs, u32& xph, int wg, int wq, int lane,
                                       int tid, float gs, int s0, int s1, int slot, int unit, int chunk, int rows) {
  constexpr int N = 8 * NT;
  float d[NT * 4];
#pragma unroll
  for (int i = 0; i < NT * 4; ++i) d[i] = 0.f;
  u32 sd = 0;
  u32 prev_xs = 0;
#pragma unroll 1
  for (int s = s0; s < s1; ++s) {
    mbar_wait(sb + BAR_OFF + 8 * ws, wph, 1 + 16 * s);
    const u32 wslot = sb + ws * W_STAGE + wg * W_PIECE + wq * 512 + lane * 16;
    U4 cur = lds128(wslot);
    u32 sc0, sc1;
    lds64(sb + ws * W_STAGE + wg * W_PIECE + 8192 + wq * 256 + lane * 8, sc0, sc1);
    mbar_wait(sb + BAR_OFF + 48 + 8 * xs, xph, 2 + 16 * s);
    const u64 desc0 = desc_nosw(sb + 3 * W_STAGE + xs * X_STAGE, 128u, 4096u);
#pragma unroll LGU_PRAGMA
    for (int lg = 0; lg < 4; ++lg) {
      U4 nxt = cur;
      if (lg < 3) nxt = lds128(wslot + (lg + 1) * 2048);
      const u32 sw = (lg < 2) ? sc0 : sc1;
      const u32 s_lo = prmt0(sw, (lg & 1) ? 0x4242u : 0x4040u) * 16u + 0x70007000u;
      const u32 s_hi = prmt0(sw, (lg & 1) ? 0x4343u : 0x4141u) * 16u + 0x70007000u;
      u32 wv[4] = {cur.x, cur.y, cur.z, cur.w};
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        u32 a[2][4];
#pragma unroll
        for (int jj = 0; jj < 2; ++jj) {
          u32 q = wv[2 * h + jj];
          pin(q);
          a[jj][0] = bmul(q & 0x81C081C0u, s_lo);
          a[jj][1] = bmul((q << 3) & 0x81C081C0u, s_hi);
          a[jj][2] = bmul(((q << 6) & 0x01C001C0u) | ((q << 2) & 0x80008000u), s_lo);
          a[jj][3] = bmul(((q >> 3) & 0x01C001C0u) | ((q << 1) & 0x80008000u), s_hi);
        }
        wg_fence();
#pragma unroll
        for (int jj = 0; jj < 2; ++jj) {
          Wg<N>::mma(d, a[jj][0], a[jj][1], a[jj][2], a[jj][3], desc0 + (u64)((4 * lg + 2 * h + jj) * 16), sd);
          sd = 1u;
        }
        wg_commit();
        wg_wait<1>();
        if (lg == 0 && h == 0 && s > s0 && lane == 0) mbar_arrive(sb + BAR_OFF + 72 + 8 * prev_xs);
        if (lg == 3 && h == 0) {
          __syncwarp();
          if (lane == 0) mbar_arrive(sb + BAR_OFF + 24 + 8 * ws);
        }
      }
      cur = nxt;
    }
    if (++ws == 3) { ws = 0; wph ^= 1u; }
    prev_xs = xs;
    if (++xs == 3) { xs = 0; xph ^= 1u; }
  }
  wg_wait<0>();
  if (lane == 0) mbar_arrive(sb + BAR_OFF + 72 + 8 * prev_xs);
  const int wtid = tid & 127;
  if (s0 != 0 || s1 != 16) {
#ifdef NOFIX
    return;
#endif
    float* fx = fix + (size_t)((slot * 4 + wg) * 8) * 512;     // [nt][128 thr][4]
    int* fc = fcnt + slot * 4 + wg;
    // sharers (stage 15 not included) add into the slot and publish their stage count; the finisher (the share that holds
    // stage 15) runs last in its CTA, waits for the count (normally already complete), adds the sums and runs the epilogue
    if (s1 < 16) {
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) red4(fx + (size_t)(nt * 128 + wtid) * 4, d[4 * nt], d[4 * nt + 1], d[4 * nt + 2], d[4 * nt + 3]);
      __syncwarp();
      if (lane == 0) red_rel(fc, s1 - s0);      // one release per warp: the finisher waits for 4 x (16 - own) stage counts
      return;
    }
#ifdef STATS
    const long long tw0 = gtimer();
#endif
    while (ld_acq(fc) < 4 * (16 - (s1 - s0))) asm volatile("nanosleep.u32 32;");     // every thread acquires for itself
#ifdef STATS
    if (wtid == 0) atomicAdd((unsigned long long*)&g_fw[0], (unsigned long long)(gtimer() - tw0));
    const long long tw2 = gtimer();
#endif
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
      float* q = fx + (size_t)(nt * 128 + wtid) * 4;
      const F4 v = ldcg4(q);
      d[4 * nt] += v.x; d[4 * nt + 1] += v.y; d[4 * nt + 2] += v.z; d[4 * nt + 3] += v.w;
      *(F4*)q = F4{0.f, 0.f, 0.f, 0.f};
    }
    bar_sync(2 + wg, 128);
    if (wtid == 0) *(volatile int*)fc = 0;
#ifdef STATS
    if (wtid == 0) atomicAdd((unsigned long long*)&g_fw[2], (unsigned long long)(gtimer() - tw2));
    if (wtid == 0) atomicAdd((unsigned long long*)&g_fw[3], 1ull);
#endif
  }
  // epilogue: A rows g (gate) and g+8 (up) of tile 16*unit + 4*wg + wq are one intermediate column
  const int g = lane >> 2, t = lane & 3;
  const int tile = 16 * unit + 4 * wg + wq;
#pragma unroll
  for (int nt = 0; nt < NT; ++nt) {
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int n = nt * 8 + 2 * t + h;
      if (n < rows) {
        const int p = lst[chunk * 64 + n];
        const float gt = d[4 * nt + h] * gs;
        const float up = d[4 * nt + 2 + h] * gs;
        const float hv = gt / (1.f + __expf(-gt)) * up;
        inter[(size_t)p * 4096 + tile * 8 + g] = f2bf(hv);
      }
    }
  }
}

extern "C" __global__ void __launch_bounds__(640, 1) wgs_g1s(const char* __restrict__ wl, const float* __restrict__ gsc,
                                                             char* xa, const int* __restrict__ cnt,
                                                             const int* __restrict__ list, const u32* __restrict__ x, int M,
                                                             u16* __restrict__ inter, int* ctl, int* xready, int* fcnt,
                                                             float* fix, long long* stat) {
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int G = gridDim.x, bid = blockIdx.x;
  const u32 sb = (smem_u32(dsm) + 127u) & ~127u;
  const u32 wring = sb, xring = sb + 3 * W_STAGE, bars = sb + BAR_OFF;
  const u32 wfull = bars, wempty = bars + 24, xfull = bars + 48, xempty = bars + 72;
  __shared__ int s_c[32], s_jb[32], s_xo[32], s_xr[32];
  __shared__ I2 s_job[96];
  __shared__ int s_jp[97];
  __shared__ int s_P[GMAXI + 2];
  __shared__ I2 s_seg[128];
  __shared__ I2 s_rm[64];
  __shared__ int s_nseg, s_nrm, s_gen, s_J, s_tot, s_R;
#ifdef STATS
  const long long t_start = gtimer();
#endif
  if (tid == 0) {
    for (int i = 0; i < 3; ++i) {
      mbar_init(wfull + 8 * i, 1);
      mbar_init(wempty + 8 * i, 16);
      mbar_init(xfull + 8 * i, 1);
      mbar_init(xempty + 8 * i, 16);
    }
    fence_barrier_init();
  }
  if (warp < 4) {
   if (warp == 0) {
    int gen = 0;
    if (lane == 0) gen = ld_cg(ctl) >= G ? 1 : 0;
    gen = __shfl_sync(FULL, gen, 0);
    if (lane == 0) s_gen = gen;
    for (int i = lane; i < 64; i += 32) xready[(1 - gen) * 64 + i] = 0;     // the other parity, for the next launch
    const int c = ld_cg(cnt + lane);
    const int nch = (c + 63) >> 6;
    const int last = c - 64 * (nch - 1);
    const int xr = c > 0 ? 64 * (nch - 1) + ((last + 7) & ~7) : 0;
    const int cf = 32 * (16 * c_cost[nv_of(64) - 1] + UOVH);
    const int cl = c > 0 ? 32 * (16 * c_cost[nv_of(last) - 1] + UOVH) : 0;
    const int ec = c > 0 ? (nch - 1) * cf + cl : 0;
    int pj = nch, px = xr, pc = ec;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int a = __shfl_up_sync(FULL, pj, o), b = __shfl_up_sync(FULL, px, o), d2 = __shfl_up_sync(FULL, pc, o);
      if (lane >= o) { pj += a; px += b; pc += d2; }
    }
    const int J = __shfl_sync(FULL, pj, 31), R = __shfl_sync(FULL, px, 31), TOT = __shfl_sync(FULL, pc, 31);
    const int jb = pj - nch, xo = px - xr, cb = pc - ec;
    s_c[lane] = c; s_jb[lane] = jb; s_xo[lane] = xo; s_xr[lane] = xr;
    for (int ch = 0; ch < nch; ++ch) {
      const int rows = (ch < nch - 1) ? 64 : last;
      s_job[jb + ch] = make_i2(lane | (ch << 5) | (rows << 8), xo + 64 * ch);
      s_jp[jb + ch] = cb + ch * cf;
    }
    if (lane == 0) { s_jp[J] = TOT; s_J = J; s_tot = TOT; s_R = R; }
    __syncwarp();
   }
   bar_sync(8, 128);
#if SPLIT == 1
    { const int J = s_J, TOT = s_tot;
    for (int b = tid; b <= G; b += 128) {
      int pv;
      if (b >= G) {
        pv = J * 512;
      } else {
        const int Cb = (int)(((unsigned)TOT * (unsigned)b) / (unsigned)G);
        int lo = 0, hi = J - 1;
        while (lo < hi) { const int mid = (lo + hi + 1) >> 1; if (s_jp[mid] <= Cb) lo = mid; else hi = mid - 1; }
        const int rem = Cb - s_jp[lo];
        const int uc = (s_jp[lo + 1] - s_jp[lo]) >> 5;      // 16 c + U
        int u = rem / uc;
        if (u > 31) u = 31;
        const int r2 = rem - u * uc;
        const int st = r2 <= UOVH ? 0 : min(15, (r2 - UOVH) / ((uc - UOVH) >> 4));
        pv = lo * 512 + u * 16 + st;
#if SNAP > 0
        { const int r16 = pv & 15; if (r16 <= SNAP) pv -= r16; else if (r16 >= 16 - SNAP) pv += 16 - r16; }
#endif
      }
      s_P[b] = pv;
    } }
#endif
   if (warp == 3) {
    const int R = s_R;
    {
      const int nrm = R > bid ? min(64, (R - bid + G - 1) / G) : 0;
      for (int k = lane; k < nrm; k += 32) {
        const int r = bid + k * G;
        int e = 0;
#pragma unroll
        for (int j = 0; j < 32; ++j) e += (r >= s_xo[j] + s_xr[j]) ? 1 : 0;
        const int rr = r - s_xo[e];
        const int chunk = rr >> 6, n = rr & 63;
        const int ce = s_c[e];
        const int rows = min(64, ce - 64 * chunk);
        const bool valid = (64 * chunk + n) < ce;
        const int tok = valid ? (list[(size_t)e * M + 64 * chunk + n] >> 3) : 0;
        s_rm[k] = make_i2(tok | ((int)valid << 10) | (n << 11) | (((rows + 7) >> 3) << 17), (s_xo[e] + 64 * chunk) | ((s_jb[e] + chunk) << 16));
      }
      if (lane == 0) s_nrm = nrm;
    }
   }
   bar_sync(8, 128);
   if (warp == 0) {
#if SPLIT == 1
    {
      const int g0 = s_P[bid], g1 = s_P[bid + 1];
      int n = 0, gu0 = 0, gu1 = -1;
      bool trail = false;
      if (g1 > g0) { gu0 = g0 >> 4; gu1 = (g1 - 1) >> 4; n = gu1 - gu0 + 1; trail = (gu1 > gu0) && ((g1 & 15) != 0); }
      n = min(n, 128);
      const bool lead = (g0 & 15) != 0;
      const bool multi = gu1 > gu0;
      const int nt = (trail && multi) ? 1 : 0, nl = (lead && multi) ? 1 : 0, nfull = multi ? n - nt - nl : 0;
      for (int k = lane; k < n; k += 32) {
        // order: trailing partial first (a sharer), whole units, leading partial last (the finisher)
        const int gu = !multi ? gu0 : (k < nt ? gu1 : (k < nt + nfull ? gu0 + nl + (k - nt) : gu0));
        const int a0 = (gu == gu0) ? (g0 & 15) : 0;
        const int a1 = (gu == gu1) ? (((g1 - 1) & 15) + 1) : 16;
        int slot = -1;
        if (!(a0 == 0 && a1 == 16)) {
          const int uS = gu * 16;
          int lo = 0, hi = G;
          while (lo < hi) { const int mid = (lo + hi) >> 1; if (s_P[mid] > uS) hi = mid; else lo = mid + 1; }
          slot = lo;
        }
        s_seg[k] = make_i2(gu | (a0 << 12) | (a1 << 17), slot);
      }
      if (lane == 0) s_nseg = n;
    }
#elif SPLIT == 2
    {   // data-parallel whole units (round-robin) + stream-K tail: the R = total mod G last units are cut into S shares
      const int total = s_J * 32;
      const int W = total / G, R = total - W * G;
      const int S = R > 0 ? min(SMAXS, G / R) : 1;
      const bool tail = (R > 0) && (bid < R * S);
      int n = 0;
      if (tail) {
        const int r = bid / S, sh = bid - r * S;
        const int a0 = (16 * sh) / S, a1 = (16 * (sh + 1)) / S;
        if (lane == 0) s_seg[0] = make_i2((W * G + r) | (a0 << 12) | (a1 << 17), (a0 == 0 && a1 == 16) ? -1 : r);
        n = 1;
      }
      for (int i = lane; i < W && n + i < 128; i += 32) s_seg[n + i] = make_i2((bid + i * G) | (0 << 12) | (16 << 17), -1);
      if (lane == 0) s_nseg = min(128, n + W);
    }
#else
    { const int J = s_J;
      const int total = J * 32;
      const int n = total > bid ? min(128, (total - bid + G - 1) / G) : 0;
      for (int k = lane; k < n; k += 32) s_seg[k] = make_i2((bid + k * G) | (0 << 12) | (16 << 17), -1);
      if (lane == 0) s_nseg = n;
    }
#endif
   }
  }
  __syncthreads();
#ifdef STATS
  const long long t_tab = gtimer();
#endif
  const int nseg = s_nseg;
  const int gen = s_gen;
  if (warp >= 16) {                       // producer warpgroup (warps 18, 19 idle)
    smr_dec<SMR_PROD>();
    if (warp == 16) {                     // W producer
      u32 ws = 0, wph = 0;
      for (int k = 0; k < nseg; ++k) {
        const I2 sg = s_seg[k];
        const int gu = sg.x & 4095, a0 = (sg.x >> 12) & 31, a1 = sg.x >> 17;
        const int e = s_job[gu >> 5].x & 31;
        const char* src = wl + ((size_t)(e * 32 + (gu & 31)) * 16) * W_STAGE;
#if L2PF > 0
        if (k == 0 && lane == 0) {      // DRAM would idle while the consumers write x: pull the next stages into L2
          for (int s = a0 + 3; s < min(a1, a0 + 3 + L2PF); ++s)
            asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(src + (size_t)s * W_STAGE), "r"(W_STAGE) : "memory");
        }
#endif
#pragma unroll 1
        for (int s = a0; s < a1; ++s) {
          if (lane == 0) {
            mbar_wait(wempty + 8 * ws, wph ^ 1u, 3 + 16 * s);
            mbar_expect_tx(wfull + 8 * ws, W_STAGE);
            bulk_load(wring + ws * W_STAGE, src + (size_t)s * W_STAGE, W_STAGE, wfull + 8 * ws);
          }
          if (++ws == 3) { ws = 0; wph ^= 1u; }
        }
      }
    } else if (warp == 17) {              // x producer
      u32 xs = 0, xph = 0;
      for (int k = 0; k < nseg; ++k) {
        const I2 sg = s_seg[k];
        const int gu = sg.x & 4095, a0 = (sg.x >> 12) & 31, a1 = sg.x >> 17;
        const I2 jb = s_job[gu >> 5];
        const int rows = (jb.x >> 8) & 127;
        const u32 npad = (u32)((rows + 7) & ~7);
        const char* src = xa + (size_t)jb.y * 16 * 512;
        const u32 bytes = npad * 512;
        if (lane == 0) {
#ifndef NOXW
          while (ld_acq(xready + gen * 64 + (gu >> 5)) < (int)npad) asm volatile("nanosleep.u32 32;");
#endif
          fence_proxy_async_g();
        }
#pragma unroll 1
        for (int s = a0; s < a1; ++s) {
          if (lane == 0) {
            mbar_wait(xempty + 8 * xs, xph ^ 1u, 4 + 16 * s);
            mbar_expect_tx(xfull + 8 * xs, bytes);
            bulk_load(xring + xs * X_STAGE, src + (size_t)s * bytes, bytes, xfull + 8 * xs);
          }
          if (++xs == 3) { xs = 0; xph ^= 1u; }
        }
      }
    }
    return;
  }
  smr_inc<SMR_CONS>();
#ifdef STATS
  const long long t_inc = gtimer();
  long long t_ld = 0, t_bar = 0;
#endif
  const int wg = warp >> 2, wq = warp & 3;
  // ---- x rows into the stage layout (all 512 consumer threads), 4 rows per batch, then publish per job
  {
#ifdef NOXW
    const int nrm = 0;
#else
    const int nrm = s_nrm;
#endif
    const int s_ = tid >> 5, kk = tid & 31, lg = kk >> 3, jx = (kk >> 1) & 3, hh = kk & 1;
    for (int kb = 0; kb < nrm; kb += 4) {
      U4 v[4];
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        v[q] = U4{0u, 0u, 0u, 0u};
        if (kb + q < nrm) {
          const I2 m = s_rm[kb + q];
          if ((m.x >> 10) & 1) {
            const u32* p = x + (size_t)(m.x & 1023) * 2048 + 128 * s_ + 32 * lg + 2 * jx + hh;
            v[q].x = p[0]; v[q].y = p[8]; v[q].z = p[16]; v[q].w = p[24];
          }
        }
      }
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        if (kb + q < nrm) {
          const I2 m = s_rm[kb + q];
          const int n = (m.x >> 11) & 63, npad = ((m.x >> 17) & 15) * 8, xrow = m.y & 0xFFFF;
          const size_t off = ((size_t)xrow * 16 + (size_t)s_ * npad) * 512 + (n >> 3) * 4096 + kk * 128 + (n & 7) * 16;
          *(U4*)(xa + off) = v[q];
        }
      }
#ifdef STATS
      if (tid == 0) t_ld = gtimer();
#endif
      bar_sync(1, 512);
#ifdef STATS
      if (tid == 0) t_bar = gtimer();
#endif
      if (tid == 0) {
        fence_gpu();
        for (int q = 0; q < 4; ++q)
          if (kb + q < nrm) red_rlx(xready + gen * 64 + (s_rm[kb + q].y >> 16), 1);
      }
    }
  }
    u32 ws = 0, wph = 0, xs = 0, xph = 0;
  int nst = 0, nun = 0;  (void)nst; (void)nun;
  for (int k = 0; k < nseg; ++k) {
    const I2 sg = s_seg[k];
    const int gu = sg.x & 4095, a0 = (sg.x >> 12) & 31, a1 = sg.x >> 17;
    const I2 jb = s_job[gu >> 5];
    const int e = jb.x & 31, chunk = (jb.x >> 5) & 7, rows = (jb.x >> 8) & 127;
#ifdef STATS
    const long long t_s0 = gtimer();
#endif
    const float gs = gsc[e];
    const int* lst = list + (size_t)e * M;
    const int n8 = (rows + 7) >> 3;
    const int nv = n8 <= 2 ? n8 : ((n8 + 1) & ~1);
#ifdef STATS
    nst += a1 - a0;
    nun += (a0 == 0 && a1 == 16) ? 1 : 0;
#endif
#define SEG(NT) g1_seg<NT>(fix, fcnt, lst, inter, sb, ws, wph, xs, xph, wg, wq, lane, tid, gs, a0, a1, sg.y, gu & 31, chunk, rows)
    if (nv == 8) SEG(8); else if (nv == 6) SEG(6); else if (nv == 4) SEG(4); else if (nv == 2) SEG(2); else SEG(1);
#undef SEG
#ifdef STATS
    if (tid == 0 && k < 16 && stat) { long long* q = stat + G * 8 + (bid * 16 + k) * 4; q[0] = t_s0; q[1] = gtimer(); q[2] = (long long)(a1 - a0) | ((long long)a0 << 8) | ((long long)nv << 16); }
#endif
  }
  bar_sync(1, 512);
  if (tid == 0) {
#ifdef STATS
    if (stat) { stat[bid * 8] = t_start; stat[bid * 8 + 1] = gtimer(); stat[bid * 8 + 2] = nst; stat[bid * 8 + 3] = nun; stat[bid * 8 + 4] = gtimer(); stat[bid * 8 + 5] = 0; stat[bid * 8 + 6] = t_tab; stat[bid * 8 + 7] = ((t_inc - t_start) << 40) | ((t_ld - t_start) << 20) | (t_bar - t_start); }
#endif
    atomicInc((unsigned*)ctl, 2 * G - 1);
  }
}
"""

SMEM = 3 * 36864 + 3 * 32768 + 128 + 128


def source(lgu=4):
    return (PRE + BODY).replace("WGMMA_STRUCTS", C.wg_structs(W1.NS)).replace("LGU_PRAGMA", str(lgu))


class Runner:
    """One compiled variant (SPLIT 0/1) with its own workspaces."""

    def __init__(self, cp, mod, split, ctx, wl, dev):
        self.cp, self.ctx, self.wl, self.dev = cp, ctx, wl, dev
        self.mod = mod
        self.k = mod.get_function("wgs_g1s")
        self.k.max_dynamic_shared_size_bytes = SMEM
        self.grid = ctx["sms"]
        self.ws = torch.zeros(1024, dtype=torch.int32, device=dev)
        self.fix = torch.zeros((GMAX + 2) * 4 * 4096, dtype=torch.float32, device=dev)
        self.stat = torch.zeros(self.grid * 8 + self.grid * 64, dtype=torch.int64, device=dev)
        self.split = split

    def bind(self, x, b, m):
        p = lambda t: np.uint64(t.data_ptr())  # noqa: E731
        mw = self.ctx["mw"]
        self.xa = torch.zeros((m * 8 + 8 * 64 + 64, 4096), dtype=torch.bfloat16, device=self.dev)
        self.inter = torch.zeros_like(b["inter"])
        self.args = (p(self.wl), p(mw["g13"]), p(self.xa), p(b["cnt"]), p(b["lst"]), p(x), np.int32(m), p(self.inter),
                     p(self.ws), p(self.ws[64:]), p(self.ws[256:]), p(self.fix), p(self.stat))

    def __call__(self):
        with self.cp.cuda.ExternalStream(torch.cuda.current_stream().cuda_stream):
            self.k((self.grid,), (640,), self.args, shared_mem=SMEM)

    def balance(self):
        import cupy as cp
        full = self.stat.cpu().numpy()
        s = full[:self.grid * 8].reshape(-1, 8)
        seg = full[self.grid * 8:].reshape(self.grid, 16, 4)
        t0, t1, st, un = s[:, 0], s[:, 1], s[:, 2], s[:, 3]
        xw, fw, tb = (s[:, 4] - t0) / 1000, s[:, 5] / 1000, (s[:, 6] - t0) / 1000
        ph = s[:, 7]
        pinc, pld, pbar = (ph >> 40) / 1000, ((ph >> 20) & 0xFFFFF) / 1000, (ph & 0xFFFFF) / 1000
        span = t1.max() - t0.min()
        idle = (t1.max() - t1).mean() / span
        self.seg = seg
        fwv = cp.ndarray((8,), cp.uint64, self.mod.get_global('g_fw')).get().astype(float)
        print(f'    finisher (sum over WGs, us): spin {fwv[0] / 1000:.0f} fence {fwv[1] / 1000:.0f} sums+epilogue {fwv[2] / 1000:.0f}, count {int(fwv[3])}', flush=True)
        rows = []
        for c in range(self.grid):
            for k in range(16):
                t0_, t1_, info, _ = seg[c, k]
                if t1_ == 0:
                    continue
                nst_, a0_, nv_ = info & 255, (info >> 8) & 255, info >> 16
                rows.append((nv_, nst_, a0_ == 0 and nst_ == 16, (t1_ - t0_) / 1000))
        import collections
        agg = collections.defaultdict(list)
        for nv_, nst_, isfull, dur in rows:
            agg[(nv_, 'full' if isfull else 'part')].append((nst_, dur))
        txt = ' '.join(f"N{8 * nv_}{kind}: {len(v)} segs {sum(x[1] for x in v) / max(1, sum(x[0] for x in v)):.2f}us/stage" for (nv_, kind), v in sorted(agg.items()))
        print('    segments:', txt, flush=True)
        tmin = s[:, 0].min()
        for c in (3, 40, 100):
            tl = []
            for k in range(16):
                t0_, t1_, info, _ = seg[c, k]
                if t1_ == 0:
                    continue
                tl.append(f"[{(info >> 8) & 255}-{(info >> 8) % 256 + (info & 255)} N{8 * (info >> 16)} {(t0_ - tmin) / 1000:.0f}-{(t1_ - tmin) / 1000:.0f}]")
            print(f'    CTA{c}:', ' '.join(tl), flush=True)
        return (f"stages/CTA min {st.min()} med {int(np.median(st))} max {st.max()} (units min {un.min()} max {un.max()}) "
                f"span {span / 1000:.1f}us end-skew mean idle {100 * idle:.1f}% last-first {(t1.max() - t1.min()) / 1000:.1f}us "
                f"| tables ready at med {np.median(tb):.1f} max {tb.max():.1f}us, x-write done med {np.median(xw):.1f} max {xw.max():.1f}us (inc {np.median(pinc):.1f} ld {np.median(pld):.1f} bar {np.median(pbar):.1f}) | finisher wait sum {fw.sum():.0f}us max {fw.max():.1f}us")


def main():
    import cupy as cp
    lgu = int(sys.argv[sys.argv.index("--lgu") + 1]) if "--lgu" in sys.argv else 4
    src = source(lgu)
    if "--dump" in sys.argv:
        W1.dump(src, ["-DSPLIT=1"], "w02")
        return
    ctx = C.setup()
    sub, mw, dev, sms = ctx["sub"], ctx["mw"], ctx["dev"], ctx["sms"]
    base = ["--std=c++17", "-arch=sm_90a"] + (["-DSTATS"] if "--stats" in sys.argv else []) + (sys.argv[sys.argv.index("--cflags") + 1].split() if "--cflags" in sys.argv else [])
    mods = {sp: cp.RawModule(code=src, options=tuple(base + ["-DSPLIT=%d" % sp])) for sp in (0, 2)}
    wl = C.repack_wgs(mw["w13q"], mw["w13s"])
    torch.cuda.synchronize()
    runners = {"static": Runner(cp, mods[0], 0, ctx, wl, dev), "stk": Runner(cp, mods[2], 2, ctx, wl, dev)}
    for n, r in runners.items():
        a = r.k.attributes
        print(f"{n}: regs {a['num_regs']} local {a['local_size_bytes']}", flush=True)
    timer = C.Timer(dev)
    cases = [(f"cal{T}", T, *ctx["calib"][T]) for T in (256, 128) if T in ctx["calib"]]
    syn = C.synthetic(dev)
    cases += [("hot", 256, *syn["hot"]), ("cold", 256, *syn["cold"])]
    for key in ("256f", "128f"):
        if key in ctx["calib"]:
            cases.append((f"cal{key}", int(key[:-1]), *ctx["calib"][key]))
    sel = sys.argv[sys.argv.index("--cases") + 1].split(",") if "--cases" in sys.argv else None
    for name, T, ids, start in cases:
        if sel and name not in sel:
            continue
        m = ids.shape[0]
        x = C.make_x(m, dev)
        inp, b = C.route(ctx, ids, start, x)
        counts = b["cnt"].cpu().tolist()
        prod = C.production_g1(ctx, inp, b, 256 if T >= 256 else 128)
        prod()
        torch.cuda.synchronize()
        msg = []
        for n, r in runners.items():
            r.bind(x, b, m)
            r()
            torch.cuda.synchronize()
            e1 = C.compare_inter(r.inter, b["inter"], b["cnt"], b["lst"], m)
            for _ in range(2):          # more launches: launch parity, self-cleaning counters and fixups
                r()
            torch.cuda.synchronize()
            e2 = C.compare_inter(r.inter, b["inter"], b["cnt"], b["lst"], m)
            msg.append(f"{n} err {e1[0]:.1e}/{e2[0]:.1e} mismatch {e1[1]}/{e2[1]} of {e1[2]}")
        res = timer.paired({"prod": prod, "static": runners["static"], "stk": runners["stk"]}, reps=21)
        sm = C.summarize(res, "prod")
        for n, r in runners.items():       # balance evidence from one launch after the timing runs
            if '--stats' in sys.argv:
                cp.ndarray((8,), cp.uint64, r.mod.get_global('g_fw'))[:] = 0
            r()
            torch.cuda.synchronize()
            msg.append(f"[{n}] {r.balance()}")
        active = sum(1 for c in counts if c)
        mb = active * (mw["w13q"].nbytes + mw["w13s"].nbytes) / 32 / 1e6
        print(f"{name} T{T} routes {sum(counts)} active {active} max {max(counts)} | "
              + " | ".join(f"{k} {v[0]:.1f}us x{v[1]:.3f}" for k, v in sm.items()) + f" | stk {mb / sm['stk'][0]:.2f} TB/s", flush=True)
        for t in msg:
            print("   ", t, flush=True)


if __name__ == "__main__":
    main()
