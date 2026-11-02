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

try:
    import numpy as np
    import torch
except ImportError:   # source emission works without them
    np = torch = None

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
#ifndef WDELAY
#define WDELAY 0
#endif
#ifndef SORTJOBS
#define SORTJOBS 0
#endif
#ifndef SNAKE
#define SNAKE 1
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
#ifndef MODE
#define MODE 1       // 1: G1 (gate/up rows, SiLU*up epilogue); 2: G2 (down projection, y * gs * (1 + w) and sum of squares)
#endif
#if MODE == 1
#define NUSH 5       // units per job: 8192 rows / 256 = 32
#define XSHIFT 3     // x row of route p = token p >> 3
#else
#define NUSH 4       // 4096 rows / 256 = 16
#define XSHIFT 0     // x row of route p = row p of the G1 intermediate
#endif
#define NU (1 << NUSH)
#ifndef SC6
#define SC6 0
#endif
#ifndef ABL_DQ
#define ABL_DQ 0
#endif
#ifndef ABL_DQ2
#define ABL_DQ2 0
#endif
#ifndef ABL_SCALE
#define ABL_SCALE 0
#endif
#if SC6          // 6-bit scales (byte - 0x40): 768 B of scales per 64-row piece instead of 1024 B
#undef W_PIECE
#define W_PIECE 8960u
#define W_GB 35840u
#else
#define W_GB 36864u
#endif
#define BAR_OFF (3 * W_STAGE + 3 * X_STAGE)
__device__ __forceinline__ u32 lds32(u32 a) {
  u32 r;
  asm volatile("ld.shared.u32 %0, [%1];" : "=r"(r) : "r"(a) : "memory");
  return r;
}
__device__ __forceinline__ u32 lds16(u32 a) {
  u32 r;
  asm volatile("{ .reg .u16 t; ld.shared.u16 t, [%1]; cvt.u32.u16 %0, t; }" : "=r"(r) : "r"(a) : "memory");
  return r;
}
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
__device__ __forceinline__ void red_add(float* p, float v) {
  asm volatile("red.global.add.f32 [%0], %1;" :: "l"(p), "f"(v) : "memory");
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
__device__ __forceinline__ void bar_arrive(int id, int n) { asm volatile("bar.arrive %0, %1;" :: "r"(id), "r"(n) : "memory"); }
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
                                       u16* __restrict__ inter, float* __restrict__ yout, float* __restrict__ ssum, const float* __restrict__ nw1,
                                       u32 sb, u32& ws, u32& wph, u32& xs, u32& xph, int wg, int wq, int lane,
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
#if SC6
    const u32 sc0 = lds32(sb + ws * W_STAGE + wg * W_PIECE + 8192 + (wq * 32 + lane) * 4);        // fields 0..4 + 2 bits of field 5
    const u32 sc1 = lds16(sb + ws * W_STAGE + wg * W_PIECE + 8192 + 512 + (wq * 32 + lane) * 2);  // rest of field 5, fields 6, 7
#elif ABL_SCALE
    const u32 sc0 = 0, sc1 = 0;
#else
    u32 sc0, sc1;
    lds64(sb + ws * W_STAGE + wg * W_PIECE + 8192 + wq * 256 + lane * 8, sc0, sc1);
#endif
    mbar_wait(sb + BAR_OFF + 48 + 8 * xs, xph, 2 + 16 * s);
    const u64 desc0 = desc_nosw(sb + 3 * W_STAGE + xs * X_STAGE, 128u, 4096u);
#pragma unroll LGU_PRAGMA
    for (int lg = 0; lg < 4; ++lg) {
      U4 nxt = cur;
      if (lg < 3) nxt = lds128(wslot + (lg + 1) * 2048);
#if SC6
      // field n sits at bit 6n of {sc1:sc0}; the funnel shift takes its count mod 32, so fields from bit 32 up read sc1 alone
      const u32 f_lo = (12 * lg < 32) ? __funnelshift_r(sc0, sc1, 12 * lg) : (sc1 >> (12 * lg - 32));
      const u32 f_hi = (12 * lg + 6 < 32) ? __funnelshift_r(sc0, sc1, 12 * lg + 6) : (sc1 >> (12 * lg + 6 - 32));
      const u32 s_lo = (f_lo & 63u) * 0x00100010u + 0x74007400u;
      const u32 s_hi = (f_hi & 63u) * 0x00100010u + 0x74007400u;
#elif ABL_SCALE
      const u32 s_lo = 0x70007000u + (u32)lg * 0x00100010u, s_hi = s_lo;
#else
      const u32 sw = (lg < 2) ? sc0 : sc1;
      const u32 s_lo = prmt0(sw, (lg & 1) ? 0x4242u : 0x4040u) * 16u + 0x70007000u;
      const u32 s_hi = prmt0(sw, (lg & 1) ? 0x4343u : 0x4141u) * 16u + 0x70007000u;
#endif
      u32 wv[4] = {cur.x, cur.y, cur.z, cur.w};
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        u32 a[2][4];
#pragma unroll
        for (int jj = 0; jj < 2; ++jj) {
          u32 q = wv[2 * h + jj];
          pin(q);
#if ABL_DQ
          a[jj][0] = q; a[jj][1] = q ^ s_lo; a[jj][2] = q ^ s_hi; a[jj][3] = q + s_lo;      // ablation: decode removed
#elif ABL_DQ2          // ablation (wrong output): the op budget of spec's dq4 layout, one shift + one mask per register (7 ALU + 4 HMUL2)
          a[jj][0] = bmul(q & 0x81C081C0u, s_lo);
          a[jj][1] = bmul((q << 3) & 0x81C081C0u, s_hi);
          a[jj][2] = bmul((q << 6) & 0x81C081C0u, s_lo);
          a[jj][3] = bmul((q >> 3) & 0x81C081C0u, s_hi);
#else
          a[jj][0] = bmul(q & 0x81C081C0u, s_lo);
          a[jj][1] = bmul((q << 3) & 0x81C081C0u, s_hi);
          a[jj][2] = bmul(((q << 6) & 0x01C001C0u) | ((q << 2) & 0x80008000u), s_lo);
          a[jj][3] = bmul(((q >> 3) & 0x01C001C0u) | ((q << 1) & 0x80008000u), s_hi);
#endif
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
  const int g = lane >> 2, t = lane & 3;
#if MODE == 1
  // epilogue: A rows g (gate) and g+8 (up) of tile 16*unit + 4*wg + wq are one intermediate column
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
#else
  // epilogue: z = y * gs * (1 + w) for rows 16*tile + g and + 8 (fp32 by route slot) and the per-route sum of squares
  const int tile = 16 * unit + 4 * wg + wq;
  const float w0 = nw1[tile * 16 + g] * gs;
  const float w1 = nw1[tile * 16 + 8 + g] * gs;
#pragma unroll
  for (int nt = 0; nt < NT; ++nt) {
    float sq[2];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int n = nt * 8 + 2 * t + h;
      const float z0 = d[4 * nt + h] * w0;
      const float z1 = d[4 * nt + 2 + h] * w1;
      sq[h] = z0 * z0 + z1 * z1;
      if (n < rows) {
        const int p = lst[chunk * 64 + n];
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
        const int n = nt * 8 + 2 * t + h;
        if (n < rows) red_add(ssum + lst[chunk * 64 + n], sq[h]);
      }
    }
  }
#endif
}

extern "C" __global__ void __launch_bounds__(640, 1) wgs_g1s(const char* __restrict__ wl, const float* __restrict__ gsc,
                                                             char* xa, const int* __restrict__ cnt,
                                                             const int* __restrict__ list, const u32* __restrict__ x, int M,
                                                             u16* __restrict__ inter, int* ctl, int* xready, int* fcnt,
                                                             float* fix, long long* stat, float* yout, float* ssum, const float* nw1) {
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int G = gridDim.x, bid = blockIdx.x;
  const u32 sb = (smem_u32(dsm) + 127u) & ~127u;
  const u32 wring = sb, xring = sb + 3 * W_STAGE, bars = sb + BAR_OFF;
  const u32 wfull = bars, wempty = bars + 24, xfull = bars + 48, xempty = bars + 72;
  __shared__ int s_c[32], s_jb[32], s_xo[32], s_xr[32];
  __shared__ I2 s_job[96];
  __shared__ int s_jid[32 * 8];
  __shared__ I2 s_seg[128];
  __shared__ I2 s_rm[64];
  __shared__ int s_nseg, s_nrm, s_gen, s_J, s_R;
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
    // SORTJOBS=1 numbers jobs by wgmma class (fat first); measured worse: it separates the chunks of one expert (W re-read from DRAM)
    const int n8 = c > 0 ? (last == 64 ? nch : nch - 1) : 0;
    const int lc = (c > 0 && last < 64) ? nv_of(last) : 0;
    int pj = nch, px = xr, p8 = n8;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int a = __shfl_up_sync(FULL, pj, o), b = __shfl_up_sync(FULL, px, o), d2 = __shfl_up_sync(FULL, p8, o);
      if (lane >= o) { pj += a; px += b; p8 += d2; }
    }
    const int J = __shfl_sync(FULL, pj, 31), R = __shfl_sync(FULL, px, 31), T8 = __shfl_sync(FULL, p8, 31);
    const int xo = px - xr, e8 = p8 - n8;
    const unsigned lt = (1u << lane) - 1u;
    int lastpos = 0, base = T8;
#pragma unroll
    for (int k = 6; k >= 1; k -= (k == 6 ? 2 : (k == 4 ? 2 : 1))) {
      const unsigned bal = __ballot_sync(FULL, lc == k);
      if (lc == k) lastpos = base + __popc(bal & lt);
      base += __popc(bal);
    }
    s_c[lane] = c; s_xo[lane] = xo; s_xr[lane] = xr;
    for (int ch = 0; ch < nch; ++ch) {
      const int rows = (ch < nch - 1) ? 64 : last;
#if SORTJOBS
      const int pos = (ch < n8) ? e8 + ch : lastpos;
#else
      const int pos = (pj - nch) + ch;      // expert order: chunks of one expert stay adjacent (they share W through L2)
#endif
      s_job[pos] = make_i2(lane | (ch << 5) | (rows << 8), xo + 64 * ch);
      s_jid[lane * 8 + ch] = pos;
    }
    if (lane == 0) { s_J = J; s_R = R; }
    __syncwarp();
    {   // x rows of this CTA (grid-stride over the padded rows of all jobs)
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
        const int tok = valid ? (list[(size_t)e * M + 64 * chunk + n] >> XSHIFT) : 0;
        s_rm[k] = make_i2(tok | ((int)valid << 12) | (n << 13) | (((rows + 7) >> 3) << 19), (s_xo[e] + 64 * chunk) | (s_jid[e * 8 + chunk] << 16));
      }
      if (lane == 0) s_nrm = nrm;
    }
    {   // work list of this CTA
      const int total = J * NU;
#if SPLIT == 2
      // data-parallel whole units + stream-K tail: the R = total mod G last (lightest) units are cut into S shares, run first
      const int W = total / G, Rm = total - W * G;
      const int S = Rm > 0 ? min(SMAXS, G / Rm) : 1;
      int n = 0;
      if (Rm > 0 && bid < Rm * S) {
        const int r = bid / S, sh = bid - r * S;
        const int a0 = (16 * sh) / S, a1 = (16 * (sh + 1)) / S;
        if (lane == 0) s_seg[0] = make_i2((W * G + r) | (a0 << 12) | (a1 << 17), (a0 == 0 && a1 == 16) ? -1 : r);
        n = 1;
      }
      for (int i = lane; i < W && n + i < 128; i += 32)
        s_seg[n + i] = make_i2((i * G + (((i & 1) && SNAKE) ? G - 1 - bid : bid)) | (0 << 12) | (16 << 17), -1);
      if (lane == 0) s_nseg = min(128, n + W);
#else
      const int W = (total + G - 1) / G;
      int n = 0;
      for (int i = lane; i < W && i < 128; i += 32) {
        const int u = i * G + (((i & 1) && SNAKE) ? G - 1 - bid : bid);
        if (u < total) s_seg[i] = make_i2(u | (0 << 12) | (16 << 17), -1);
      }
      if (lane == 0) {
        for (int i = 0; i < W && i < 128; ++i) n += (i * G + (((i & 1) && SNAKE) ? G - 1 - bid : bid) < total) ? 1 : 0;
        s_nseg = n;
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
#if WDELAY
      bar_sync(6, 544);                   // start the W stream after the consumers have issued their x loads
#endif
      for (int k = 0; k < nseg; ++k) {
        const I2 sg = s_seg[k];
        const int gu = sg.x & 4095, a0 = (sg.x >> 12) & 31, a1 = sg.x >> 17;
        const int e = s_job[gu >> NUSH].x & 31;
        const char* src = wl + ((size_t)(e * NU + (gu & (NU - 1))) * 16) * W_GB;
#if L2PF > 0
        if (k == 0 && lane == 0) {      // DRAM would idle while the consumers write x: pull the next stages into L2
          for (int s = a0 + 3; s < min(a1, a0 + 3 + L2PF); ++s)
            asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(src + (size_t)s * W_GB), "r"(W_GB) : "memory");
        }
#endif
#pragma unroll 1
        for (int s = a0; s < a1; ++s) {
          if (lane == 0) {
            mbar_wait(wempty + 8 * ws, wph ^ 1u, 3 + 16 * s);
            mbar_expect_tx(wfull + 8 * ws, W_GB);
            bulk_load(wring + ws * W_STAGE, src + (size_t)s * W_GB, W_GB, wfull + 8 * ws);
          }
          if (++ws == 3) { ws = 0; wph ^= 1u; }
        }
      }
    } else if (warp == 17) {              // x producer
      u32 xs = 0, xph = 0;
      for (int k = 0; k < nseg; ++k) {
        const I2 sg = s_seg[k];
        const int gu = sg.x & 4095, a0 = (sg.x >> 12) & 31, a1 = sg.x >> 17;
        const I2 jb = s_job[gu >> NUSH];
        const int rows = (jb.x >> 8) & 127;
        const u32 npad = (u32)((rows + 7) & ~7);
        const char* src = xa + (size_t)jb.y * 16 * 512;
        const u32 bytes = npad * 512;
        if (lane == 0) {
#ifndef NOXW
          while (ld_acq(xready + gen * 64 + (gu >> NUSH)) < (int)npad) asm volatile("nanosleep.u32 32;");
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
#if WDELAY
    if (nrm == 0) bar_arrive(6, 544);
#endif
    for (int kb = 0; kb < nrm; kb += 4) {
      U4 v[4];
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        v[q] = U4{0u, 0u, 0u, 0u};
        if (kb + q < nrm) {
          const I2 m = s_rm[kb + q];
          if ((m.x >> 12) & 1) {
            const u32* p = x + (size_t)(m.x & 4095) * 2048 + 128 * s_ + 32 * lg + 2 * jx + hh;
            v[q].x = p[0]; v[q].y = p[8]; v[q].z = p[16]; v[q].w = p[24];
          }
        }
      }
#if WDELAY
      if (kb == 0) bar_arrive(6, 544);
#endif
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        if (kb + q < nrm) {
          const I2 m = s_rm[kb + q];
          const int n = (m.x >> 13) & 63, npad = ((m.x >> 19) & 15) * 8, xrow = m.y & 0xFFFF;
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
    const I2 jb = s_job[gu >> NUSH];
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
#define SEG(NT) g1_seg<NT>(fix, fcnt, lst, inter, yout, ssum, nw1, sb, ws, wph, xs, xph, wg, wq, lane, tid, gs, a0, a1, sg.y, gu & (NU - 1), chunk, rows)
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
                     p(self.ws), p(self.ws[64:]), p(self.ws[256:]), p(self.fix), p(self.stat), np.uint64(0), np.uint64(0), np.uint64(0))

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
        W1.dump(src, ["-DSPLIT=2"] + (sys.argv[sys.argv.index("--cflags") + 1].split() if "--cflags" in sys.argv else []), "w02")
        return
    ctx = C.setup()
    sub, mw, dev, sms = ctx["sub"], ctx["mw"], ctx["dev"], ctx["sms"]
    base = ["--std=c++17", "-arch=sm_90a"] + (["-DSTATS"] if "--stats" in sys.argv else []) + (sys.argv[sys.argv.index("--cflags") + 1].split() if "--cflags" in sys.argv else [])
    variants = {"rr": (0, 0, [], 0), "snake": (0, 1, [], 0), "stk": (2, 1, [], 0), "stk0": (2, 0, [], 0),
                "sc6": (2, 0, ["-DSC6=1"], 1), "abl_scale": (2, 0, ["-DABL_SCALE=1"], 0), "abl_dq": (2, 0, ["-DABL_DQ=1"], 0), "abl_both": (2, 0, ["-DABL_DQ=1", "-DABL_SCALE=1"], 0)}
    use = sys.argv[sys.argv.index("--variants") + 1].split(",") if "--variants" in sys.argv else list(variants)
    sc6_available = C.sc6_ok(mw["w13s"])
    print(f"SC6 range check on w13s: {sc6_available}", flush=True)
    if not sc6_available:
        use = [n for n in use if n != "sc6"]
    mods = {n: cp.RawModule(code=src, options=tuple(base + ["-DSPLIT=%d" % variants[n][0], "-DSNAKE=%d" % variants[n][1]] + variants[n][2]))
            for n in use}
    wls = {0: C.repack_wgs(mw["w13q"], mw["w13s"])}
    if sc6_available and any(variants[n][3] for n in use):
        wls[1] = C.repack_wgs(mw["w13q"], mw["w13s"], sc6=True)
    torch.cuda.synchronize()
    runners = {n: Runner(cp, mods[n], variants[n][0], ctx, wls[variants[n][3]], dev) for n in use}
    for n, r in runners.items():
        a = r.k.attributes
        print(f"{n}: regs {a['num_regs']} local {a['local_size_bytes']}", flush=True)
    if "--sc6-fallback" in sys.argv:        # prepare()'s decision: an out-of-range scale byte must select the 8-bit layout
        ws2 = mw["w13s"].clone()
        ids0, start0 = ctx["calib"][128]
        e0 = int(torch.bincount(((ids0.long() - int(start0.item())) % 256)[((ids0.long() - int(start0.item())) % 256) < 32], minlength=32).argmax())
        ws2[e0, 3, 1, 5, 0] = 0x3F          # a valid but out-of-SC6-range E4M3 byte, in the busiest expert
        use6 = C.sc6_ok(ws2)
        print(f"poisoned scale byte 0x3F: sc6_ok -> {use6} (expected False): layout chosen = {'SC6' if use6 else 'SC8 fallback'}", flush=True)
        assert not use6
        mw2 = dict(mw, w13s=ws2)
        ctx2 = dict(ctx, mw=mw2)
        wl2 = C.repack_wgs(mw["w13q"], ws2, sc6=use6)
        r2 = Runner(cp, mods["stk0"], 2, ctx2, wl2, dev)
        ids, start = ctx["calib"][128]
        m = ids.shape[0]
        x = C.make_x(m, dev)
        inp, b = C.route(ctx2, ids, start, x)
        C.production_g1(ctx2, inp, b, 128)()
        torch.cuda.synchronize()
        r2.bind(x, b, m)
        r2()
        torch.cuda.synchronize()
        e = C.compare_inter(r2.inter, b["inter"], b["cnt"], b["lst"], m)
        print(f"fallback run vs production on the poisoned weights: err {e[0]:.1e} mismatch {e[1]} of {e[2]}", flush=True)
        # and what SC6 would have produced (must differ: proves the check is needed)
        r3 = Runner(cp, mods["sc6"], 2, ctx2, C.repack_wgs(mw["w13q"], ws2, sc6=True), dev) if "sc6" in mods else None
        if r3:
            r3.bind(x, b, m)
            r3()
            torch.cuda.synchronize()
            e3 = C.compare_inter(r3.inter, b["inter"], b["cnt"], b["lst"], m)
            print(f"(unchecked SC6 on the same weights: err {e3[0]:.1e}, mismatch {e3[1]})", flush=True)
        return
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
        res = timer.paired(dict({"prod": prod}, **runners), reps=21)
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
              + " | ".join(f"{k} {v[0]:.1f}us x{v[1]:.3f}" for k, v in sm.items()) + f" | best {mb / min(v[0] for k, v in sm.items() if k != 'prod'):.2f} TB/s", flush=True)
        for t in msg:
            print("   ", t, flush=True)


if __name__ == "__main__":
    main()
