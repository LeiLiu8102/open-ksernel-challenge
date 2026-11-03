"""W07: thin-unit persistent MoE kernel for T <= 32 (spec 1b), own implementation. G1 (gate/up, SiLU*up) and G2 (down, y*gs*(1+w), sum of squares).

Unit = (job <= 8 routes of one expert, one 16-row tile) x the whole K = 4096: 32,768 B of 4-bit codes + 4,096 B of scales stored
contiguously (36,864 B, `repack_skinny`, a lossless permutation of production's packed bank), one TMA bulk copy into a 3-slot ring.
8 compute warps own 512 K each (32 k16 steps): W is decoded into the mma.sync m16n8k16 A fragment (one 32-bit code word = 8 weights per
lane and k16 step, production's decode formulas), x of the job (<= 8 tokens x the warp's 512 K) sits in 64 registers as the B fragments
and is reloaded only when the job (or the phase) changes. At the end of a unit each warp writes its 16 x 8 fp32 partial to a shared
buffer (4-deep ring, mbarriers); a helper warp (9th warp) issues the TMA copies and runs the epilogue (fixed-order sum over the 8 warps,
deterministic): G1 writes bf16 SiLU(gate*gs)*up*gs into production's `inter[route][4096]`, G2 writes y and the per-route sum of squares.
W10: default build = dynamic unit queue (see DYN below; `-DSTATIC=1` = the W07 schedule described next): units [all G1 job-major, all G2 job-major] taken from
one global atomic counter by a claimer warp (first NSLOT units static), a stager warp (`-DXPF=1`) bulk-copies the next job's x into shared memory, a flusher
warp does the G1 release fence + done[job] count (a fence stalls ~2 us under load and must not stall the TMA producer).
Schedule of the STATIC build: CTA c takes the contiguous G1 units [c*U1/G, (c+1)*U1/G) (job-major, so one x load per job and phase), then the contiguous G2
units likewise; a G2 job waits for done[job] >= 512 (every G1 tile of the job published by the helper warps, one release per CTA and job).
All G1 units precede all G2 units in every CTA's list, so no wait can be circular (1 CTA/SM, grid = SM count).

    OKC_WS=decode-w07 tools/h100/run.sh --lock python muse_decode_layer/dev/wgs_skinny.py [--cases b1q1s,...] [--cflags "-DG2=0 ..."]
"""
import statistics
import sys

try:
    import numpy as np
    import torch
except ImportError:
    np = torch = None

sys.path.insert(0, "muse_decode_layer/dev")
import wgs_common as C  # noqa: E402
import wgs_g1s as S  # noqa: E402

HELP = S.BODY.split("// one segment (stages")[0]

SKINNY = r"""
#ifndef G2
#define G2 1          // 0: G1-only kernel (gate 1)
#endif
#ifndef NOCOMP
#define NOCOMP 0
#endif
#ifndef L2PF
#define L2PF 0        // G2 units (per CTA) whose W is prefetched into L2 once the last G1 unit has been issued
#endif
#ifndef NOWAIT
#define NOWAIT 0     // ablation (wrong output): G2 does not wait for G1
#endif
#ifndef NSLOT
#define NSLOT 3
#endif
#ifndef NSET
#define NSET 1        // n8 token sets per job: 1 = jobs of <= 8 routes, 2 = jobs of <= 16 routes (second x set in registers)
#endif
#define JTOK (8 * NSET)
#define NB 4          // partial-sum buffers
#define PBS (4096 * NSET)
#define UB 36864u
#define NCW 8
__device__ __forceinline__ u32 mbar_test(u32 a, u32 parity) {
  u32 ok;
  asm volatile("{\n.reg .pred P1;\nmbarrier.test_wait.parity.shared::cta.b64 P1, [%1], %2;\nselp.u32 %0, 1, 0, P1;\n}\n"
               : "=r"(ok) : "r"(a), "r"(parity) : "memory");
  return ok;
}
__device__ __forceinline__ void mma16816(float* d, u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ U4 ld_nc4(const void* p) {
  U4 r;
  asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
  return r;
}
__device__ __forceinline__ U4 ld_cg4(const void* p) {
  U4 r;
  asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
  return r;
}
__device__ __forceinline__ void sts64(u32 a, u32 x, u32 y) { asm volatile("st.shared.v2.u32 [%0], {%1, %2};" :: "r"(a), "r"(x), "r"(y) : "memory"); }
__device__ __forceinline__ void sts32(u32 a, float v) { asm volatile("st.shared.f32 [%0], %1;" :: "r"(a), "f"(v) : "memory"); }
__device__ __forceinline__ float lds_f(u32 a) {
  float r;
  asm volatile("ld.shared.f32 %0, [%1];" : "=f"(r) : "r"(a) : "memory");
  return r;
}
// unit k of this CTA -> (phase, job, tile): G1 units a1.., then G2 units a2..
__device__ __forceinline__ void unit_info(int k, int n1, int a1, int a2, int& ph, int& job, int& tile) {
  if (k < n1) { const int u = a1 + k; ph = 1; job = u >> 9; tile = u & 511; }
  else { const int v = a2 + k - n1; ph = 2; job = v >> 8; tile = v & 255; }
}

__device__ __forceinline__ int ldv(const int* p) { return *(const volatile int*)p; }
__device__ __forceinline__ void stv(int* p, int v) { *(volatile int*)p = v; }
__device__ __forceinline__ float ldcg_f(const float* p) {
  float r;
  asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(r) : "l"(p));
  return r;
}
__device__ __forceinline__ u32 f2bf2_(float lo, float hi) {
  u32 r;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}
#ifndef FIN
#define FIN 0          // 1: finalize (normalise + weighted sum of the token's routes) folded into the kernel: per-job G2 counters, token items after the units (W11)
#endif
// W11 finalize phase, run by the 256 compute threads of a CTA after their units: one token per item (claimed with an atomic), a token waits for the G2 counts of the
// jobs holding its routes (s_rj[route] = job, -1 if not local), the thread owns 16 columns; same arithmetic and order as finalize_kernel (bit-identical to it).
__device__ __forceinline__ void fin_phase(int tid, int M, int* s_rj, int* s_ft, int* ctr2, const int* done2, const float* tw, const float* ssum,
                                          const float* yout, u16* out) {
  while (true) {
    if (tid == 0) stv(s_ft, atomicAdd(ctr2, 1));
    bar_sync(1, 256);
    const int tok = ldv(s_ft);
    bar_sync(1, 256);
    if (tok >= M) break;
    if (tid < 8) {
      const int j = s_rj[tok * 8 + tid];
      if (j >= 0) { while (ld_acq(done2 + j) < 256) asm volatile("nanosleep.u32 32;"); }
    }
    bar_sync(1, 256);
    const int c0 = tid * 16;
    float acc[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) acc[i] = 0.f;
    for (int sl = 0; sl < 8; ++sl) {
      const int pr = tok * 8 + sl;
      if (s_rj[pr] >= 0) {
        const float coef = tw[pr] * rsqrtf(ldcg_f(ssum + pr) * (1.f / 4096.f) + 1e-8f);
        const float* yr = yout + (size_t)pr * 4096 + c0;
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          const F4 v = ldcg4(yr + 4 * q);
          acc[4 * q] += coef * v.x; acc[4 * q + 1] += coef * v.y; acc[4 * q + 2] += coef * v.z; acc[4 * q + 3] += coef * v.w;
        }
      }
    }
    U4 o0, o1;
    o0.x = f2bf2_(acc[0], acc[1]);   o0.y = f2bf2_(acc[2], acc[3]);
    o0.z = f2bf2_(acc[4], acc[5]);   o0.w = f2bf2_(acc[6], acc[7]);
    o1.x = f2bf2_(acc[8], acc[9]);   o1.y = f2bf2_(acc[10], acc[11]);
    o1.z = f2bf2_(acc[12], acc[13]); o1.w = f2bf2_(acc[14], acc[15]);
    U4* op = (U4*)(out + (size_t)tok * 4096 + c0);
    op[0] = o0;
    op[1] = o1;
  }
}
extern "C" __global__ void __launch_bounds__(288, 1) wgs_skinny(
    const char* __restrict__ wl1, const char* __restrict__ wl2, const float* __restrict__ gsc1, const float* __restrict__ gsc2,
    const int* __restrict__ cnt, const int* __restrict__ list, const u16* __restrict__ x, int M, u16* inter, int* ws_,
    float* yout, float* ssum, const float* __restrict__ nw1, long long* stat, const float* __restrict__ tw, u16* __restrict__ out) {
#ifdef STATS
  const long long t0s = gtimer();
#endif
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int G = gridDim.x, bid = blockIdx.x;
  const u32 sb = (smem_u32(dsm) + 127u) & ~127u;
  const u32 redb = sb + NSLOT * UB, bars = redb + NB * PBS;
  const u32 bfull = bars, bempty = bars + 8 * NSLOT, pfull = bempty + 8 * NSLOT, pempty = pfull + 8 * NB, nwbar = pempty + 8 * NB;
  const u32 nwb = bars + 256;       // 16 KB copy of nw1 (G2 epilogue)
  __shared__ int s_job[96];
  __shared__ int s_J, s_gen;
  __shared__ int s_pp[64 * JTOK];     // route slot of (job, token), -1 past the job's rows; written by compute warp 0 at the job switch
  __shared__ int s_rj[256];           // FIN: job of route p, -1 if not local
  __shared__ int s_ft;
  if (tid == 0) {
    for (int i = 0; i < NSLOT; ++i) { mbar_init(bfull + 8 * i, 1); mbar_init(bempty + 8 * i, NCW); }
    for (int i = 0; i < NB; ++i) { mbar_init(pfull + 8 * i, NCW); mbar_init(pempty + 8 * i, 1); }
    mbar_init(nwbar, 1);
    fence_barrier_init();
  }
  asm volatile("griddepcontrol.wait;" ::: "memory");          // PDL launch (in-layer): everything below reads the predecessors' results; no-op in a plain launch
#if !NOLD
  asm volatile("griddepcontrol.launch_dependents;" :::);
#endif
  if (warp == 0) {
    int gen = 0;
    if (lane == 0) gen = ld_cg(ws_) >= G ? 1 : 0;
    gen = __shfl_sync(FULL, gen, 0);
    for (int i = lane; i < 128; i += 32) ws_[64 + (1 - gen) * 128 + i] = 0;
    const int c = ld_cg(cnt + lane);
    const int nch = (c + JTOK - 1) / JTOK;
    int pj = nch;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int a = __shfl_up_sync(FULL, pj, o);
      if (lane >= o) pj += a;
    }
    const int J = __shfl_sync(FULL, pj, 31);
    for (int ch = 0; ch < nch; ++ch) s_job[pj - nch + ch] = lane | (ch << 5) | (min(JTOK, c - JTOK * ch) << 8);
    if (lane == 0) { s_J = J; s_gen = gen; }
  }
  __syncthreads();
  const int J = s_J, gen = s_gen;
  int* done = ws_ + 64 + gen * 128;
  const int U1 = 512 * J, U2 = 256 * J;
  const int a1 = (bid * U1) / G, b1 = ((bid + 1) * U1) / G;
  const int n1 = b1 - a1;
#if G2
  const int a2 = (bid * U2) / G, b2 = ((bid + 1) * U2) / G;
  const int nunits = n1 + (b2 - a2);
#else
  const int a2 = 0;
  const int nunits = n1;
#endif
#ifdef STATS
  if (tid == 0) { stat[bid * 128] = t0s; stat[bid * 128 + 1] = gtimer(); stat[bid * 128 + 3] = nunits; stat[bid * 128 + 4] = n1; }
#endif
  if (warp < NCW) {
    // ------------------------------------------------------------------------------------------ compute warps
    const int g = lane >> 2, t = lane & 3;
    u32 xr[64];
    const u32 x1b = nwb + 16384 + warp * 8192 + lane * 8;    // set 1 of the job in shared memory, private to the lane: [pair 32][lane 32][8 B]
    int cur_job = -1, cur_ph = 0;
    bool two = false;
    u32 rs = 0, rph = 0;
    for (int k = 0; k < nunits; ++k) {
      int ph, job, tile;
      unit_info(k, n1, a1, a2, ph, job, tile);
      if (job != cur_job || ph != cur_ph) {
        cur_job = job; cur_ph = ph;
        const int jv = s_job[job];
        const int e = jv & 31, chunk = (jv >> 5) & 7, rows = jv >> 8;
        two = rows > 8;
        if (ph == 2) {
#if !NOWAIT
          if (lane == 0) { while (ld_acq(done + job) < 512) asm volatile("nanosleep.u32 32;"); }
#endif
          __syncwarp();
        }
#pragma unroll
        for (int st = 0; st < NSET; ++st) {
          int p = -1;
          if (g + 8 * st < rows) p = list[(size_t)e * M + JTOK * chunk + g + 8 * st];
          if (warp == 0 && t == 0) s_pp[job * JTOK + 8 * st + g] = p;
          if (st == 1 && rows <= 8) break;
          const u16* src = (ph == 1 ? x + (size_t)(p >> 3) * 4096 : inter + (size_t)p * 4096) + warp * 512 + 16 * t;
#pragma unroll
          for (int lg = 0; lg < 8; ++lg) {
            U4 a = U4{0u, 0u, 0u, 0u}, b = a;
            if (p >= 0) {
              a = ld_cg4(src + 64 * lg); b = ld_cg4(src + 64 * lg + 8);
            }
            if (st == 0) {
              xr[8 * lg] = a.x; xr[8 * lg + 1] = a.y; xr[8 * lg + 2] = a.z; xr[8 * lg + 3] = a.w;
              xr[8 * lg + 4] = b.x; xr[8 * lg + 5] = b.y; xr[8 * lg + 6] = b.z; xr[8 * lg + 7] = b.w;
            } else {
              sts64(x1b + (4 * lg) * 256, a.x, a.y); sts64(x1b + (4 * lg + 1) * 256, a.z, a.w);
              sts64(x1b + (4 * lg + 2) * 256, b.x, b.y); sts64(x1b + (4 * lg + 3) * 256, b.z, b.w);
            }
          }
        }
      }
      mbar_wait(bfull + 8 * rs, rph, 1);
#ifdef STATS
      if (tid == 0 && k < 40) stat[bid * 128 + 48 + k] = gtimer();
#endif
      const u32 slot = sb + rs * UB;
      u32 cw[32];
#pragma unroll
      for (int gi = 0; gi < 8; ++gi) {
        const U4 v = lds128(slot + (warp * 8 + gi) * 512 + lane * 16);
        cw[4 * gi] = v.x; cw[4 * gi + 1] = v.y; cw[4 * gi + 2] = v.z; cw[4 * gi + 3] = v.w;
      }
      const U4 sc = lds128(slot + 32768 + warp * 512 + lane * 16);
      __syncwarp();
      if (lane == 0) mbar_arrive(bempty + 8 * rs);
      if (++rs == NSLOT) { rs = 0; rph ^= 1u; }
      float d0[4 * NSET], d1[4 * NSET];
#pragma unroll
      for (int i = 0; i < 4 * NSET; ++i) { d0[i] = 0.f; d1[i] = 0.f; }
#if NOCOMP      // ablation (wrong output): transport only, the codes are loaded from smem and summed
#pragma unroll
      for (int i = 0; i < 32; ++i) d0[i & 3] += (float)(cw[i] & 7u) + (float)(xr[2 * i] & 1u);
#else
#pragma unroll
      for (int gi = 0; gi < 8; ++gi) {
        const u32 sw = (gi < 2) ? sc.x : (gi < 4) ? sc.y : (gi < 6) ? sc.z : sc.w;
        const u32 s_lo = prmt0(sw, (gi & 1) ? 0x4242u : 0x4040u) * 16u + 0x70007000u;
        const u32 s_hi = prmt0(sw, (gi & 1) ? 0x4343u : 0x4141u) * 16u + 0x70007000u;
#pragma unroll
        for (int jx = 0; jx < 4; ++jx) {
          u32 q = cw[4 * gi + jx];
          pin(q);
          const u32 a0 = bmul(q & 0x81C081C0u, s_lo);
          const u32 a1_ = bmul((q << 3) & 0x81C081C0u, s_hi);
          const u32 a2_ = bmul(((q << 6) & 0x01C001C0u) | ((q << 2) & 0x80008000u), s_lo);
          const u32 a3 = bmul(((q >> 3) & 0x01C001C0u) | ((q << 1) & 0x80008000u), s_hi);
          mma16816((jx & 1) ? d1 : d0, a0, a1_, a2_, a3, xr[8 * gi + 2 * jx], xr[8 * gi + 2 * jx + 1]);
#if NSET == 2
          if (two) {
            u32 b0, b1;
            lds64(x1b + (4 * gi + jx) * 256, b0, b1);
            mma16816((jx & 1) ? d1 + 4 : d0 + 4, a0, a1_, a2_, a3, b0, b1);
          }
#endif
        }
      }
#endif
      const int bi = k & (NB - 1);
      mbar_wait(pempty + 8 * bi, ((k / NB) & 1) ^ 1u, 2);
      const u32 pb = redb + bi * PBS + (warp * 4 * NSET * 32 + lane) * 4;
#pragma unroll
      for (int j = 0; j < 4 * NSET; ++j) {
        if (j < 4 || two) sts32(pb + j * 128, d0[j] + d1[j]);
      }
      __syncwarp();
      if (lane == 0) mbar_arrive(pfull + 8 * bi);
    }
#if FIN
    for (int i = tid; i < 256; i += 256) s_rj[i] = -1;
    bar_sync(1, 256);
    for (int i = tid; i < J * 8; i += 256) {
      const int jv = s_job[i >> 3];
      const int tk = i & 7;
      const int pr = tk < (jv >> 8) ? list[(size_t)(jv & 31) * M + JTOK * ((jv >> 5) & 7) + tk] : -1;
      if (pr >= 0) s_rj[pr] = i >> 3;
    }
    bar_sync(1, 256);
    fin_phase(tid, M, s_rj, &s_ft, done + 126, done + 64, tw, ssum, yout, out);
#endif
  } else {
    // ------------------------------------------------------------------------------------------ helper warp: TMA issue + epilogue
    const int g = lane >> 2, t = lane & 3;
    int ik = 0, ek = 0, seg_cnt = 0;
    u32 is = 0, iph = 0;
    int ej = -1, eph = 0, e = 0, rows = 0;
    bool nw_wait = true;
    float gs = 0.f;
    float gs1_l = 0.f, gs2_l = 0.f;
    if (lane == 0 && G2) {
      mbar_expect_tx(nwbar, 16384u);
      bulk_load(nwb, nw1, 16384u, nwbar);
    }
    asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(gs1_l) : "l"(gsc1 + lane));
#if G2
    asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(gs2_l) : "l"(gsc2 + lane));
#endif
    while (ek < nunits) {
      if (ik < nunits) {
        u32 ok = 0;
        if (lane == 0) ok = mbar_test(bempty + 8 * is, iph ^ 1u);
        ok = __shfl_sync(FULL, ok, 0);
        if (ok) {
          if (lane == 0) {
            int ph, job, tile;
            unit_info(ik, n1, a1, a2, ph, job, tile);
            const int ee = s_job[job] & 31;
            const char* src = ph == 1 ? wl1 + ((size_t)ee * 512 + tile) * UB : wl2 + ((size_t)ee * 256 + tile) * UB;
#ifdef STATS
            if (ik < 40) stat[bid * 128 + 8 + ik] = gtimer();
#endif
            mbar_expect_tx(bfull + 8 * is, UB);
            bulk_load(sb + is * UB, src, UB, bfull + 8 * is);
          }
#if G2 && L2PF
          if (ik == n1 - 1 && lane == 0) {
            for (int q = n1; q < nunits && q < n1 + L2PF; ++q) {
              int ph3, job3, tile3;
              unit_info(q, n1, a1, a2, ph3, job3, tile3);
              const char* src3 = wl2 + ((size_t)(s_job[job3] & 31) * 256 + tile3) * UB;
              asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(src3), "r"(UB) : "memory");
            }
          }
#endif
          ++ik;
          if (++is == NSLOT) { is = 0; iph ^= 1u; }
        }
      }
      const int bi = ek & (NB - 1);
      if (mbar_test(pfull + 8 * bi, (ek / NB) & 1)) {
        int ph, job, tile;
        unit_info(ek, n1, a1, a2, ph, job, tile);
        if (job != ej || ph != eph) {
          ej = job; eph = ph;
          e = s_job[job] & 31;
          rows = s_job[job] >> 8;
          gs = __shfl_sync(FULL, ph == 1 ? gs1_l : gs2_l, e);
        }
        float w0 = 0.f, w1 = 0.f;
#if G2
        if (ph == 2) {
          if (nw_wait) { mbar_wait(nwbar, 0, 3); nw_wait = false; }
          w0 = lds_f(nwb + (tile * 16 + g) * 4) * gs; w1 = lds_f(nwb + (tile * 16 + 8 + g) * 4) * gs;
        }
#endif
        const u32 rb = redb + bi * PBS + lane * 4;
#pragma unroll
        for (int st = 0; st < NSET; ++st) {
          if (st == 1 && rows <= 8) break;
          float gate[2] = {0.f, 0.f}, up[2] = {0.f, 0.f};
#pragma unroll
          for (int w = 0; w < NCW; ++w) {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
              gate[h] += lds_f(rb + ((w * NSET + st) * 4 + h) * 128);
              up[h] += lds_f(rb + ((w * NSET + st) * 4 + 2 + h) * 128);
            }
          }
          const int pp[2] = {s_pp[job * JTOK + 8 * st + 2 * t], s_pp[job * JTOK + 8 * st + 2 * t + 1]};
          if (ph == 1) {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
              if (pp[h] >= 0) {
                const float gt = gate[h] * gs, upv = up[h] * gs;
                const float hv = gt / (1.f + __expf(-gt)) * upv;
                inter[(size_t)pp[h] * 4096 + tile * 8 + g] = f2bf(hv);
              }
            }
          }
#if G2
          else {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
              const float z0 = gate[h] * w0, z1 = up[h] * w1;
              float sq = z0 * z0 + z1 * z1;
              if (pp[h] >= 0) {
                yout[(size_t)pp[h] * 4096 + tile * 16 + g] = z0;
                yout[(size_t)pp[h] * 4096 + tile * 16 + 8 + g] = z1;
              }
              sq += __shfl_xor_sync(FULL, sq, 4);
              sq += __shfl_xor_sync(FULL, sq, 8);
              sq += __shfl_xor_sync(FULL, sq, 16);
              if (g == 0 && pp[h] >= 0) red_add(ssum + pp[h], sq);
            }
          }
#endif
        }
        __syncwarp();
        if (lane == 0) mbar_arrive(pempty + 8 * bi);
        if (ph == 1) {
          ++seg_cnt;
          int ph2, job2, tile2;
          unit_info(ek + 1, n1, a1, a2, ph2, job2, tile2);
          if (ek + 1 == n1 || job2 != job) {
            if (lane == 0) { fence_gpu(); red_rlx(done + job, seg_cnt); }
            seg_cnt = 0;
          }
        }
#if FIN
        else {
          ++seg_cnt;
          int ph2, job2, tile2;
          unit_info(ek + 1, n1, a1, a2, ph2, job2, tile2);
          if (ek + 1 == nunits || job2 != job) {
            if (lane == 0) { fence_gpu(); red_rlx(done + 64 + job, seg_cnt); }
            seg_cnt = 0;
          }
        }
#endif
#ifdef STATS
        if (lane == 0 && ek < 40) stat[bid * 128 + 88 + ek] = gtimer();
#endif
        ++ek;
      }
    }
#ifdef STATS
    if (lane == 0) stat[bid * 128 + 2] = gtimer();
#endif
    if (lane == 0) atomicInc((unsigned*)ws_, 2 * G - 1);
  }
}
"""

# ---------------------------------------------------------------------------------------------------------- W10: dynamic unit queue
DYN = r"""
#ifndef XPF
#define XPF 1          // 1: a stager warp bulk-copies the next job's x slice (64 KB per CTA) into shared memory while the current job streams
#endif                 // 0: compute warps load x from global at every job change
#ifndef GRAB
#define GRAB 1         // units per global claim
#endif
#ifndef QLEAD
#define QLEAD 2        // claimed but not yet issued units the claimer keeps ahead of the TMA producer (>= GRAB)
#endif
#if NSET != 1
#error "dynamic queue: NSET must be 1"
#endif
#define NWD (11 + XPF)   // 8 compute warps, helper, claimer, [stager], flusher
#define NTHR_D (32 * NWD)
#define XWS 8320u      // shared memory per compute warp for the staged x: 8 token rows of 1024 B padded to 1040 B (conflict-free LDS.128)
__device__ __forceinline__ int lda_cta(int* p) {      // acquire / release at CTA scope on shared memory (no full fence)
  int v;
  asm volatile("ld.acquire.cta.shared::cta.s32 %0, [%1];" : "=r"(v) : "r"(smem_u32(p)) : "memory");
  return v;
}
__device__ __forceinline__ void str_cta(int* p, int v) {
  asm volatile("st.release.cta.shared::cta.s32 [%0], %1;" :: "r"(smem_u32(p)), "r"(v) : "memory");
}
__device__ __forceinline__ void udec(int u, int U1, int& ph, int& job, int& tile) {
  if (u < U1) { ph = 1; job = u >> 9; tile = u & 511; }
  else { const int v = u - U1; ph = 2; job = v >> 8; tile = v & 255; }
}
extern "C" __global__ void __launch_bounds__(NTHR_D, 1) wgs_skinny(
    const char* __restrict__ wl1, const char* __restrict__ wl2, const float* __restrict__ gsc1, const float* __restrict__ gsc2,
    const int* __restrict__ cnt, const int* __restrict__ list, const u16* __restrict__ x, int M, u16* inter, int* ws_,
    float* yout, float* ssum, const float* __restrict__ nw1, long long* stat, const float* __restrict__ tw, u16* __restrict__ out) {
#ifdef STATS
  const long long t0s = gtimer();
#endif
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int G = gridDim.x, bid = blockIdx.x;
  const u32 sb = (smem_u32(dsm) + 127u) & ~127u;
  const u32 redb = sb + NSLOT * UB, bars = redb + NB * 4096u;
  const u32 bfull = bars, bempty = bars + 8 * NSLOT, pfull = bempty + 8 * NSLOT, pempty = pfull + 8 * NB, nwbar = pempty + 8 * NB;
  const u32 xfull = nwbar + 8, xempty = nwbar + 16;
  const u32 nwb = bars + 256;       // 16 KB copy of nw1 (G2 epilogue)
  const u32 xst = nwb + 16384;      // staged x of the next job (XPF)
  __shared__ int s_job[96];
  __shared__ int s_J, s_gen;
  __shared__ int s_pp[64 * 8];        // route slot of (job, token), -1 past the job's rows; filled at start by the claimer warp
  __shared__ int s_u[16];             // unit ids in claim order (ring); -1 = end of the queue
  __shared__ int s_fq[16];            // flush requests (count << 7 | job; -1 = end) from the helper to the flusher warp
  __shared__ int s_fn, s_fd;          // requests pushed / completed
  __shared__ int s_rj[256];           // job of route p (token * 8 + slot), -1 if not local (FIN)
  __shared__ int s_ft;                // token claimed for the finalize phase
  __shared__ int s_cl, s_ik, s_ppr;   // claimed count (written by the claimer), issued count (written by the TMA producer), s_pp filled flag
  if (tid == 0) {
    for (int i = 0; i < NSLOT; ++i) { mbar_init(bfull + 8 * i, 1); mbar_init(bempty + 8 * i, NCW); }
    for (int i = 0; i < NB; ++i) { mbar_init(pfull + 8 * i, NCW); mbar_init(pempty + 8 * i, 1); }
    mbar_init(nwbar, 1);
    mbar_init(xfull, 1);
    mbar_init(xempty, NCW);
    s_cl = 0; s_ik = 0; s_ppr = 0; s_fn = 0; s_fd = 0;
    fence_barrier_init();
  }
  asm volatile("griddepcontrol.wait;" ::: "memory");          // PDL launch (in-layer): everything below reads the predecessors' results; no-op in a plain launch
#if !NOLD
  asm volatile("griddepcontrol.launch_dependents;" :::);
#endif
  if (warp == 0) {
    int gen = 0;
    if (lane == 0) gen = ld_cg(ws_) >= G ? 1 : 0;
    gen = __shfl_sync(FULL, gen, 0);
    for (int i = lane; i < 128; i += 32) ws_[64 + (1 - gen) * 128 + i] = 0;     // the other generation's done[] and queue counter (index 127)
    const int c = ld_cg(cnt + lane);
    const int nch = (c + 7) / 8;
    int pj = nch;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int a = __shfl_up_sync(FULL, pj, o);
      if (lane >= o) pj += a;
    }
    const int J = __shfl_sync(FULL, pj, 31);
    for (int ch = 0; ch < nch; ++ch) s_job[pj - nch + ch] = lane | (ch << 5) | (min(8, c - 8 * ch) << 8);
    if (lane == 0) { s_J = J; s_gen = gen; }
  }
  __syncthreads();
  const int J = s_J, gen = s_gen;
  int* done = ws_ + 64 + gen * 128;
  int* ctr = done + 127;
  int* ctr2 = done + 126;               // finalize token counter
  int* done2 = done + 64;               // G2 tile counts per job (FIN)
  const int U1 = 512 * J;
#if G2
  const int total = U1 + 256 * J;
#else
  const int total = U1;
#endif
#ifdef STATS
  if (tid == 0) { stat[bid * 128] = t0s; stat[bid * 128 + 1] = gtimer(); }
#endif
  if (warp < NCW) {
    // ------------------------------------------------------------------------------------------ compute warps
    const int g = lane >> 2, t = lane & 3;
    u32 xr[64];
    int cur_key = -1;
    u32 xph = 0, rs = 0, rph = 0;
    bool ppok = false;
    int cl = 0;
    for (int k = 0;; ++k) {
      while (cl <= k) cl = lda_cta(&s_cl);
      const int u = ldv(&s_u[k & 15]);
      if (u < 0) break;
      int ph, job, tile;
      udec(u, U1, ph, job, tile);
      const int key = ph == 1 ? job : 128 + job;
      if (key != cur_key) {
        const bool first = cur_key < 0;      // the first job's x is loaded directly (list -> x) in parallel with the first TMA; later jobs come from the stager (XPF)
        cur_key = key;
        int p;
        if (first) {
          const int jv = s_job[job];
          p = g < (jv >> 8) ? list[(size_t)(jv & 31) * M + 8 * ((jv >> 5) & 7) + g] : -1;
        } else {
          if (!ppok) { while (!lda_cta(&s_ppr)) { } ppok = true; }
          p = s_pp[job * 8 + g];
        }
#if XPF
        if (!first) {
          mbar_wait(xfull, xph, 5);
          xph ^= 1u;
          const u32 xb = xst + warp * XWS + g * 1040 + 32 * t;
#pragma unroll
          for (int lg = 0; lg < 8; ++lg) {
            U4 a = U4{0u, 0u, 0u, 0u}, b = a;
            if (p >= 0) { a = lds128(xb + 128 * lg); b = lds128(xb + 128 * lg + 16); }
            xr[8 * lg] = a.x; xr[8 * lg + 1] = a.y; xr[8 * lg + 2] = a.z; xr[8 * lg + 3] = a.w;
            xr[8 * lg + 4] = b.x; xr[8 * lg + 5] = b.y; xr[8 * lg + 6] = b.z; xr[8 * lg + 7] = b.w;
          }
          __syncwarp();
          if (lane == 0) mbar_arrive(xempty);
        } else
#endif
        {
#if !NOWAIT
          if (ph == 2) { if (lane == 0) { while (ld_acq(done + job) < 512) asm volatile("nanosleep.u32 32;"); } }
#endif
          __syncwarp();
          const u16* src = (ph == 1 ? x + (size_t)(p >> 3) * 4096 : inter + (size_t)p * 4096) + warp * 512 + 16 * t;
#pragma unroll
          for (int lg = 0; lg < 8; ++lg) {
            U4 a = U4{0u, 0u, 0u, 0u}, b = a;
            if (p >= 0) { a = ld_cg4(src + 64 * lg); b = ld_cg4(src + 64 * lg + 8); }
            xr[8 * lg] = a.x; xr[8 * lg + 1] = a.y; xr[8 * lg + 2] = a.z; xr[8 * lg + 3] = a.w;
            xr[8 * lg + 4] = b.x; xr[8 * lg + 5] = b.y; xr[8 * lg + 6] = b.z; xr[8 * lg + 7] = b.w;
          }
        }
      }
      mbar_wait(bfull + 8 * rs, rph, 1);
#ifdef STATS
      if (tid == 0 && k < 40) stat[bid * 128 + 48 + k] = gtimer();
#endif
      const u32 slot = sb + rs * UB;
      u32 cw[32];
#pragma unroll
      for (int gi = 0; gi < 8; ++gi) {
        const U4 v = lds128(slot + (warp * 8 + gi) * 512 + lane * 16);
        cw[4 * gi] = v.x; cw[4 * gi + 1] = v.y; cw[4 * gi + 2] = v.z; cw[4 * gi + 3] = v.w;
      }
      const U4 sc = lds128(slot + 32768 + warp * 512 + lane * 16);
      __syncwarp();
      if (lane == 0) mbar_arrive(bempty + 8 * rs);
      if (++rs == NSLOT) { rs = 0; rph ^= 1u; }
      float d0[4], d1[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) { d0[i] = 0.f; d1[i] = 0.f; }
#if NOCOMP      // ablation (wrong output): transport only, the codes are loaded from smem and summed
#pragma unroll
      for (int i = 0; i < 32; ++i) d0[i & 3] += (float)(cw[i] & 7u) + (float)(xr[2 * i] & 1u);
#else
#pragma unroll
      for (int gi = 0; gi < 8; ++gi) {
        const u32 sw = (gi < 2) ? sc.x : (gi < 4) ? sc.y : (gi < 6) ? sc.z : sc.w;
        const u32 s_lo = prmt0(sw, (gi & 1) ? 0x4242u : 0x4040u) * 16u + 0x70007000u;
        const u32 s_hi = prmt0(sw, (gi & 1) ? 0x4343u : 0x4141u) * 16u + 0x70007000u;
#pragma unroll
        for (int jx = 0; jx < 4; ++jx) {
          u32 q = cw[4 * gi + jx];
          pin(q);
          const u32 a0 = bmul(q & 0x81C081C0u, s_lo);
          const u32 a1_ = bmul((q << 3) & 0x81C081C0u, s_hi);
          const u32 a2_ = bmul(((q << 6) & 0x01C001C0u) | ((q << 2) & 0x80008000u), s_lo);
          const u32 a3 = bmul(((q >> 3) & 0x01C001C0u) | ((q << 1) & 0x80008000u), s_hi);
          mma16816((jx & 1) ? d1 : d0, a0, a1_, a2_, a3, xr[8 * gi + 2 * jx], xr[8 * gi + 2 * jx + 1]);
        }
      }
#endif
      const int bi = k & (NB - 1);
      mbar_wait(pempty + 8 * bi, ((k / NB) & 1) ^ 1u, 2);
      const u32 pb = redb + bi * 4096u + (warp * 4 * 32 + lane) * 4;
#pragma unroll
      for (int j = 0; j < 4; ++j) sts32(pb + j * 128, d0[j] + d1[j]);
      __syncwarp();
#if defined(STATS2)
      if (tid == 0 && k < 40) stat[bid * 128 + 8 + k] = gtimer();
#endif
      if (lane == 0) mbar_arrive(pfull + 8 * bi);
    }
#if FIN
    if (!ppok) { while (!lda_cta(&s_ppr)) { } ppok = true; }
    fin_phase(tid, M, s_rj, &s_ft, ctr2, done2, tw, ssum, yout, out);
#endif
  } else if (warp == NCW) {
    // ------------------------------------------------------------------------------------------ helper warp: TMA issue + epilogue
    const int g = lane >> 2, t = lane & 3;
    int ik = 0, ek = 0, seg_cnt = 0, n1c = 0;
    u32 is = 0, iph = 0;
    int ej = -1, e = 0;
    bool fin = false, nw_wait = true, ppok = false;
    int cl = 0, fn = 0;
    float gs = 0.f;
    float gs1_l = 0.f, gs2_l = 0.f;
    if (lane == 0 && G2) {
      mbar_expect_tx(nwbar, 16384u);
      bulk_load(nwb, nw1, 16384u, nwbar);
    }
    asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(gs1_l) : "l"(gsc1 + lane));
#if G2
    asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(gs2_l) : "l"(gsc2 + lane));
#endif
    while (!fin || ek < ik) {
      if (!fin) {
        u32 st = 0;       // 1: a unit was issued, 2: end of the queue
        if (lane == 0 && (cl > ik || (cl = lda_cta(&s_cl)) > ik)) {
          const int u = ldv(&s_u[ik & 15]);
          if (u < 0) st = 2;
          else if (mbar_test(bempty + 8 * is, iph ^ 1u)) {
            int ph, job, tile;
            udec(u, U1, ph, job, tile);
            const int ee = s_job[job] & 31;
            const char* src = ph == 1 ? wl1 + ((size_t)ee * 512 + tile) * UB : wl2 + ((size_t)ee * 256 + tile) * UB;
#if defined(STATS) && !defined(STATS2)
            if (ik < 40) stat[bid * 128 + 8 + ik] = gtimer();
#endif
            mbar_expect_tx(bfull + 8 * is, UB);
            bulk_load(sb + is * UB, src, UB, bfull + 8 * is);
            stv(&s_ik, ik + 1);
            st = 1;
          }
        }
        st = __shfl_sync(FULL, st, 0);
        if (st == 1) { ++ik; if (++is == NSLOT) { is = 0; iph ^= 1u; } }
        else if (st == 2) fin = true;
      }
      if (ek < ik) {
        const int bi = ek & (NB - 1);
        u32 pr = 0;
        if (lane == 0) pr = mbar_test(pfull + 8 * bi, (ek / NB) & 1);
        pr = __shfl_sync(FULL, pr, 0);
        if (pr) {
          if (!ppok) { while (!lda_cta(&s_ppr)) { } ppok = true; }
          const int u = ldv(&s_u[ek & 15]);
          int ph, job, tile;
          udec(u, U1, ph, job, tile);
          const int key = ph == 1 ? job : 128 + job;
          if (key != ej) {
            ej = key;
            e = s_job[job] & 31;
            gs = __shfl_sync(FULL, ph == 1 ? gs1_l : gs2_l, e);
          }
          float w0 = 0.f, w1 = 0.f;
#if G2
          if (ph == 2) {
            if (nw_wait) { mbar_wait(nwbar, 0, 3); nw_wait = false; }
            w0 = lds_f(nwb + (tile * 16 + g) * 4) * gs; w1 = lds_f(nwb + (tile * 16 + 8 + g) * 4) * gs;
          }
#endif
          const u32 rb = redb + bi * 4096u + lane * 4;
          float gate[2] = {0.f, 0.f}, up[2] = {0.f, 0.f};
#pragma unroll
          for (int w = 0; w < NCW; ++w) {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
              gate[h] += lds_f(rb + (w * 4 + h) * 128);
              up[h] += lds_f(rb + (w * 4 + 2 + h) * 128);
            }
          }
          const int pp[2] = {s_pp[job * 8 + 2 * t], s_pp[job * 8 + 2 * t + 1]};
          if (ph == 1) {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
              if (pp[h] >= 0) {
                const float gt = gate[h] * gs, upv = up[h] * gs;
                const float hv = gt / (1.f + __expf(-gt)) * upv;
                inter[(size_t)pp[h] * 4096 + tile * 8 + g] = f2bf(hv);
              }
            }
          }
#if G2
          else {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
              const float z0 = gate[h] * w0, z1 = up[h] * w1;
              float sq = z0 * z0 + z1 * z1;
              if (pp[h] >= 0) {
                yout[(size_t)pp[h] * 4096 + tile * 16 + g] = z0;
                yout[(size_t)pp[h] * 4096 + tile * 16 + 8 + g] = z1;
              }
              sq += __shfl_xor_sync(FULL, sq, 4);
              sq += __shfl_xor_sync(FULL, sq, 8);
              sq += __shfl_xor_sync(FULL, sq, 16);
              if (g == 0 && pp[h] >= 0) red_add(ssum + pp[h], sq);
            }
          }
#endif
          __syncwarp();
          if (lane == 0) mbar_arrive(pempty + 8 * bi);
          ++seg_cnt;
          if (ph == 1) ++n1c;
#if FIN
          const bool cnt_this = true;           // G2 tile counts are needed by the finalize phase
#else
          const bool cnt_this = ph == 1;
#endif
          if (cnt_this) {
            int fl = 1;      // publish the job's count unless the next claimed unit is another tile of the same (phase, job)
            if (lane == 0 && (cl > ek + 1 || (cl = lda_cta(&s_cl)) > ek + 1)) {
              const int u2 = ldv(&s_u[(ek + 1) & 15]);
              if (u2 >= 0 && ((u2 < U1) == (ph == 1)) && (ph == 1 ? (u2 >> 9) == job : ((u2 - U1) >> 8) == job)) fl = 0;
            }
            fl = __shfl_sync(FULL, fl, 0);
            if (fl) {       // the flusher warp does the fence + count (a fence stalls ~2 us under load; the TMA issue must not)
              if (lane == 0) {
                while (fn - ldv(&s_fd) >= 16) { }
                stv(&s_fq[fn & 15], (seg_cnt << 8) | (ph == 2 ? 64 : 0) | job);
                str_cta(&s_fn, ++fn);
              }
              seg_cnt = 0;
            }
          } else seg_cnt = 0;
#ifdef STATS
          if (lane == 0 && ek < 40) stat[bid * 128 + 88 + ek] = gtimer();
#endif
          ++ek;
        }
      }
    }
    if (lane == 0) { stv(&s_fq[fn & 15], -1); str_cta(&s_fn, ++fn); }
#ifdef STATS
    if (lane == 0) { stat[bid * 128 + 2] = gtimer(); stat[bid * 128 + 3] = ek; stat[bid * 128 + 4] = n1c; }
#endif
    if (lane == 0) atomicInc((unsigned*)ws_, 2 * G - 1);
  } else if (warp == NCW + 1) {
    // ------------------------------------------------------------------------------------------ claimer: unit queue + route-slot table
    if (lane == 0) {       // the first NSLOT units are static (unit i * G + bid), so no atomic sits in front of the first TMA
#pragma unroll
      for (int i = 0; i < NSLOT; ++i) { const int u = i * G + bid; stv(&s_u[i], u < total ? u : -1); }
      str_cta(&s_cl, NSLOT);
    }
    for (int i = lane; i < 256; i += 32) s_rj[i] = -1;
    __syncwarp();
#pragma unroll 4
    for (int i = lane; i < J * 8; i += 32) {
      const int jv = s_job[i >> 3];
      const int tk = i & 7;
      const int pr = tk < (jv >> 8) ? list[(size_t)(jv & 31) * M + 8 * ((jv >> 5) & 7) + tk] : -1;
      s_pp[i] = pr;
      if (pr >= 0) s_rj[pr] = i >> 3;
    }
    __syncwarp();
    if (lane == 0) str_cta(&s_ppr, 1);
    if (lane == 0) {
      int n = NSLOT;
      bool fin = (NSLOT - 1) * G + bid >= total;
      while (!fin) {
        while (n - ldv(&s_ik) > QLEAD - GRAB) asm volatile("nanosleep.u32 16;");
        const int base = G * NSLOT + atomicAdd(ctr, GRAB);
#pragma unroll
        for (int i = 0; i < GRAB; ++i) {
          const int u = base + i;
          stv(&s_u[(n + i) & 15], u < total ? u : -1);
          if (u >= total) fin = true;
        }
        str_cta(&s_cl, n + GRAB);
        n += GRAB;
      }
    }
  }
#if XPF
  else if (warp == NCW + 2) {
    // ------------------------------------------------------------------------------------------ stager: next job's x slice -> shared memory
    int sn = 0, last_key = -1, ns = 0;
    bool ppok = false;
    while (true) {
      while (lda_cta(&s_cl) <= sn) asm volatile("nanosleep.u32 64;");
      __syncwarp();
      const int u = ldv(&s_u[sn & 15]);
      if (u < 0) break;
      ++sn;
      int ph, job, tile;
      udec(u, U1, ph, job, tile);
      const int key = ph == 1 ? job : 128 + job;
      if (key == last_key) continue;
      const bool first = last_key < 0;
      last_key = key;
      if (first) continue;                                   // the compute warps load the first job's x themselves
      if (!ppok) { while (!lda_cta(&s_ppr)) { } ppok = true; }
      if (ns > 0) mbar_wait(xempty, (ns - 1) & 1, 6);        // the compute warps have read the previous stage
#if !NOWAIT
      if (ph == 2) { while (ld_acq(done + job) < 512) asm volatile("nanosleep.u32 32;"); }
#endif
      if (ph == 2) fence_proxy_async_g();
      const int rows = s_job[job] >> 8;
      if (lane == 0) mbar_expect_tx(xfull, (u32)rows * 8192u);
      __syncwarp();
#pragma unroll
      for (int r = 0; r < 2; ++r) {
        const int c = lane + 32 * r, tk = c & 7, w = c >> 3;
        const int p = s_pp[job * 8 + tk];
        if (p >= 0) {
          const u16* src = (ph == 1 ? x + (size_t)(p >> 3) * 4096 : (const u16*)inter + (size_t)p * 4096) + w * 512;
          bulk_load(xst + w * XWS + tk * 1040, src, 1024u, xfull);
        }
      }
      ++ns;
    }
  }
#endif
  else if (lane == 0) {
    // ------------------------------------------------------------------------------------------ flusher: release fence + done[job] counts for the helper
    int fd = 0;
    bool end = false;
    while (!end) {
      int n;
      while ((n = lda_cta(&s_fn)) <= fd) asm volatile("nanosleep.u32 32;");
      int codes[16], m = 0;
      for (; fd < n; ++fd) { const int c = ldv(&s_fq[fd & 15]); if (c < 0) { end = true; } else codes[m++] = c; }
      if (m) {
        fence_gpu();
        for (int i = 0; i < m; ++i) red_rlx(done + (codes[i] & 127), codes[i] >> 8);
      }
      stv(&s_fd, fd);
    }
  }
}
"""

_i = SKINNY.index('extern "C" __global__')
SKINNY = SKINNY[:_i] + "#ifndef STATIC\n#define STATIC 0          // 1: the W07 schedule (contiguous G1 share then contiguous G2 share per CTA, no queue)\n#endif\n#if STATIC\n" + SKINNY[_i:] + "\n#else\n" + DYN + "\n#endif\n"

# W13: standalone finalize with a selectable programmatic launch point. Production's finalize_kernel never calls launch_dependents, so its
# dependent (the unpooler GEMV) is launched only when the finalize has completed and cannot prefetch its weights during the MoE kernel.
SK_FIN = r"""
#ifndef FLD
#define FLD 0          // launch_dependents of sk_finalize: 0 none (= production's finalize_kernel), 1 after griddepcontrol.wait, 2 before it
#endif
extern "C" __global__ void __launch_bounds__(256) sk_finalize(
    const int* __restrict__ ids, const float* __restrict__ tw, const int* __restrict__ startp, const float* __restrict__ y,
    const float* __restrict__ ss, u16* __restrict__ out) {
  const int start = *startp;
#if FLD == 2
  asm volatile("griddepcontrol.launch_dependents;" :::);
#endif
  asm volatile("griddepcontrol.wait;" ::: "memory");
#if FLD == 1
  asm volatile("griddepcontrol.launch_dependents;" :::);
#endif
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
  o0.x = f2bf2_(acc[0], acc[1]);   o0.y = f2bf2_(acc[2], acc[3]);
  o0.z = f2bf2_(acc[4], acc[5]);   o0.w = f2bf2_(acc[6], acc[7]);
  o1.x = f2bf2_(acc[8], acc[9]);   o1.y = f2bf2_(acc[10], acc[11]);
  o1.z = f2bf2_(acc[12], acc[13]); o1.w = f2bf2_(acc[14], acc[15]);
  U4* op = (U4*)(out + (size_t)tok * 4096 + c0);
  op[0] = o0;
  op[1] = o1;
}
"""
SKINNY += SK_FIN


def source():
    return (S.PRE + HELP + SKINNY).replace("WGMMA_STRUCTS", "").replace("LGU_PRAGMA", "4")


def repack_skinny(words, scales):
    """words int32 [E, T, 64, 32, 4] (production [expert][16-row tile][64-K group][lane][4 codes]) and scales uint8 [E, T, 8, 32, 16] ->
    uint8 [E, T, 36864] = 32,768 B of codes [group][lane][16 B] (warp w owns groups 8w..8w+7) + 4,096 B of scales [warp w][lane][16 B];
    production's scale layout [pair][lane][(group & 7) * 2 + half] already has warp = pair = group >> 3, so both parts are the
    production bytes concatenated per tile (the one change is that a tile's codes and scales become one contiguous unit)."""
    E, T = words.shape[0], words.shape[1]
    out = torch.empty((E, T, 36864), dtype=torch.uint8, device=words.device)
    out[..., :32768] = words.contiguous().view(torch.uint8).reshape(E, T, 32768)
    out[..., 32768:] = scales.contiguous().reshape(E, T, 4096)
    return out


def unpack_skinny(bank):
    E, T = bank.shape[0], bank.shape[1]
    words = bank[..., :32768].contiguous().view(torch.int32).reshape(E, T, 64, 32, 4)
    return words, bank[..., 32768:].contiguous().reshape(E, T, 8, 32, 16)


def selftest_repack():
    g = torch.Generator().manual_seed(1)
    w = torch.randint(-2**31, 2**31 - 1, (2, 3, 64, 32, 4), dtype=torch.int32, generator=g)
    s = torch.randint(0, 256, (2, 3, 8, 32, 16), dtype=torch.uint8, generator=g)
    b = repack_skinny(w, s)
    w2, s2 = unpack_skinny(b)
    assert b.shape == (2, 3, 36864) and torch.equal(w, w2) and torch.equal(s, s2)
    # scale byte of (group 37, lane 5, half 1) sits at warp 4, lane 5, byte (37 & 7) * 2 + 1 = 11
    grp, ln, h = 37, 5, 1
    assert b[1, 2, 32768 + (grp >> 3) * 512 + ln * 16 + (grp & 7) * 2 + h] == s[1, 2, grp >> 3, ln, (grp & 7) * 2 + h]
    print("repack_skinny round trip ok", flush=True)


def cfg(flags):
    """(threads, dynamic smem) of the kernel build selected by the -D flags (defaults: dynamic queue, x prefetch, 3 slots)."""
    val = lambda n, d: int(next((f.split("=")[1] for f in flags if f.startswith(f"-D{n}=")), d))  # noqa: E731
    nslot, nset, static, xpf = val("NSLOT", 3), val("NSET", 1), val("STATIC", 0), val("XPF", 1)
    smem = nslot * 36864 + 4 * 4096 * nset + 128 + 256 + 16384 + (65536 if nset == 2 else 0)
    if static:
        return 288, smem
    return 32 * (11 + xpf), smem + (66560 if xpf else 0)


class Skinny:
    def __init__(self, cp, mod, ctx, wl1, wl2, dev, flags=()):
        self.cp, self.ctx, self.dev = cp, ctx, dev
        self.threads, self.smem = cfg(list(flags))
        self.k = mod.get_function("wgs_skinny")
        self.k.max_dynamic_shared_size_bytes = self.smem
        self.grid = ctx["sms"]
        self.wl1, self.wl2 = wl1, wl2
        self.ws = torch.zeros(1024, dtype=torch.int32, device=dev)
        self.stat = torch.zeros(self.grid * 128, dtype=torch.int64, device=dev)

    def bind(self, x, b, m, nw1, inter=None):
        p = lambda t: np.uint64(t.data_ptr())  # noqa: E731
        mw = self.ctx["mw"]
        self.inter = inter if inter is not None else torch.zeros_like(b["inter"])
        self.y = b["y"]
        self.args = (p(self.wl1), p(self.wl2), p(mw["g13"]), p(mw["g2"]), p(b["cnt"]), p(b["lst"]), p(x), np.int32(m), p(self.inter),
                     p(self.ws), p(b["y"]), p(b["ss"]), p(nw1), p(self.stat), p(self.tw), p(b["out"]))

    tw = None       # topk weights [T, 8] float32 (FIN build)

    def __call__(self):
        with self.cp.cuda.ExternalStream(torch.cuda.current_stream().cuda_stream):
            self.k((self.grid,), (self.threads,), self.args, shared_mem=self.smem)


def main():
    import cupy as cp
    selftest_repack()
    if "--dump" in sys.argv:
        S.W1.dump(source(), sys.argv[sys.argv.index("--cflags") + 1].split() if "--cflags" in sys.argv else [], "w07")
        return
    ctx = C.setup()
    sub, mw, dev, sms = ctx["sub"], ctx["mw"], ctx["dev"], ctx["sms"]
    for plan in sub.HARD["mw_plans"].values():      # D19 geometry builds (T = 1, 8) are production's plan; setup() does not make them
        if "geo" in plan:
            sub._moe_geo_build(mw, plan)
    flags = ["--std=c++17", "-arch=sm_90a"] + (sys.argv[sys.argv.index("--cflags") + 1].split() if "--cflags" in sys.argv else [])
    g1only = "-DG2=0" in flags
    fin = "-DFIN=1" in flags
    mod = cp.RawModule(code=source(), options=tuple(flags))
    wl1 = repack_skinny(mw["w13q"], mw["w13s"])
    wl2 = repack_skinny(mw["w2q"], mw["w2s"])
    torch.cuda.synchronize()
    sk = Skinny(cp, mod, ctx, wl1, wl2, dev, flags)
    a = sk.k.attributes
    print(f"skinny: regs {a['num_regs']} local {a['local_size_bytes']} threads {sk.threads} smem {sk.smem} flags {flags[2:]}", flush=True)
    timer = C.Timer(dev)
    names = ["b1q1s", "b1q1f", "b1q8s", "b1q8f", "b16q1s", "b16q1f", "b32q1s", "b32q1f"]
    sel = sys.argv[sys.argv.index("--cases") + 1].split(",") if "--cases" in sys.argv else names
    for name in names:
        if name not in sel or name not in ctx["calib"]:
            continue
        ids, start = ctx["calib"][name]
        m = ids.shape[0]
        x = C.make_x(m, dev)
        gen = torch.Generator(device=dev).manual_seed(5)
        w = torch.rand((m, 8), generator=gen, device=dev)
        w = (w / w.sum(-1, keepdim=True)).float().contiguous()
        inp = (x, ids, w, start)
        sk.tw = w
        bucket = m
        plan = sub.HARD["mw_plans"][bucket]
        b = sub._alloc(m, dev, 0)
        b2 = sub._alloc(m, dev, 0)
        mw["pdl"] = False
        sub._launch_route(mw, inp, b)
        sub._launch_route(mw, inp, b2)
        mwp = sub._moe_mw(ctx["state"], plan)
        spec = plan["g1"] if "g1" in plan else ("b",) + tuple(plan["m"][1:])
        prod_g1 = lambda: sub._launch_gemm(mwp, 1, spec, inp, b)  # noqa: E731
        sub._launch_route(mwp, inp, b)
        prod_g1()
        torch.cuda.synchronize()
        sk.bind(x, b, m, mw["nw1"])
        sk()
        torch.cuda.synchronize()
        e1 = C.compare_inter(sk.inter, b["inter"], b["cnt"], b["lst"], m)
        for _ in range(3):
            sk()
        torch.cuda.synchronize()
        e2 = C.compare_inter(sk.inter, b["inter"], b["cnt"], b["lst"], m)
        cn = b["cnt"].cpu().tolist()
        line = f"{name} T{m} routes {sum(cn)} active {sum(1 for c in cn if c)} max {max(cn)} | G1 err {e1[0]:.1e}/{e2[0]:.1e} mismatch {e1[1]}/{e2[1]} of {e1[2]}"
        if not g1only:
            def prod_full():
                bufs = sub._cuda_moe_route(x, ids, w, start, plan, ctx["state"])
                ctx["_pout"] = sub._cuda_moe(x, w, ids, start, bufs, plan, ctx["state"])

            def sk_full():
                mw["pdl"] = False
                sub._launch_route(mw, inp, b2)
                sk()
                if not fin:
                    sub._launch_fin(mw, inp, b2)

            prod_full()
            sk.bind(x, b2, m, mw["nw1"], inter=b2["inter"])
            sk_full()
            torch.cuda.synchronize()
            po, so = ctx["_pout"].float(), b2["out"].float()
            err = float((po - so).norm() / po.norm().clamp(min=1e-12))
            line += f" | FULL err {err:.1e}"
        if "--det" in sys.argv and not g1only:      # run-to-run determinism, 12 repetitions of the same call (S05/W06b rule: <= 1.5x production)
            outs_s, outs_p, ys, sss = [], [], [], []
            for _ in range(12):
                sk_full()
                prod_full()
                torch.cuda.synchronize()
                outs_s.append(b2["out"].clone())
                outs_p.append(ctx["_pout"].clone())
                ys.append(b2["y"].clone())
                sss.append(b2["ss"].clone())
            nd = lambda L: [int((o.view(torch.int16) != L[0].view(torch.int16)).sum()) for o in L[1:]]  # noqa: E731
            ds, dp = nd(outs_s), nd(outs_p)
            line += (f" | DET elements differing from rep 0 (11 reps): sk max {max(ds)} mean {sum(ds) / 11:.0f}, prod max {max(dp)} mean {sum(dp) / 11:.0f} of {outs_s[0].numel()};"
                     f" y differing {max(int((y.view(torch.int32) != ys[0].view(torch.int32)).sum()) for y in ys[1:])}, ss differing {max(int((q.view(torch.int32) != sss[0].view(torch.int32)).sum()) for q in sss[1:])}")
        fns = {"prod_g1": prod_g1, "sk": sk}
        if not g1only:
            fns = {"prod_full": prod_full, "sk_full": sk_full, "prod_g1": prod_g1, "sk_kern": sk}
            sk.bind(x, b2, m, mw["nw1"], inter=b2["inter"])
        res = timer.paired(fns, reps=21)
        med = {k: statistics.median(v) for k, v in res.items()}
        rt = lambda a, c: statistics.median(u / v for u, v in zip(res[a], res[c]))  # noqa: E731
        if g1only:
            mb = sum(1 for c in cn if c) * (mw["w13q"].nbytes + mw["w13s"].nbytes) / 32 / 1e6
            line += f" | prod_g1 {med['prod_g1']:.1f} sk {med['sk']:.1f} x{rt('sk', 'prod_g1'):.3f} ({mb / med['sk']:.2f} TB/s of {mb:.0f} MB)"
        else:
            line += (f" | prod_full {med['prod_full']:.1f} sk_full {med['sk_full']:.1f} x{rt('sk_full', 'prod_full'):.3f} | kernel {med['sk_kern']:.1f}")
        print(line, flush=True)
        if "--stats" in sys.argv:
            sk.bind(x, b2 if not g1only else b, m, mw["nw1"], inter=(b2["inter"] if not g1only else None))
            sk()
            torch.cuda.synchronize()
            print_stats(sk.stat.cpu().numpy().reshape(-1, 128))


def print_stats(st):
    t0 = st[:, 0].min()
    us = lambda v: (v - t0) / 1000.0  # noqa: E731
    G = st.shape[0]
    nun = st[:, 3]
    print(f"   units/CTA min {nun.min()} max {nun.max()} (G1 {st[:, 4].min()}-{st[:, 4].max()}); start spread {us(st[:, 0]).max():.1f}us tables {np.median(us(st[:, 1])):.1f}-{us(st[:, 1]).max():.1f}us "
          f"end min {us(st[:, 2]).min():.1f} med {np.median(us(st[:, 2])):.1f} max {us(st[:, 2]).max():.1f}us", flush=True)
    lat, gap, ep = [], [], []
    for c in range(G):
        for k in range(min(int(nun[c]), 40)):
            iss, full, don = st[c, 8 + k], st[c, 48 + k], st[c, 88 + k]
            lat.append((full - iss) / 1000.0)
            ep.append((don - full) / 1000.0)
            if k:
                gap.append((full - st[c, 48 + k - 1]) / 1000.0)
    lat, gap, ep = np.array(lat), np.array(gap), np.array(ep)
    print(f"   per unit: issue->full med {np.median(lat):.2f} p90 {np.percentile(lat, 90):.2f} us | full->full gap med {np.median(gap):.2f} p90 {np.percentile(gap, 90):.2f} | full->epilogue done med {np.median(ep):.2f} p90 {np.percentile(ep, 90):.2f}", flush=True)
    fl = np.array([st[c, 48 + k] for c in range(G) for k in range(min(int(nun[c]), 40))])
    edges = np.arange(0, us(fl).max() + 2, 2.0)
    h, _ = np.histogram(us(fl), bins=edges)
    print("   units landed per 2us bin (TB/s):", " ".join(f"{n * 36864 / 2000 / 1000:.1f}" for n in h), flush=True)
    c0 = int(np.argmax(nun))
    print("   CTA", c0, "first-issue", [f"{us(st[c0, 8 + k]):.1f}" for k in range(min(int(nun[c0]), 12))], "full", [f"{us(st[c0, 48 + k]):.1f}" for k in range(min(int(nun[c0]), 12))],
          "epi", [f"{us(st[c0, 88 + k]):.1f}" for k in range(min(int(nun[c0]), 12))], flush=True)


if __name__ == "__main__":
    main()
