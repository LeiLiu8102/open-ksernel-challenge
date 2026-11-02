"""W05: G1 and G2 units in one persistent launch (phase merging), per-job completion counters.

One grid, static round-robin over the combined unit list [G1 units of all jobs (32 per job)] + [G2 units of all jobs (16 per
job)]. A CTA takes units bid, bid+G, ... in increasing global order, so a G2 unit's dependencies (all 32 G1 units of its job,
which have lower global indices) can only be waited for, never deadlock. G1's epilogue (SiLU*up, bf16) writes straight into the
stage layout of G2's x operand (xb: [stage][n8 tile][32 k8][8 rows][16 B], K positions inverted from the lane permutation), no
gather pass and no intermediate in route-slot layout; after the unit's stores each warpgroup publishes one release count per job
(done[gen][job] += 1, target 4 WGs x 32 units = 128). The x producer of a G2 unit spins on that count, then TMA-loads xb exactly
like xa. G2's epilogue is production GEMM2's (z = y * gs * (1 + w) in fp32 by route slot + per-route sum of squares).
Reuses the helpers and the stage loop of dev/wgs_g1s.py (text slices), W repack of dev/wgs_common.py.

    OKC_WS=decode-wgs-w05 tools/h100/run.sh --lock python muse_decode_layer/dev/wgs_merged.py [--cases ...]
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

B = S.BODY
HELP = B.split("// one segment (stages s0..s1-1")[0]
LOOP = B[B.index("  constexpr int N = 8 * NT;"):B.index("  wg_wait<0>();\n  if (lane == 0) mbar_arrive(sb + BAR_OFF + 72 + 8 * prev_xs);\n") + len("  wg_wait<0>();\n  if (lane == 0) mbar_arrive(sb + BAR_OFF + 72 + 8 * prev_xs);\n")]

MERGED = r"""
#ifndef DYN
#define DYN 0
#endif
#ifndef DYN_S
#define DYN_S 4
#endif
#ifndef DYN_AHEAD
#define DYN_AHEAD 3
#endif
#ifndef SMAXS
#define SMAXS 1
#endif
// one whole unit (16 stages) of one warpgroup; ph2 selects the epilogue (G1 -> xb in B layout, G2 -> y / sum of squares)
template <int NT>
__device__ __forceinline__ void m_seg(const I2* __restrict__ sjob, const int* __restrict__ list, int M, u16* __restrict__ xb16,
                                      float* __restrict__ yout, float* __restrict__ ssum, const float* __restrict__ nw1,
                                      int* __restrict__ done, float* __restrict__ fix, int* __restrict__ fcnt,
                                      const float* __restrict__ gsc1, const float* __restrict__ gsc2, int gen, int job,
                                      int slot, int s0, int s1, u32 sb, u32& ws, u32& wph, u32& xs, u32& xph, int wg, int wq,
                                      int lane, int tid, bool ph2, int unit) {
""" + LOOP + r"""
  // everything the epilogue needs is re-derived here (fewer live registers across the stage loop)
  const I2 jb_ = sjob[job];
  const int e = jb_.x & 31, chunk = (jb_.x >> 5) & 7, rows = (jb_.x >> 8) & 127, xrow = jb_.y, npad = (rows + 7) & ~7;
  const float gs = ph2 ? gsc2[e] : gsc1[e];
  const int* lst = list + (size_t)e * M;
  int* donep = done + gen * 64 + job;
  const int wtid = tid & 127;
  if (s0 != 0 || s1 != 16) {
    // a tail unit cut into shares: sharers add into the slot and publish a per-warp stage count, the share with stage 15 waits for
    // the others (they run at the same time, last in their CTAs), adds the sums and runs the epilogue
    float* fx = fix + (size_t)((slot * 4 + wg) * 8) * 512;
    int* fc = fcnt + slot * 4 + wg;
    if (s1 < 16) {
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) red4(fx + (size_t)(nt * 128 + wtid) * 4, d[4 * nt], d[4 * nt + 1], d[4 * nt + 2], d[4 * nt + 3]);
      __syncwarp();
      if (lane == 0) red_rel(fc, s1 - s0);
      return;
    }
    while (ld_acq(fc) < 4 * (16 - (s1 - s0))) asm volatile("nanosleep.u32 32;");
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
      float* q = fx + (size_t)(nt * 128 + wtid) * 4;
      const F4 v = ldcg4(q);
      d[4 * nt] += v.x; d[4 * nt + 1] += v.y; d[4 * nt + 2] += v.z; d[4 * nt + 3] += v.w;
      *(F4*)q = F4{0.f, 0.f, 0.f, 0.f};
    }
    bar_sync(2 + wg, 128);
    if (wtid == 0) *(volatile int*)fc = 0;
  }
  const int g = lane >> 2, t = lane & 3;
  const int tile = 16 * unit + 4 * wg + wq;
  if (!ph2) {
    // G1: gate row g and up row g+8 of the tile are inter column c = tile*8 + g; write it at its K position in the x layout of G2
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int n = nt * 8 + 2 * t + h;
        if (n < rows) {
          const float gt = d[4 * nt + h] * gs;
          const float up = d[4 * nt + 2 + h] * gs;
          const float hv = gt / (1.f + __expf(-gt)) * up;
          const int c = tile * 8 + g, st = c >> 8, kl = c & 255;
          const int lg = kl >> 6, tt = (kl >> 4) & 3, jj = (kl >> 2) & 3, ii = kl & 3;
          const int p = 64 * lg + 16 * jj + 8 * (ii >> 1) + 2 * tt + (ii & 1);
          const size_t off = ((size_t)xrow * 16 + (size_t)st * npad) * 512 + (n >> 3) * 4096 + (p >> 3) * 128 + (n & 7) * 16 + (p & 7) * 2;
          xb16[off >> 1] = f2bf(hv);
        }
      }
    }
    bar_sync(2 + wg, 128);
    if (tid == 128 * wg) {
      fence_gpu();
      red_rlx(donep, 1);
    }
  } else {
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
  }
}

extern "C" __global__ void __launch_bounds__(640, 1) wgs_merged(
    const char* __restrict__ wl1, const char* __restrict__ wl2, const float* __restrict__ gsc1, const float* __restrict__ gsc2,
    char* xa, char* xb, const int* __restrict__ cnt, const int* __restrict__ list, const u32* __restrict__ x, int M,
    int* ws_, float* fix, float* yout, float* ssum, const float* nw1) {
  int* ctl = ws_;
#ifdef STAGGER
  __nanosleep((unsigned)((blockIdx.x & 7) * STAGGER));
#endif
#if defined(STATS) || defined(ST_T0)
  const int t0s = (int)(unsigned)(gtimer() & 0xFFFFFFFFull);
#endif
  int* xready = ws_ + 64;
  int* done = ws_ + 1024;
  int* fcnt = ws_ + 256;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int G = gridDim.x, bid = blockIdx.x;
  const u32 sb = (smem_u32(dsm) + 127u) & ~127u;
  const u32 wring = sb, xring = sb + 3 * W_STAGE, bars = sb + BAR_OFF;
  const u32 wfull = bars, wempty = bars + 24, xfull = bars + 48, xempty = bars + 72;
  __shared__ int s_c[32], s_xo[32], s_xr[32];
  __shared__ I2 s_job[96];
  __shared__ int s_jid[32 * 8];
  __shared__ I2 s_seg[128];
  __shared__ I2 s_rm[64];
  __shared__ int s_nseg, s_nrm, s_gen, s_J, s_R;
  __shared__ volatile int s_nready, s_ck;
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
    for (int i = lane; i < 64; i += 32) { xready[(1 - gen) * 64 + i] = 0; done[(1 - gen) * 64 + i] = 0; }
    if (lane == 0) { ws_[2 + (1 - gen)] = 0; s_nready = 0; s_ck = 0; }
    const int c = ld_cg(cnt + lane);
    const int nch = (c + 63) >> 6;
    const int last = c - 64 * (nch - 1);
    const int xr = c > 0 ? 64 * (nch - 1) + ((last + 7) & ~7) : 0;
    int pj = nch, px = xr;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int a = __shfl_up_sync(FULL, pj, o), b = __shfl_up_sync(FULL, px, o);
      if (lane >= o) { pj += a; px += b; }
    }
    const int J = __shfl_sync(FULL, pj, 31), R = __shfl_sync(FULL, px, 31);
    const int xo = px - xr;
    s_c[lane] = c; s_xo[lane] = xo; s_xr[lane] = xr;
    for (int ch = 0; ch < nch; ++ch) {
      const int rows = (ch < nch - 1) ? 64 : last;
      const int pos = (pj - nch) + ch;
      s_job[pos] = make_i2(lane | (ch << 5) | (rows << 8), xo + 64 * ch);
      s_jid[lane * 8 + ch] = pos;
    }
    if (lane == 0) { s_J = J; s_R = R; }
    __syncwarp();
    {   // x rows of G1 (grid-stride over the padded rows of all jobs)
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
        s_rm[k] = make_i2(tok | ((int)valid << 12) | (n << 13) | (((rows + 7) >> 3) << 19), (s_xo[e] + 64 * chunk) | (s_jid[e * 8 + chunk] << 16));
      }
      if (lane == 0) s_nrm = nrm;
    }
    {   // work list: whole units bid, bid+G, ... of [G1 units (32 per job)] + [G2 units (16 per job)]; when the remainder is at most
        // G/2 units (the last ones, G2 units) each is cut into S shares that run last: sharers red + release, the share with stage 15 finishes
      const int total = J * 48;
      const int Wf = total / G, Rm = total - Wf * G;
      const int S = (!DYN && Rm > 0 && Rm * 2 <= G) ? min(SMAXS, G / Rm) : 1;
      const int W = (S > 1) ? Wf : (total + G - 1) / G;
      int n = 0;
      for (int i = lane; i < W && i < 126; i += 32) {
        const int u = i * G + bid;
        if (u < total) s_seg[i] = make_i2(u | (0 << 13) | (16 << 18), -1);
      }
      for (int i = 0; i < W && i < 126; ++i) n += (i * G + bid < total) ? 1 : 0;
      if (S > 1 && bid < Rm * S) {
        const int r = bid / S, sh = bid - r * S;
        const int a0 = (16 * sh) / S, a1 = (16 * (sh + 1)) / S;
        if (lane == 0) s_seg[n] = make_i2((Wf * G + r) | (a0 << 13) | (a1 << 18), r);
        n += 1;
      }
      if (lane == 0) s_nseg = n;
    }
  }
  __syncthreads();
  const int nseg = s_nseg, gen = s_gen, u1 = s_J * 32, total_u = s_J * 48;
#if DYN
#define DYN_WAIT(k) { while (s_nready <= (k)) { } asm volatile("" ::: "memory"); if ((((volatile I2*)s_seg)[k].x & 8191) >= total_u) break; }
#else
#define DYN_WAIT(k) { if ((k) >= nseg) break; }
#endif
  if (warp >= 16) {
    smr_dec<SMR_PROD>();
#if DYN
    if (warp == 18) {                     // scheduler: grabs units in global order, AHEAD items in front of the consumers
      if (lane == 0) {
        int n = 0;
        const int rt = (DYN_S > 1) ? min(G / DYN_S, s_J * 16) : 0;
        const int nwhole = total_u - rt;
        for (;;) {
          while (n - s_ck >= DYN_AHEAD) asm volatile("nanosleep.u32 100;");
          const int q = atomicAdd(ws_ + 2 + gen, 1);
          int gu = q, a0 = 0, a1 = 16, slot = -1;
          if (q >= nwhole) {                 // tail: the last RT G2 units cut into DYN_S shares of 16/S stages, finisher (stage 15) last
            const int t = q - nwhole;
            if (t >= rt * DYN_S) gu = total_u;   // sentinel
            else { const int r = t / DYN_S, sh = t - r * DYN_S; gu = nwhole + r; a0 = (16 * sh) / DYN_S; a1 = (16 * (sh + 1)) / DYN_S; slot = r; }
          }
          s_seg[n] = make_i2(gu | (a0 << 13) | (a1 << 18), slot);
          __threadfence_block();
          s_nready = ++n;
          if (gu >= total_u || n >= 126) break;
        }
        if (n >= 126) { s_seg[n] = make_i2(total_u, -1); __threadfence_block(); s_nready = n + 1; }
      }
    }
#endif
    if (warp == 16) {                     // W producer
      u32 ws = 0, wph = 0;
      for (int k = 0;; ++k) {
        DYN_WAIT(k)
        const int sgx = ((volatile I2*)s_seg)[k].x;
        const int gu = sgx & 8191, a0 = (sgx >> 13) & 31, a1 = sgx >> 18;
        const bool p2 = gu >= u1;
        const int v = p2 ? gu - u1 : gu;
        const int job = v >> (p2 ? 4 : 5), unit = v & (p2 ? 15 : 31);
        const int e = s_job[job].x & 31;
        const char* src = (p2 ? wl2 : wl1) + ((size_t)(e * (p2 ? 16 : 32) + unit) * 16) * W_GB;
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
      for (int k = 0;; ++k) {
        DYN_WAIT(k)
        const int sgx = ((volatile I2*)s_seg)[k].x;
        const int gu = sgx & 8191, a0 = (sgx >> 13) & 31, a1 = sgx >> 18;
        const bool p2 = gu >= u1;
        const int v = p2 ? gu - u1 : gu;
        const int job = v >> (p2 ? 4 : 5);
        const I2 jb = s_job[job];
        const int rows = (jb.x >> 8) & 127;
        const u32 npad = (u32)((rows + 7) & ~7);
        const char* src = (p2 ? xb : xa) + (size_t)jb.y * 16 * 512;
        const u32 bytes = npad * 512;
        if (lane == 0) {
          if (p2) { while (ld_acq(done + gen * 64 + job) < 128) asm volatile("nanosleep.u32 32;"); }
          else { while (ld_acq(xready + gen * 64 + job) < (int)npad) asm volatile("nanosleep.u32 32;"); }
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
  const int wg = warp >> 2, wq = warp & 3;
  {   // G1's x rows into the stage layout (512 consumer threads), 4 rows per batch, then publish per job
    const int nrm = s_nrm;
    const int s_ = tid >> 5, kk = tid & 31, lg = kk >> 3, jx = (kk >> 1) & 3, hh = kk & 1;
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
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        if (kb + q < nrm) {
          const I2 m = s_rm[kb + q];
          const int n = (m.x >> 13) & 63, npad = ((m.x >> 19) & 15) * 8, xrow = m.y & 0xFFFF;
          const size_t off = ((size_t)xrow * 16 + (size_t)s_ * npad) * 512 + (n >> 3) * 4096 + kk * 128 + (n & 7) * 16;
          *(U4*)(xa + off) = v[q];
        }
      }
      bar_sync(1, 512);
      if (tid == 0) {
        fence_gpu();
        for (int q = 0; q < 4; ++q)
          if (kb + q < nrm) red_rlx(xready + gen * 64 + (s_rm[kb + q].y >> 16), 1);
      }
    }
  }
  u32 ws = 0, wph = 0, xs = 0, xph = 0;
  for (int k = 0;; ++k) {
    DYN_WAIT(k)
    const int sgx = ((volatile I2*)s_seg)[k].x;
        const int gu = sgx & 8191, a0 = (sgx >> 13) & 31, a1 = sgx >> 18;
    const bool p2 = gu >= u1;
    const int v = p2 ? gu - u1 : gu;
    const int job = v >> (p2 ? 4 : 5), unit = v & (p2 ? 15 : 31);
    if (tid == 0) s_ck = k;
    const I2 jb = s_job[job];
    const int rows = (jb.x >> 8) & 127;
    const int n8 = (rows + 7) >> 3;
    const int nv = n8 <= 2 ? n8 : ((n8 + 1) & ~1);
#define SEG(NT) m_seg<NT>(s_job, list, M, (u16*)xb, yout, ssum, nw1, done, fix, fcnt, gsc1, gsc2, gen, job, s_seg[k].y, a0, a1, sb, ws, wph, xs, xph, wg, wq, lane, tid, p2, unit)
    if (nv == 8) SEG(8); else if (nv == 6) SEG(6); else if (nv == 4) SEG(4); else if (nv == 2) SEG(2); else SEG(1);
#undef SEG
  }
  bar_sync(1, 512);
  if (tid == 0) {
#if defined(STATS) || defined(ST_END)
    ws_[1536 + bid] = (int)(unsigned)(gtimer() & 0xFFFFFFFFull);
#endif
#if defined(STATS) || defined(ST_T0)
    ws_[1792 + bid] = t0s;
#endif
    atomicInc((unsigned*)ctl, 2 * G - 1);
  }
}
"""

SMEM = S.SMEM


def source(lgu=4):
    return (S.PRE + HELP + MERGED).replace("WGMMA_STRUCTS", C.wg_structs(S.W1.NS)).replace("LGU_PRAGMA", str(lgu))


class Merged:
    def __init__(self, cp, mod, grid, wl1, wl2, g1, g2, dev):
        self.cp, self.grid = cp, grid
        self.k = mod.get_function("wgs_merged")
        self.k.max_dynamic_shared_size_bytes = SMEM
        self.wl1, self.wl2, self.g1, self.g2 = wl1, wl2, g1, g2
        self.ws = torch.zeros(2048, dtype=torch.int32, device=dev)
        self.fix = torch.zeros((S.GMAX + 2) * 4 * 4096, dtype=torch.float32, device=dev)

    def bind(self, x, b, m, nw1):
        p = lambda t: np.uint64(t.data_ptr())  # noqa: E731
        dev = x.device
        self.xa = torch.zeros((m * 8 + 8 * 64 + 64, 4096), dtype=torch.bfloat16, device=dev)
        self.xb = torch.zeros_like(self.xa)
        self.args = (p(self.wl1), p(self.wl2), p(self.g1), p(self.g2), p(self.xa), p(self.xb), p(b["cnt"]), p(b["lst"]), p(x),
                     np.int32(m), p(self.ws), p(self.fix), p(b["y"]), p(b["ss"]), p(nw1))

    def __call__(self):
        with self.cp.cuda.ExternalStream(torch.cuda.current_stream().cuda_stream):
            self.k((self.grid,), (640,), self.args, shared_mem=SMEM)


def main():
    import cupy as cp
    sys.argv_cases = None
    ctx = C.setup()
    sub, mw, dev, sms, state = ctx["sub"], ctx["mw"], ctx["dev"], ctx["sms"], ctx["state"]
    use_sc6 = (not "--nosc6" in sys.argv) and C.sc6_ok(mw["w13s"]) and C.sc6_ok(mw["w2s"])
    flags = ["--std=c++17", "-arch=sm_90a", f"-DSC6={int(use_sc6)}"] + (sys.argv[sys.argv.index("--cflags") + 1].split() if "--cflags" in sys.argv else [])
    src = source(int(sys.argv[sys.argv.index("--lgu") + 1]) if "--lgu" in sys.argv else 4)
    if "--dump" in sys.argv:
        S.W1.dump(src, flags[2:], "w05")
        return
    mod = cp.RawModule(code=src, options=tuple(flags))
    wl1 = C.repack_wgs(mw["w13q"], mw["w13s"], sc6=use_sc6)
    wl2 = C.repack_wgs(mw["w2q"], mw["w2s"], sc6=use_sc6)
    torch.cuda.synchronize()
    mg = Merged(cp, mod, sms, wl1, wl2, mw["g13"], mw["g2"], dev)
    print(f"merged: regs {mg.k.attributes['num_regs']} local {mg.k.attributes['local_size_bytes']} SC6 {use_sc6}", flush=True)
    # the W04 split path for reference
    import wgs_full as F
    modsplit = {1: cp.RawModule(code=S.source(4), options=tuple(["--std=c++17", "-arch=sm_90a", "-DSNAKE=0", f"-DSC6={int(use_sc6)}", "-DSPLIT=2", "-DMODE=1"])),
                2: cp.RawModule(code=S.source(4), options=tuple(["--std=c++17", "-arch=sm_90a", "-DSNAKE=0", f"-DSC6={int(use_sc6)}", "-DSPLIT=2", "-DMODE=2"]))}
    g1 = F.Stage(cp, modsplit[1], 1, sms, wl1, mw["g13"], dev)
    g2 = F.Stage(cp, modsplit[2], 2, sms, wl2, mw["g2"], dev)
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
        gen = torch.Generator(device=dev).manual_seed(5)
        w = torch.rand((m, 8), generator=gen, device=dev)
        w = (w / w.sum(-1, keepdim=True)).float().contiguous()
        plan = sub.HARD["mw_plans"][256 if T >= 256 else 128]
        inp = (x, ids, w, start)
        pb = {}

        def prod_full():
            bufs = sub._cuda_moe_route(x, ids, w, start, plan, state)
            pb["out"] = sub._cuda_moe(x, w, ids, start, bufs, plan, state)

        b = sub._alloc(m, dev, 0)
        b2 = sub._alloc(m, dev, 0)
        g1.bind(x, b, m, mw["nw1"])
        g2.bind(x, b, m, mw["nw1"])
        mg.bind(x, b2, m, mw["nw1"])

        def split_full():
            mw["pdl"] = False
            sub._launch_route(mw, inp, b)
            g1()
            g2()
            sub._launch_fin(mw, inp, b)

        def merged_full():
            mw["pdl"] = False
            sub._launch_route(mw, inp, b2)
            mg()
            sub._launch_fin(mw, inp, b2)

        prod_full()
        merged_full()
        torch.cuda.synchronize()
        out_p = pb["out"].clone()
        out_m = b2["out"].clone()
        err = float((out_p.float() - out_m.float()).norm() / out_p.float().norm().clamp(min=1e-12))
        for _ in range(2):      # repeated launches: parity, counters
            merged_full()
        torch.cuda.synchronize()
        err2 = float((out_p.float() - b2["out"].float()).norm() / out_p.float().norm().clamp(min=1e-12))
        def route_only():
            mw["pdl"] = False
            sub._launch_route(mw, inp, b2)

        def fin_only():
            mw["pdl"] = False
            sub._launch_fin(mw, inp, b2)

        if "--stats" in sys.argv:
            mg()
            torch.cuda.synchronize()
            w_ = mg.ws.cpu().numpy()
            en = w_[1536:1536 + sms].astype(np.int64)
            st = w_[1792:1792 + sms].astype(np.int64)
            en = (en - st.min()) & 0xFFFFFFFF
            st = (st - st.min()) & 0xFFFFFFFF
            print(f"   per-CTA start {st.min() / 1000:.1f}-{st.max() / 1000:.1f}us end min {en.min() / 1000:.1f} med {np.median(en) / 1000:.1f} max {en.max() / 1000:.1f}us "
                  f"mean idle tail {100 * (en.max() - en).mean() / en.max():.1f}%", flush=True)
        res = timer.paired({"prod": prod_full, "split": split_full, "merged": merged_full, "kern": mg, "route": route_only, "fin": fin_only}, reps=21)
        med = {k: statistics.median(v) for k, v in res.items()}
        rt = lambda a, c: statistics.median(u / v for u, v in zip(res[a], res[c]))  # noqa: E731
        cn = b["cnt"].cpu().tolist() if False else b2["cnt"].cpu().tolist()
        print(f"{name} T{T} routes {sum(cn)} active {sum(1 for c in cn if c)} | FULL prod {med['prod']:.1f} split {med['split']:.1f} "
              f"(x{rt('split', 'prod'):.3f}) merged {med['merged']:.1f} (x{rt('merged', 'prod'):.3f}) | kernel only {med['kern']:.1f} route {med['route']:.1f} fin {med['fin']:.1f} | err merged {err:.1e}/{err2:.1e}", flush=True)


if __name__ == "__main__":
    main()
