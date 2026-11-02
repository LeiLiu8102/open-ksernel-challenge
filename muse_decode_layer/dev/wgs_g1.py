"""W01: WGS G1-only skeleton (spec 1 items 1, 4-7 of docs/design_specs.md; no stream-K, no fix-up, no KPERM3/SC6).

Persistent 1 CTA/SM kernel, 640 threads (576 + 2 idle warps so that setmaxnreg has whole warpgroups; see W01): 4 consumer warpgroups (WG q owns 64 of the unit's 256 W rows) + warp 16 (W TMA
producer) + warp 17 (x producer). Unit = (job, 256-row block) x 16 stages x 256 K; job = expert chunk of <= 64 tokens, the
wgmma N = 8 * ceil(rows / 8) is a compile-time template. W stage = 36,864 B (4 pieces x 9,216 B: 8,192 B codes in the
production per-lane layout, 1,024 B scales), 3 slots; x stage = [n8 tile][32 k8][8 rows][16 B] (no-swizzle core matrices,
LBO 128 B, SBO 4096 B), 3 slots; full/empty mbarriers. RS wgmma m64nNk16: dequantized W (A, registers) x tokens (B, smem).
The W slot is released as soon as the lane's codes and scales are in registers. Items are statically round-robin over CTAs.
x is gathered/permuted into the stage layout by a separate prep kernel in W01. Output = production's bf16 intermediate.

    OKC_WS=decode-wgs-w01 tools/h100/run.sh --lock python muse_decode_layer/dev/wgs_g1.py [--compile-only|--dump]
"""
import os
import subprocess
import sys

try:
    import numpy as np
    import torch
except ImportError:   # source emission works without them
    np = torch = None

sys.path.insert(0, "muse_decode_layer/dev")
import wgs_common as C  # noqa: E402

NS = (8, 16, 24, 32, 40, 48, 56, 64)

SRC = r"""
typedef unsigned int u32;
typedef unsigned short u16;
typedef unsigned long long u64;
struct alignas(16) U4 { u32 x, y, z, w; };
#define FULL 0xffffffffu
#define W_STAGE 36864u
#define W_PIECE 9216u
#define X_STAGE 32768u
#ifndef LGU
#define LGU 1
#endif
#ifndef NT_MASK
#define NT_MASK 0xAA   /* N variants 8,16,32,48,64 (ptxas serializes every wgmma with 6+ variants in one kernel, C7512) */
#endif
extern __shared__ unsigned char dsm[];

__device__ __forceinline__ u32 smem_u32(const void* p) {
  u32 a;
  asm("{ .reg .u64 t; cvta.to.shared.u64 t, %1; cvt.u32.u64 %0, t; }" : "=r"(a) : "l"(p));
  return a;
}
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
__device__ __forceinline__ u16 f2bf(float f) {
  u16 r;
  asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(r) : "f"(f));
  return r;
}
__device__ __forceinline__ int ld_cg(const int* p) {
  int v;
  asm volatile("ld.global.cg.s32 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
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
__device__ __forceinline__ void lds64(u32 a, u32& x, u32& y) {
  asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(x), "=r"(y) : "r"(a) : "memory");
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
#ifdef WGS_DEBUG
__device__ __forceinline__ void mbar_wait(u32 a, u32 parity, int tag = 0) {
  u32 ok = 0, n = 0;
  while (!ok) {
    asm volatile("{\n.reg .pred P1;\nmbarrier.try_wait.parity.shared::cta.b64 P1, [%1], %2;\nselp.u32 %0, 1, 0, P1;\n}\n"
                 : "=r"(ok) : "r"(a), "r"(parity) : "memory");
    if (++n > (1u << 24)) {
      printf("HANG tag %d block %d thread %d addr %u parity %u\n", tag, blockIdx.x, threadIdx.x, a, parity);
      asm volatile("trap;");
    }
  }
}
#else
__device__ __forceinline__ void mbar_wait(u32 a, u32 parity, int tag = 0) {
  asm volatile("{\n.reg .pred P1;\nLAB_WAIT:\nmbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n@P1 bra DONE;\nbra LAB_WAIT;\nDONE:\n}\n"
               :: "r"(a), "r"(parity) : "memory");
}
#endif
__device__ __forceinline__ void fence_barrier_init() { asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); }
__device__ __forceinline__ void bulk_load(u32 dst, const void* src, u32 bytes, u32 mbar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(mbar) : "memory");
}
// wgmma shared-memory descriptor, no swizzle, K-major: LBO = stride of k8 core matrices, SBO = stride of n8 core groups.
__device__ __forceinline__ u64 desc_nosw(u32 saddr, u32 lbo, u32 sbo) {
  return (u64)((saddr & 0x3FFFF) >> 4) | ((u64)(lbo >> 4) << 16) | ((u64)(sbo >> 4) << 32);
}
WGMMA_STRUCTS

// ---------------------------------------------------------------- job tables (every warp builds the same ones)
struct Tab { int c, nch, items, pre, xo, total; };
__device__ __forceinline__ Tab make_tab(const int* __restrict__ cnt, int lane) {
  Tab t;
  t.c = ld_cg(cnt + lane);
  t.nch = (t.c + 63) >> 6;
  t.items = t.nch * 32;
  const int last = t.c - 64 * (t.nch - 1);
  const int xr = t.c > 0 ? 64 * (t.nch - 1) + ((last + 7) & ~7) : 0;   // padded x rows of this expert
  int pre = t.items, xp = xr;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const int v = __shfl_up_sync(FULL, pre, o);
    const int u = __shfl_up_sync(FULL, xp, o);
    if (lane >= o) { pre += v; xp += u; }
  }
  t.total = __shfl_sync(FULL, pre, 31);
  t.pre = pre;
  t.xo = xp - xr;
  return t;
}
struct Item { int e, chunk, unit, rows, npad, xrow; };
// Item table of this CTA, built once by warp 0 (item = blockIdx.x + k * gridDim.x; chunk-minor so concurrent CTAs of a hot
// expert share W through L2); packed as two ints: e | unit << 5 | chunk << 10 | rows << 13, and the x row of the job.
__device__ __forceinline__ void build_items(const Tab& t, int lane, int2* s_it, int* s_n) {
  const int n = t.total > (int)blockIdx.x ? (t.total - (int)blockIdx.x + (int)gridDim.x - 1) / (int)gridDim.x : 0;
  if (lane == 0) *s_n = n;
  for (int k0 = 0; k0 < n; k0 += 32) {
    const int k = k0 + lane;
    const int item = blockIdx.x + k * gridDim.x;
    int e = 0;
#pragma unroll
    for (int j = 0; j < 32; ++j) e += (__shfl_sync(FULL, t.pre, j) <= item) ? 1 : 0;
    const int local = item - __shfl_sync(FULL, t.pre - t.items, e);
    const int nch = __shfl_sync(FULL, t.nch, e);
    const int ce = __shfl_sync(FULL, t.c, e);
    const int xo = __shfl_sync(FULL, t.xo, e);
    if (k < n) {
      const int unit = local / nch, chunk = local - unit * nch;
      const int rows = min(64, ce - 64 * chunk);
      s_it[k] = make_int2(e | (unit << 5) | (chunk << 10) | (rows << 13), xo + 64 * chunk);
    }
  }
}
__device__ __forceinline__ Item unpack(const int2& v) {
  Item it;
  it.e = v.x & 31;
  it.unit = (v.x >> 5) & 31;
  it.chunk = (v.x >> 10) & 7;
  it.rows = v.x >> 13;
  it.npad = (it.rows + 7) & ~7;
  it.xrow = v.y;
  return it;
}

// ---------------------------------------------------------------- x prep: gather + K-permute into the stage layout
// grid = 32 * GB, 256 threads. Block (e, part) fills padded rows part, part+GB, ... of expert e (zeros beyond the routes).
extern "C" __global__ void __launch_bounds__(256) wgs_xprep(const u32* __restrict__ x, const int* __restrict__ cnt,
                                                            const int* __restrict__ list, int M, int GB,
                                                            U4* __restrict__ xa) {
  const int e = blockIdx.x / GB, part = blockIdx.x - e * GB;
  __shared__ int s_c, s_xo;
  if (threadIdx.x < 32) {
    const Tab t = make_tab(cnt, threadIdx.x);
    if ((int)threadIdx.x == e) { s_c = t.c; s_xo = t.xo; }
  }
  __syncthreads();
  const int c = s_c, xo = s_xo;
  const int nch = (c + 63) >> 6;
  const int last = c - 64 * (nch - 1);
  const int xr = c > 0 ? 64 * (nch - 1) + ((last + 7) & ~7) : 0;
  for (int r = part; r < xr; r += GB) {
    const int chunk = r >> 6, n = r & 63;
    const int rows = min(64, c - 64 * chunk), npad = (rows + 7) & ~7;
    const bool valid = (64 * chunk + n) < c;
    const int tok = valid ? (list[(size_t)e * M + 64 * chunk + n] >> 3) : 0;
    const u32* xrow = x + (size_t)tok * 2048;
    for (int ch = threadIdx.x; ch < 512; ch += 256) {
      const int s = ch >> 5, kk = ch & 31, lg = kk >> 3, j = (kk >> 1) & 3, h = kk & 1;
      U4 v = U4{0u, 0u, 0u, 0u};
      if (valid) {
        const u32* p = xrow + 128 * s + 32 * lg + 2 * j + h;
        v.x = p[0]; v.y = p[8]; v.z = p[16]; v.w = p[24];
      }
      const size_t off = ((size_t)(xo + 64 * chunk) * 16 + (size_t)s * npad) * 512 + (n >> 3) * 4096 + kk * 128 + (n & 7) * 16;
      xa[off >> 4] = v;
    }
  }
}

// ---------------------------------------------------------------- consumer: one unit (16 stages) of one warpgroup
// smem map from sb: W ring [3][W_STAGE], x ring [3][X_STAGE], then barriers wfull[3] wempty[3] xfull[3] xempty[3] (8 B each)
#define BAR_OFF (3 * W_STAGE + 3 * X_STAGE)
__device__ __forceinline__ void pin(u32& v) { asm volatile("" : "+r"(v)); }
template <int NT>
__device__ __forceinline__ void g1_unit(u32 sb, u32& ws, u32& wph, u32& xs, u32& xph, int wg, int wq, int lane, float gs,
                                        const int2* ip, const int* __restrict__ lst, u16* __restrict__ inter) {
  constexpr int N = 8 * NT;
  float d[NT * 4];
#pragma unroll
  for (int i = 0; i < NT * 4; ++i) d[i] = 0.f;
  u32 sd = 0;
  u32 prev_xs = 0;
#pragma unroll 1
  for (int s = 0; s < 16; ++s) {
#ifdef WGS_TRACE
    if (blockIdx.x == 0 && (threadIdx.x & 31) == 0 && s < 6) printf("c w%d s%d ws%d ph%d\n", threadIdx.x >> 5, s, ws, wph);
#endif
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
        if (lg == 0 && h == 0 && s > 0 && lane == 0) mbar_arrive(sb + BAR_OFF + 72 + 8 * prev_xs);   // previous stage retired
        if (lg == 3 && h == 0) {              // every code word of this stage is in registers: release the W slot
          __syncwarp();
          if (lane == 0) mbar_arrive(sb + BAR_OFF + 24 + 8 * ws);
#ifdef WGS_TRACE
          if (blockIdx.x == 0 && lane == 0 && s < 6) printf("c w%d rel s%d ws%d\n", threadIdx.x >> 5, s, ws);
#endif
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
  // epilogue: A rows g (gate) and g+8 (up) of tile 16*unit + 4*wg + wq are one intermediate column
  const Item it = unpack(*ip);
  const int g = lane >> 2, t = lane & 3;
  const int tile = 16 * it.unit + 4 * wg + wq;
#pragma unroll
  for (int nt = 0; nt < NT; ++nt) {
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int n = nt * 8 + 2 * t + h;
      if (n < it.rows) {
        const int p = lst[64 * it.chunk + n];
        const float gt = d[4 * nt + h] * gs;
        const float up = d[4 * nt + 2 + h] * gs;
        const float hv = gt / (1.f + __expf(-gt)) * up;
        inter[(size_t)p * 4096 + tile * 8 + g] = f2bf(hv);
      }
    }
  }
}

#ifndef SMR_PROD
#define SMR_PROD 24
#endif
#ifndef SMR_CONS
#define SMR_CONS 112
#endif
template <int N> __device__ __forceinline__ void smr_dec() { asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" :: "n"(N)); }
template <int N> __device__ __forceinline__ void smr_inc() { asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" :: "n"(N)); }
extern "C" __global__ void __launch_bounds__(640, 1) wgs_g1(const char* __restrict__ wl, const float* __restrict__ gsc,
                                                            const char* __restrict__ xa, const int* __restrict__ cnt,
                                                            const int* __restrict__ list, int M, u16* __restrict__ inter) {
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const u32 sb = (smem_u32(dsm) + 127u) & ~127u;
  const u32 wring = sb, xring = sb + 3 * W_STAGE, bars = sb + BAR_OFF;
  const u32 wfull = bars, wempty = bars + 24, xfull = bars + 48, xempty = bars + 72;
  if (tid == 0) {
    for (int i = 0; i < 3; ++i) {
      mbar_init(wfull + 8 * i, 1);
      mbar_init(wempty + 8 * i, 16);
      mbar_init(xfull + 8 * i, 1);
      mbar_init(xempty + 8 * i, 16);
    }
    fence_barrier_init();
  }
  __shared__ int2 s_it[64];
  __shared__ int s_n;
  if (warp == 0) {
    const Tab tb = make_tab(cnt, lane);
    build_items(tb, lane, s_it, &s_n);
  }
  __syncthreads();
  const int nitems = s_n;
  if (warp >= 16) {                       // producer warpgroup (warps 18, 19 idle)
    smr_dec<SMR_PROD>();
  if (warp == 16) {                       // W producer
    u32 ws = 0, wph = 0;
    for (int k = 0; k < nitems; ++k) {
      const Item it = unpack(s_it[k]);
      const char* src = wl + ((size_t)(it.e * 32 + it.unit) * 16) * W_STAGE;
#pragma unroll 1
      for (int s = 0; s < 16; ++s) {
        if (lane == 0) {
#ifdef WGS_TRACE
          if (blockIdx.x == 0 && s < 6) printf("pw s%d ws%d ph%d\n", s, ws, wph);
#endif
          mbar_wait(wempty + 8 * ws, wph ^ 1u, 3 + 16 * s + 1024 * k);
          mbar_expect_tx(wfull + 8 * ws, W_STAGE);
          bulk_load(wring + ws * W_STAGE, src + (size_t)s * W_STAGE, W_STAGE, wfull + 8 * ws);
        }
        if (++ws == 3) { ws = 0; wph ^= 1u; }
      }
    }
  } else if (warp == 17) {                // x producer
    u32 xs = 0, xph = 0;
    for (int k = 0; k < nitems; ++k) {
      const Item it = unpack(s_it[k]);
      const char* src = xa + (size_t)it.xrow * 16 * 512;
      const u32 bytes = it.npad * 512;
#pragma unroll 1
      for (int s = 0; s < 16; ++s) {
        if (lane == 0) {
          mbar_wait(xempty + 8 * xs, xph ^ 1u, 4 + 16 * s + 1024 * k);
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
  {                                       // consumers: warpgroup wg of 4 warps
    const int wg = warp >> 2, wq = warp & 3;
    u32 ws = 0, wph = 0, xs = 0, xph = 0;
    for (int k = 0; k < nitems; ++k) {
      const int2 iv = s_it[k];
      const int e = iv.x & 31, rows = iv.x >> 13;
      const float gs = gsc[e];
      const int* lst = list + (size_t)e * M;
#define UNIT(NT) g1_unit<NT>(sb, ws, wph, xs, xph, wg, wq, lane, gs, &s_it[k], lst, inter)
      const int n8 = (rows + 7) >> 3;
      const int npad8 = n8 <= 2 ? n8 : ((n8 + 1) & ~1);   // 3 -> 4, 5 -> 6, 7 -> 8: wgmma N variant
#ifdef ONLY_NT
      UNIT(ONLY_NT);
#else
#if (NT_MASK >> 7) & 1
      if (npad8 == 8) UNIT(8); else
#endif
#if (NT_MASK >> 6) & 1
      if (npad8 == 7) UNIT(7); else
#endif
#if (NT_MASK >> 5) & 1
      if (npad8 == 6) UNIT(6); else
#endif
#if (NT_MASK >> 4) & 1
      if (npad8 == 5) UNIT(5); else
#endif
#if (NT_MASK >> 3) & 1
      if (npad8 == 4) UNIT(4); else
#endif
#if (NT_MASK >> 2) & 1
      if (npad8 == 3) UNIT(3); else
#endif
#if (NT_MASK >> 1) & 1
      if (npad8 == 2) UNIT(2); else
#endif
      UNIT(1);
#endif
#undef UNIT
    }
  }
}
"""

SMEM = 3 * 36864 + 3 * 32768 + 128 + 128


def source(lgu=1):
    return SRC.replace("WGMMA_STRUCTS", C.wg_structs(NS)).replace("LGU_PRAGMA", str(lgu))


def dump(src, extra=(), tag="w01"):
    os.makedirs("h100_out/wgs", exist_ok=True)
    open(f"h100_out/wgs/{tag}.cu", "w").write(src)
    nvcc = "/usr/local/cuda/bin/nvcc"
    r = subprocess.run([nvcc, "-cubin", "-arch=sm_90a", "-std=c++17", "-o", f"h100_out/wgs/{tag}.cubin",
                        f"h100_out/wgs/{tag}.cu", "-Xptxas", "-v", *extra], capture_output=True, text=True)
    open(f"h100_out/wgs/{tag}.ptxas.txt", "w").write(r.stdout + r.stderr)
    print(r.stdout[-3000:], r.stderr[-1500:], flush=True)
    if r.returncode == 0:
        s = subprocess.run(["/usr/local/cuda/bin/cuobjdump", "-sass", f"h100_out/wgs/{tag}.cubin"], capture_output=True,
                           text=True).stdout
        open(f"h100_out/wgs/{tag}.sass", "w").write(s)
        import collections
        ops = collections.Counter(l.split()[1].split(".")[0] if len(l.split()) > 1 else "" for l in s.splitlines()
                                  if "/*" in l and ";" in l)
        print("sass top:", ops.most_common(14), flush=True)


def main():
    import cupy as cp
    lgu = int(sys.argv[sys.argv.index("--lgu") + 1]) if "--lgu" in sys.argv else 4
    src = source(lgu)
    dbg = "--debug" in sys.argv
    GRID = None
    if "--dumpflags" in sys.argv:
        dump(src, sys.argv[sys.argv.index("--dumpflags") + 1].split(), "w01_dbg")
        return
    if "--sweep-nt" in sys.argv:
        for pr, co in ((24, 112), (32, 112), (40, 104)):
            flag = ["-DSMR_PROD=%d" % pr, "-DSMR_CONS=%d" % co]
            print("FLAG", flag, flush=True)
            dump(source(4), flag, f"w01_p{pr}_c{co}")
        return
    if "--dump" in sys.argv or "--compile-only" in sys.argv:
        dump(src)
        if "--compile-only" in sys.argv:
            return
    opts = ["--std=c++17", "-arch=sm_90a"]
    if dbg:
        opts.append("-DWGS_DEBUG")
    if "--trace" in sys.argv:
        opts.append("-DWGS_TRACE")
    if "--cflags" in sys.argv:
        opts += sys.argv[sys.argv.index("--cflags") + 1].split()
    mod = cp.RawModule(code=src, options=tuple(opts))
    kern = mod.get_function("wgs_g1")
    kprep = mod.get_function("wgs_xprep")
    kern.max_dynamic_shared_size_bytes = SMEM
    a = kern.attributes
    print(f"wgs_g1: regs {a['num_regs']} local {a['local_size_bytes']} smem {SMEM}", flush=True)
    ctx = C.setup()
    sub, mw, dev, sms = ctx["sub"], ctx["mw"], ctx["dev"], ctx["sms"]
    GRID = GRID or sms
    wl = C.repack_wgs(mw["w13q"], mw["w13s"])
    torch.cuda.synchronize()
    timer = C.Timer(dev)
    p = lambda t: np.uint64(t.data_ptr())  # noqa: E731
    cases = [(f"cal{T}", T, *ctx["calib"][T]) for T in (256, 128) if T in ctx["calib"]]
    syn = C.synthetic(dev)
    cases += [("hot", 256, *syn["hot"]), ("cold", 256, *syn["cold"])]
    for key in ("256f", "128f"):
        if key in ctx["calib"]:
            cases.append((f"cal{key}", int(key[:-1]), *ctx["calib"][key]))
    if dbg:
        cases = cases[:1]
    for name, T, ids, start in cases:
        x = C.make_x(ids.shape[0], dev)
        inp, b = C.route(ctx, ids, start, x)
        m = ids.shape[0]
        counts = b["cnt"].cpu().tolist()
        xa = torch.zeros((m * 8 + 8 * 64 + 64, 16 * 512 // 2), dtype=torch.bfloat16, device=dev)   # rows x 8192 B
        inter2 = torch.zeros_like(b["inter"])
        GB = int(sys.argv[sys.argv.index('--gb') + 1]) if '--gb' in sys.argv else 64

        def cand_prep():
            with cp.cuda.ExternalStream(torch.cuda.current_stream().cuda_stream):
                kprep((32 * GB,), (256,), (p(x), p(b["cnt"]), p(b["lst"]), np.int32(m), np.int32(GB), p(xa)))

        def cand_main():
            with cp.cuda.ExternalStream(torch.cuda.current_stream().cuda_stream):
                kern((GRID,), (640,), (p(wl), p(mw["g13"]), p(xa), p(b["cnt"]), p(b["lst"]), np.int32(m), p(inter2)),
                     shared_mem=SMEM)

        def cand_full():
            cand_prep()
            cand_main()

        prod = C.production_g1(ctx, inp, b, 256 if T >= 256 else 128)
        prod()
        torch.cuda.synchronize()
        cand_full()
        torch.cuda.synchronize()
        print("first launch ok", flush=True)
        err, nbad, nel = C.compare_inter(inter2, b["inter"], b["cnt"], b["lst"], m)
        res = timer.paired({"prod": prod, "wgs": cand_full, "wgs_main": cand_main}, reps=21)
        sm = C.summarize(res, "prod")
        active = sum(1 for c in counts if c)
        mb = active * (mw["w13q"].nbytes + mw["w13s"].nbytes) / 32 / 1e6
        print(f"{name} T{T} routes {sum(counts)} active {active} max {max(counts)} | err {err:.2e} mismatch {nbad}/{nel} | "
              + " | ".join(f"{k} {v[0]:.1f}us x{v[1]:.3f}" for k, v in sm.items())
              + f" | {mb / sm['wgs'][0]:.2f} TB/s (wgs) {mb / sm['prod'][0]:.2f} (prod)", flush=True)


if __name__ == "__main__":
    main()
