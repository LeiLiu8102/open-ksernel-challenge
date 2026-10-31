"""Family W: NVFP4 W4A16 grouped GEMM items on Hopper WGMMA.

One CTA = NWG warpgroups (NWG*64 weight rows = 4*NWG production 16-row tiles) x one token chunk of
NTOK routes (NTOK in {32, 64, 128}, chosen per expert from its route count). The chunk's x rows are
staged per 64-wide K group into a 4-stage cp.async ring in the wgmma K-major 128-byte-swizzle
layout and read by every warpgroup's wgmma directly from shared memory. Weights keep the
production per-lane packing (`pack_codes`/`pack_scales`): each lane streams its U4 of codes per
group, dequantizes with the production shift/mask/bf16x2-FMA sequence straight into the wgmma A
register fragment (same layout as mma.m16n8k16's A fragment), and the warpgroup issues four
m64nNk16 RS wgmmas per group.

Because the production packing permutes K inside each 64-group per lane, the B operand (x) must be
permuted the same way: `permute_x_kernel` writes x_perm[.., 64g + pos(q)] = x[.., 64g + q] with
pos(q) = 16*((q&15)>>2) + 8*((q>>1)&1) + 2*(q>>4) + (q&1). GEMM1's epilogue writes the intermediate
already permuted, so GEMM2 consumes it directly. Output rows are not permuted.
"""
from __future__ import annotations

import numpy as np

STAGES = 4


def perm_pos():
    """pos[q] for q in 0..63: where physical element q of a 64-group lands in the permuted group."""
    pos = np.empty(64, dtype=np.int64)
    for q in range(64):
        t, rem = q >> 4, q & 15
        j, half, h = rem >> 2, (rem >> 1) & 1, rem & 1
        pos[q] = 16 * j + 8 * half + 2 * t + h
    assert sorted(pos.tolist()) == list(range(64))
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


WG_SRC = r"""
// ---------------------------------------------------------------- family W: wgmma items
__device__ __forceinline__ u64 desc_sw128(u32 saddr) {
  // K-major, 128-byte swizzle: start address, LBO unused (1), SBO = 1024 B (8 rows x 128 B)
  return (u64)((saddr & 0x3FFFF) >> 4) | ((u64)1 << 16) | ((u64)(1024 >> 4) << 32) | ((u64)1 << 62);
}
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N>
__device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory"); }
__device__ __forceinline__ void fence_proxy_async() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
__device__ __forceinline__ int ld_acquire_w(const int* p) {
  int v;
  asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}

__device__ __forceinline__ void cp_async16_cg(u32 s, const void* g) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(s), "l"(g) : "memory");
}
__device__ __forceinline__ char* dsmem_bytes() { return (char*)dsmem; }
__device__ __forceinline__ U4 lds128(u32 a) {
  U4 r;
  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "r"(a) : "memory");
  return r;
}

template <int NTOK> struct Wg;
WGMMA_STRUCTS

// Block scales of K group d (0..7) of the current supergroup for A-rows g (lo) and g+8 (hi), as
// BF16x2 {s, s} with the E4M3 exponent rebiased by +224 (value = scale * 2^104).  [production]
__device__ __forceinline__ void w_group_scales(const U4& sc, int d, u32& s_lo, u32& s_hi) {
  const u32 sw = (d < 2) ? sc.x : (d < 4) ? sc.y : (d < 6) ? sc.z : sc.w;
  s_lo = prmt0(sw, (d & 1) ? 0x4242u : 0x4040u) * 16u + 0x70007000u;
  s_hi = prmt0(sw, (d & 1) ? 0x4343u : 0x4141u) * 16u + 0x70007000u;
}

// Permuted column of a 64-group: pos(q) = 16*((q&15)>>2) + 8*((q>>1)&1) + 2*(q>>4) + (q&1)
__device__ __forceinline__ int perm_pos(int q) {
  return 16 * ((q & 15) >> 2) + 8 * ((q >> 1) & 1) + 2 * (q >> 4) + (q & 1);
}

// x [M, 4096] bf16 -> x_perm, one thread per 64-element group
extern "C" __global__ void __launch_bounds__(256) permute_x_kernel(const U4* __restrict__ x, U4* __restrict__ xp, int ngroups) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= ngroups) return;
  U4 v[8];
#pragma unroll
  for (int k = 0; k < 8; ++k) v[k] = ld_nc(x + (size_t)i * 8 + k);
  const u16* in = (const u16*)v;
  u16 out[64];
#pragma unroll
  for (int q = 0; q < 64; ++q) out[perm_pos(q)] = in[q];
  const U4* o = (const U4*)out;
#pragma unroll
  for (int k = 0; k < 8; ++k) xp[(size_t)i * 8 + k] = o[k];
}

// MODE 1: SiLU(gate) * up -> bf16 intermediate in permuted column order.
// MODE 2: z = y * gs * (1 + w) -> fp32 rows, sum of squares.  [production epilogue, column permute added]
template <int MODE, int NT>
__device__ __forceinline__ void w_epilogue(const float* __restrict__ acc, int ntl, int col0, int ce,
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
          const int idx = col0 + nt * 8 + 2 * t + h;
          if (idx < ce) {
            const int p = lst[idx];
            const float gt = acc[4 * nt + h] * gs;
            const float up = acc[4 * nt + 2 + h] * gs;
            const float hv = gt / (1.f + __expf(-gt)) * up;
            inter[(size_t)p * 4096 + colp] = f2bf(hv);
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

// One family-W item: expert e, token chunk [col0, col0+NTOK) of its route list, tile group tgi
// (4*NWG consecutive production 16-row tiles; warp w owns tile tgi*4*NWG + w).
// Shared-memory rings of 8 stages for X (NTOK x 128 B swizzled) and W (4*NWG warps x 512 B); with the
// 8-group inner loop unrolled, stage == d is a compile-time constant. Prefetch distance 6; one stage
// is consumed and one is still read by the in-flight wgmma group.
template <int MODE, int NTOK, int NWG, int XS, int WS>
__device__ __forceinline__ void w_item(const U4* __restrict__ wq, const U4* __restrict__ wsf, float gs,
                                       const u16* __restrict__ src, int ntiles, int e, int tgi, int col0, int ce,
                                       const int* __restrict__ lst, u16* __restrict__ inter,
                                       float* __restrict__ yout, float* __restrict__ ss,
                                       const float* __restrict__ nw1, u32 ring, int* rowoff) {
  static_assert(XS == 8 && WS == 8, "static stage indexing needs 8-stage rings");
  constexpr int NT = NTOK / 8;
  constexpr int XB = NTOK * 128;                            // X bytes per stage
  constexpr int WB = 4 * NWG * 512;                         // W bytes per stage
  constexpr int THREADS = 128 * NWG;
  constexpr int CHUNKS = NTOK * 8;                          // 16-byte X chunks per stage
  constexpr int CPT = (CHUNKS + THREADS - 1) / THREADS;     // X chunks per thread
  constexpr int DIST = 6;                                   // prefetch distance in groups
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int g = lane >> 2, t = lane & 3;
  const int ntl = min(NT, (ce - col0 + 7) >> 3);
  const int nrows = min(NTOK, ce - col0);

  const int tile = tgi * (4 * NWG) + warp;
  const size_t tix = (size_t)e * ntiles + tile;
  const U4* wsrc = wq + tix * (64 * 32) + lane;             // this lane's 16 B of codes per group (+32 U4 per group)
  const U4* sp = wsf + tix * (8 * 32) + lane;
  const u32 wring = ring + XS * XB;
  const u32 wdst = wring + warp * 512 + lane * 16;

  if (tid < NTOK) {
    const int idx = min(col0 + tid, ce - 1);
    const int p = lst[idx];
    rowoff[tid] = (MODE == 1) ? (p >> 3) : p;
  }
  __syncthreads();
  const char* xsrc[CPT];
  u32 xdst[CPT];
  bool act[CPT];
#pragma unroll
  for (int i = 0; i < CPT; ++i) {
    const int ch = tid + i * THREADS;
    const int r = (ch >> 3) < NTOK ? (ch >> 3) : 0;
    const int c = ch & 7;
    act[i] = (ch < CHUNKS) && ((ch >> 3) < nrows);
    xsrc[i] = (const char*)(src + (size_t)rowoff[r] * 4096u + c * 8);
    xdst[i] = ring + r * 128 + ((c ^ (r & 7)) << 4);
  }
  // group grp: X chunk bytes at xsrc + grp*128, smem stage (grp & 7); W at wsrc + grp*32 U4, smem stage (grp & 7)
#define W_COPY(GRP)                                                                                  \
  {                                                                                                  \
    _Pragma("unroll") for (int i = 0; i < CPT; ++i) {                                                \
      if (act[i]) cp_async16(xdst[i] + ((GRP) & 7) * XB, xsrc[i] + (GRP) * 128);                     \
    }                                                                                                \
    cp_async16_cg(wdst + ((GRP) & 7) * WB, wsrc + (GRP) * 32);                                       \
  }
#pragma unroll
  for (int j = 0; j < DIST; ++j) {
    W_COPY(j)
    cp_commit();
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
#pragma unroll
    for (int d = 0; d < 8; ++d) {
      const int grp = sg * 8 + d;
      cp_wait<DIST - 1>();
      fence_proxy_async();
      __syncthreads();
      if (grp + DIST < 64) W_COPY(grp + DIST)
      cp_commit();
      const U4 w = lds128(wdst + d * WB);
      u32 s_lo, s_hi;
      w_group_scales(sc, d, s_lo, s_hi);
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
      for (int j = 0; j < 4; ++j) {
        Wg<NTOK>::mma(acc, a[d & 1][j][0], a[d & 1][j][1], a[d & 1][j][2], a[d & 1][j][3],
                      desc0 + (u64)((d * XB + 32 * j) >> 4), one);
      }
      wg_commit();
      wg_wait<1>();
    }
    sc = scn;
  }
#undef W_COPY
  wg_wait<0>();
  w_epilogue<MODE, NT>(acc, ntl, col0, ce, lst, tile, gs, g, t, inter, yout, ss, nw1);
  __syncthreads();   // rowoff / ring reuse by the next item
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

// clsmask: bit c set -> experts of token class c (16/32/64/128) are processed (diagnostics); 15 = everything.
template <int MODE, int NWG, int NMAX, int XS, int WS>
__device__ __forceinline__ void gemm_w(const U4* __restrict__ wq, const U4* __restrict__ wsf, const float* __restrict__ gsc,
                                       const u16* __restrict__ src, const int* __restrict__ cnt, const int* __restrict__ list,
                                       int M, int ntiles, u16* __restrict__ inter, float* __restrict__ yout,
                                       float* __restrict__ ss, const float* __restrict__ nw1, int clsmask) {
  const int lane = threadIdx.x & 31;
  char* smem = dsmem_bytes();
  const u32 sbase = smem_u32(smem);
  const u32 ring = (sbase + 1023u) & ~1023u;
  int* rowoff = (int*)(smem + (ring - sbase) + XS * NMAX * 128 + WS * 4 * NWG * 512);
  const int c = ld_cg(cnt + lane);
  const int cls = (c <= 16) ? 0 : (c <= 32) ? 1 : (c <= 64 || NMAX == 64) ? 2 : 3;
  const int tm = 16 << cls;
  const int ceff = ((clsmask >> cls) & 1) ? c : 0;
  int nch, items, pre, total;
  w_item_prefix(ceff, tm, ntiles / (4 * NWG), lane, nch, items, pre, total);
  for (int item = blockIdx.x; item < total; item += gridDim.x) {
    const int e = __popc(__ballot_sync(FULL, pre <= item));
    const int local = item - __shfl_sync(FULL, pre - items, e);
    const int ne = __shfl_sync(FULL, nch, e);
    const int ce = __shfl_sync(FULL, c, e);
    const int tme = __shfl_sync(FULL, tm, e);
    const int clse = __shfl_sync(FULL, cls, e);
    const int tgi = local / ne;
    const int col0 = (local - tgi * ne) * tme;
    const int* lst = list + (size_t)e * M;
    if (clse == 0) {
      w_item<MODE, 16, NWG, XS, WS>(wq, wsf, gsc[e], src, ntiles, e, tgi, col0, ce, lst, inter, yout, ss, nw1, ring, rowoff);
    } else if (clse == 1) {
      w_item<MODE, 32, NWG, XS, WS>(wq, wsf, gsc[e], src, ntiles, e, tgi, col0, ce, lst, inter, yout, ss, nw1, ring, rowoff);
    } else if (clse == 2 || NMAX == 64) {
      w_item<MODE, 64, NWG, XS, WS>(wq, wsf, gsc[e], src, ntiles, e, tgi, col0, ce, lst, inter, yout, ss, nw1, ring, rowoff);
    } else {
      w_item<MODE, (NMAX == 64 ? 64 : 128), NWG, XS, WS>(wq, wsf, gsc[e], src, ntiles, e, tgi, col0, ce, lst, inter, yout, ss, nw1, ring, rowoff);
    }
  }
  cp_wait<0>();
}

#define W_PARAMS const U4* __restrict__ wq, const U4* __restrict__ wsf, const float* __restrict__ gsc, \
    const u16* __restrict__ src, const int* __restrict__ cnt, const int* __restrict__ list, int M, int ntiles, \
    u16* __restrict__ inter, float* __restrict__ yout, float* __restrict__ ss, const float* __restrict__ nw1, int clsmask
#define W_PASS wq, wsf, gsc, src, cnt, list, M, ntiles, inter, yout, ss, nw1, clsmask
#define W_KERNELS(NWG, NMAX, XS, WS, MINB, SUFFIX) \
  extern "C" __global__ void __launch_bounds__(128 * NWG, MINB) gw1_##SUFFIX(W_PARAMS) { gemm_w<1, NWG, NMAX, XS, WS>(W_PASS); } \
  extern "C" __global__ void __launch_bounds__(128 * NWG, MINB) gw2_##SUFFIX(W_PARAMS) { gemm_w<2, NWG, NMAX, XS, WS>(W_PASS); }
W_INSTANCES
"""

# (nwg, nmax, x_stages, w_stages, min_blocks, suffix); stages are fixed at 8 (static indexing)
VARIANTS = [
    (2, 64, 8, 8, 2, "w2_n64_b2"),
    (2, 64, 8, 8, 1, "w2_n64_b1"),
    (1, 64, 8, 8, 2, "w1_n64_b2"),
    (2, 128, 8, 8, 1, "w2_n128_b1"),
]


def smem_bytes(nmax, nwg, xs, ws):
    return 1024 + xs * nmax * 128 + ws * 4 * nwg * 512 + 128 * 4


def kernel_names(variants=VARIANTS):
    return ["permute_x_kernel"] + [f"gw{m}_{v[5]}" for v in variants for m in (1, 2)]


def build_source(production_src: str, variants=VARIANTS) -> str:
    """Production preamble (types, loads, cp.async, prmt/bmul, ld_cg, red_add) + family W."""
    marker = "// ---------------------------------------------------------------- routing"
    preamble = production_src.split(marker)[0]
    body = WG_SRC.replace("WGMMA_STRUCTS", "".join(wgmma_struct(n) for n in (16, 32, 64, 128)))
    inst = "".join(f"W_KERNELS({nwg}, {nmax}, {xs}, {ws}, {minb}, {suf})\n" for nwg, nmax, xs, ws, minb, suf in variants)
    body = body.replace("W_INSTANCES", inst)
    return preamble + body


class WgKernels:
    """Compile family W next to a loaded production submission module `sub` (uses its state buffers)."""

    def __init__(self, sub, variants=VARIANTS, options=("--std=c++17", "-arch=sm_90a")):
        import cupy as cp
        import torch
        self.cp = cp
        self.torch = torch
        self.sub = sub
        self.variants = {v[5]: v for v in variants}
        self.src = build_source(sub.CUDA_SRC, variants)
        self.mod = cp.RawModule(code=self.src, options=options)
        self.fn = {name: self.mod.get_function(name) for name in kernel_names(variants)}
        self.sms = torch.cuda.get_device_properties(0).multi_processor_count
        self.occ = {}
        for nwg, nmax, xs, ws, minb, suf in variants:
            for m in (1, 2):
                name = f"gw{m}_{suf}"
                self.fn[name].max_dynamic_shared_size_bytes = smem_bytes(nmax, nwg, xs, ws)
                self.occ[name] = int(cp.cuda.driver.occupancyMaxActiveBlocksPerMultiprocessor(
                    self.fn[name].kernel.ptr, 128 * nwg, smem_bytes(nmax, nwg, xs, ws)))

    def launch(self, name, grid, block, args, smem=0):
        stream = self.torch.cuda.current_stream().cuda_stream
        with self.cp.cuda.ExternalStream(stream):
            self.fn[name]((grid,), (block,), args, shared_mem=smem)

    def permute(self, x, xp):
        m = x.shape[0]
        n = m * 64
        self.launch("permute_x_kernel", (n + 255) // 256, 256, (np.uint64(x.data_ptr()), np.uint64(xp.data_ptr()), np.int32(n)))

    def gemm(self, mode, state, src, b, m, variant="w2_n64_x6_w12_b2", clsmask=15, grid=None):
        """mode 1: src = permuted x; mode 2: src = b['inter'] (already permuted by gemm 1)."""
        if mode == 1:
            w, sf, gs, ntiles = state["w13q"], state["w13s"], state["g13"], 512
        else:
            w, sf, gs, ntiles = state["w2q"], state["w2s"], state["g2"], 256
        nwg, nmax, xs, ws = self.variants[variant][:4]
        name = f"gw{mode}_{variant}"
        if grid is None:
            grid = self.sms * max(1, self.occ[name])
        p = lambda t: np.uint64(t.data_ptr())  # noqa: E731
        self.launch(name, grid, 128 * nwg,
                    (p(w), p(sf), p(gs), p(src), p(b["cnt"]), p(b["lst"]), np.int32(m), np.int32(ntiles),
                     p(b["inter"]), p(b["y"]), p(b["ss"]), p(state["nw1"]), np.int32(clsmask)), smem_bytes(nmax, nwg, xs, ws))
