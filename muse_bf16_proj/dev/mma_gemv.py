"""Marlin-style GEMV-MMA for small m, with optional lossless 12-bit weight compression (H05-H08).

out[m, n] = x[m, K] @ W[n, K]^T. W is repacked into mma.m16n8k16 A-fragment order, so each lane
loads its fragment with coalesced global loads straight into registers; tokens are the MMA's N
(NTOK = 8/16/32). Warps of a CTA split K (shared-memory reduce); CTAs split K (S) and reduce either
with FP32 atomics into a zeroed workspace (last CTA writes the output) or, with CLUSTER, through
distributed shared memory inside a thread-block cluster.

COMP=1 stores each bf16 as 12 bits: its low byte as is (exponent bit 0 + 7 mantissa bits) and a
4-bit code = sign << 3 | (top 7 exponent bits - base), base chosen per tensor so ~1e-4 of the
weights fall outside the 8-value window. Those escapes are stored with code (sign, 0) and corrected
exactly after the main loop: acc += w_true * x - w_decoded * x (both products exact in FP32).
A lane's fragment is 8 low bytes + one 32-bit code word whose byte b holds code[e_b] | code[e_{b+4}] << 4.
Compiled at runtime with CuPy's NVRTC; no CUDA headers.
"""
import cupy as cp
import numpy as np
import torch

SRC = r"""
typedef unsigned short bf16_t;
typedef unsigned int u32;
#define NT (NTOK / 8)

__device__ __forceinline__ uint4 ldg128(const void* p) {
    uint4 r;
    asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
    return r;
}
__device__ __forceinline__ uint2 ldg64(const void* p) {
    uint2 r;
    asm volatile("ld.global.nc.L1::no_allocate.v2.u32 {%0,%1}, [%2];" : "=r"(r.x), "=r"(r.y) : "l"(p));
    return r;
}
__device__ __forceinline__ u32 ldg32s(const void* p) {
    u32 r;
    asm volatile("ld.global.nc.L1::no_allocate.u32 %0, [%1];" : "=r"(r) : "l"(p));
    return r;
}
__device__ __forceinline__ u32 ldg_x(const bf16_t* p) {
    u32 r;
    asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(r) : "l"(p));
    return r;
}
__device__ __forceinline__ int ld_pin(const int* p) {
    int r;
    asm volatile("ld.global.u32 %0, [%1];" : "=r"(r) : "l"(p));
    return r;
}
__device__ __forceinline__ void cp_async16(u32 smem, const void* gmem, bool valid) {
    // 16-byte global -> shared copy, zero-filled when !valid (src-size 0)
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(smem), "l"(gmem), "r"(valid ? 16 : 0));
}
__device__ __forceinline__ void cp_async_wait_all() {
    asm volatile("cp.async.commit_group;\ncp.async.wait_group 0;" ::: "memory");
}
__device__ __forceinline__ void ldsm_x4(u32 addr, u32& r0, u32& r1, u32& r2, u32& r3) {
    asm("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
__device__ __forceinline__ void ldsm_x2(u32 addr, u32& r0, u32& r1) {
    asm("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];" : "=r"(r0), "=r"(r1) : "r"(addr));
}
__device__ __forceinline__ uint4 ldg_x128(const bf16_t* p) {
    uint4 r;
    asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
    return r;
}
__device__ __forceinline__ u32 prmt(u32 a, u32 b, u32 sel) {
    u32 d;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(sel));
    return d;
}
__device__ __forceinline__ float bf2f(u32 bits16) {
    float f;
    asm("mov.b32 %0, %1;" : "=f"(f) : "r"(bits16 << 16));
    return f;
}
__device__ __forceinline__ void mma16816(float* c, const uint4& a, u32 b0, u32 b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void store_out(void* out, long idx, float v) {
#if OUTF32
    ((float*)out)[idx] = v;
#else
    unsigned short h;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(h) : "f"(v));
    ((bf16_t*)out)[idx] = h;
#endif
}
__device__ __forceinline__ u32 smem_addr(const void* p) {
    u32 r;
    asm("{ .reg .u64 t; cvta.to.shared.u64 t, %1; cvt.u32.u64 %0, t; }" : "=r"(r) : "l"(p));
    return r;
}
__device__ __forceinline__ float ld_cluster(u32 local_addr, u32 rank) {
    u32 remote;
    float v;
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(remote) : "r"(local_addr), "r"(rank));
    asm volatile("ld.shared::cluster.f32 %0, [%1];" : "=f"(v) : "r"(remote) : "memory");
    return v;
}
__device__ __forceinline__ void cluster_sync() {
    asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;" ::: "memory");
}
__device__ __forceinline__ u32 cluster_rank() {
    u32 r;
    asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
    return r;
}

// One weight stream (hi, or the router's lo): where this lane's fragments are and how to decode them.
struct Stream {
    const char* a;   // uncompressed: uint4 per lane per fragment; compressed: 8 low bytes per lane
    const char* b;   // compressed: 32-bit code word per lane per fragment
    u32 base4;       // compressed: exponent window base replicated in 4 bytes
};
#if COMP
struct Frag { uint2 l; u32 c; };
__device__ __forceinline__ Frag frag_load(const Stream& s, long f) {
    Frag r;
    r.l = ldg64(s.a + f * 8);
    r.c = ldg32s(s.b + f * 4);
    return r;
}
__device__ __forceinline__ uint4 frag_decode(const Frag& f, u32 base4) {
    const u32 c03 = f.c & 0x0F0F0F0Fu, c47 = (f.c >> 4) & 0x0F0F0F0Fu;
    const u32 h03 = ((c03 & 0x07070707u) + base4) | ((c03 << 4) & 0x80808080u);
    const u32 h47 = ((c47 & 0x07070707u) + base4) | ((c47 << 4) & 0x80808080u);
    uint4 a;
    a.x = prmt(f.l.x, h03, 0x5140);
    a.y = prmt(f.l.x, h03, 0x7362);
    a.z = prmt(f.l.y, h47, 0x5140);
    a.w = prmt(f.l.y, h47, 0x7362);
    return a;
}
#else
struct Frag { uint4 v; };
__device__ __forceinline__ Frag frag_load(const Stream& s, long f) {
    Frag r;
    r.v = ldg128(s.a + f * 16);
    return r;
}
__device__ __forceinline__ uint4 frag_decode(const Frag& f, u32) { return f.v; }
#endif

// Exact correction for one escaped weight: acc += w_true * x - w_decoded * x on the lanes owning its row.
__device__ __forceinline__ void apply_one(float (*acc)[4], int p, u32 v, const bf16_t* x, int K, int m, int g, int t) {
    const int kb = p >> 8, pos = p & 255;
    const int owner = pos >> 3, el = pos & 7;
    const int row = (owner >> 2) + 8 * ((el >> 1) & 1);
    if ((row & 7) != g) return;
#if XPERM
    const int k = (kb >> 1) * 32 + 8 * (owner & 3) + 4 * (kb & 1) + 2 * (el >> 2) + (el & 1);
#else
    const int k = kb * 16 + 2 * (owner & 3) + (el & 1) + 8 * (el >> 2);
#endif
    const float wt = bf2f(v & 0xFFFFu), wd = bf2f(v >> 16);
    const int half = row >> 3;
#pragma unroll
    for (int j = 0; j < NT; ++j) {
#pragma unroll
        for (int q = 0; q < 2; ++q) {
            const int tok = j * 8 + 2 * t + q;
            if (tok < m) {
                const float xv = bf2f(x[(long)tok * K + k]);
                acc[j][2 * half + q] = fmaf(wt, xv, acc[j][2 * half + q]);
                acc[j][2 * half + q] = fmaf(-wd, xv, acc[j][2 * half + q]);
            }
        }
    }
}

// This warp's escapes of one stream, fetched at kernel start (one entry per lane, up to 32) so their
// latency hides behind the main loop; any beyond 32 are read after it.
struct Escapes { int start, count, kp; u32 val; };
__device__ __forceinline__ Escapes esc_prefetch(const int* off, const int* kp, const u32* val, long fbase, int nkb, int lane) {
    Escapes e;
    e.start = ld_pin(off + fbase);
    e.count = ld_pin(off + fbase + nkb) - e.start;
    e.kp = 0;
    e.val = 0;
    if (lane < e.count) {
        e.kp = ld_pin(kp + e.start + lane);
        e.val = (u32)ld_pin((const int*)val + e.start + lane);
    }
    return e;
}
__device__ __forceinline__ void esc_apply(float (*acc)[4], const Escapes& e, const int* kp, const u32* val,
                                          const bf16_t* x, int K, int m, int g, int t) {
    const int first = e.count < 32 ? e.count : 32;
    for (int i = 0; i < first; ++i)
        apply_one(acc, __shfl_sync(0xffffffffu, e.kp, i), (u32)__shfl_sync(0xffffffffu, (int)e.val, i), x, K, m, g, t);
    for (int i = e.start + 32; i < e.start + e.count; ++i) apply_one(acc, kp[i], val[i], x, K, m, g, t);
}

#if CLUSTER
#define CLUSTER_ATTR __cluster_dims__(1, CLUSTER, 1)
#else
#define CLUSTER_ATTR
#endif

extern "C" __global__ void __launch_bounds__(32 * R * KW) CLUSTER_ATTR
gemv_mma(const char* wa, const char* wb, int base, const int* esc_off, const int* esc_kp, const u32* esc_val,
         const char* la, const char* lb, int base_lo, const int* esc_off_lo, const int* esc_kp_lo, const u32* esc_val_lo,
         const bf16_t* __restrict__ x, void* __restrict__ out, float* __restrict__ ws, int* __restrict__ cnt,
         int m, int n, int K, int k_per_cta)
{
    extern __shared__ __align__(16) float red[];   // XSMEM: x tile [NTOK][k_per_cta + 8] bf16 first; then [KW][R*16][NTOK]
    __shared__ int is_last;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r = warp % R, kw = warp / R;
    const int g = lane >> 2, t = lane & 3;
    const int S = gridDim.y;
    const int kpw = k_per_cta / KW;
    const int nkb = kpw / 16;
    const int kstart = blockIdx.y * k_per_cta + kw * kpw;
    const long KB = K / 16;
    const long rb = (long)blockIdx.x * R + r;
    const long f0 = (rb * KB + kstart / 16) * 32 + lane;   // this lane's first fragment slot
    Stream hi;
    hi.a = wa; hi.b = wb; hi.base4 = (u32)base * 0x01010101u;
#if HILO
    Stream lo;
    lo.a = la; lo.b = lb; lo.base4 = (u32)base_lo * 0x01010101u;
#endif
    const bf16_t* xp[NT];
    bool tv[NT];
#pragma unroll
    for (int j = 0; j < NT; ++j) {
        const int tok = j * 8 + g;
        tv[j] = tok < m;
        xp[j] = x + (long)(tv[j] ? tok : 0) * K + kstart + 2 * t;
    }
    float acc[NT][4];
#pragma unroll
    for (int j = 0; j < NT; ++j) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;

#if COMP
    const Escapes esc_hi = esc_prefetch(esc_off, esc_kp, esc_val, rb * KB + kstart / 16, nkb, lane);
#if HILO
    const Escapes esc_lo = esc_prefetch(esc_off_lo, esc_kp_lo, esc_val_lo, rb * KB + kstart / 16, nkb, lane);
#endif
#endif
#if XPERM
    // k permuted per 32-k super-block (see pack_frag): each lane's x for two k-blocks is 16 contiguous
    // bytes, so one 128-bit load per n8 tile per slot; a slot holds a pair of k-blocks.
    Frag buf[U][2];
#if HILO
    Frag bufl[U][2];
#endif
    uint4 xb[U][NT];
    const bf16_t* xq[NT];
#pragma unroll
    for (int j = 0; j < NT; ++j) xq[j] = x + (long)(tv[j] ? j * 8 + g : 0) * K + kstart + 8 * t;
    const int npair = nkb / 2;
#pragma unroll
    for (int u = 0; u < U; ++u) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            buf[u][h] = frag_load(hi, f0 + (2 * u + h) * 32);
#if HILO
            bufl[u][h] = frag_load(lo, f0 + (2 * u + h) * 32);
#endif
        }
#pragma unroll
        for (int j = 0; j < NT; ++j) {
            if (tv[j]) xb[u][j] = ldg_x128(xq[j] + 32 * u);
            else { xb[u][j].x = xb[u][j].y = xb[u][j].z = xb[u][j].w = 0u; }
        }
    }
    for (int i = 0; i < npair; i += U) {
#pragma unroll
        for (int u = 0; u < U; ++u) {
            const uint4 a0 = frag_decode(buf[u][0], hi.base4);
            const uint4 a1 = frag_decode(buf[u][1], hi.base4);
#if HILO
            const uint4 al0 = frag_decode(bufl[u][0], lo.base4);
            const uint4 al1 = frag_decode(bufl[u][1], lo.base4);
#endif
            uint4 q[NT];
#pragma unroll
            for (int j = 0; j < NT; ++j) q[j] = xb[u][j];
            const int nx = i + U + u;
            if (nx < npair) {
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    buf[u][h] = frag_load(hi, f0 + (long)(2 * nx + h) * 32);
#if HILO
                    bufl[u][h] = frag_load(lo, f0 + (long)(2 * nx + h) * 32);
#endif
                }
#pragma unroll
                for (int j = 0; j < NT; ++j)
                    if (tv[j]) xb[u][j] = ldg_x128(xq[j] + 32 * nx);
            }
#pragma unroll
            for (int j = 0; j < NT; ++j) {
                mma16816(acc[j], a0, q[j].x, q[j].y);
                mma16816(acc[j], a1, q[j].z, q[j].w);
#if HILO
                mma16816(acc[j], al0, q[j].x, q[j].y);
                mma16816(acc[j], al1, q[j].z, q[j].w);
#endif
            }
        }
    }
#elif XSMEM
    // Stage this CTA's x slice in shared memory (tokens >= m as zeros), rows padded by 16 bytes so the
    // 8 rows an ldmatrix reads fall in distinct banks; W fragments are already being fetched meanwhile.
    Frag buf[U];
#if HILO
    Frag bufl[U];
#endif
#pragma unroll
    for (int u = 0; u < U; ++u) {
        buf[u] = frag_load(hi, f0 + u * 32);
#if HILO
        bufl[u] = frag_load(lo, f0 + u * 32);
#endif
    }
    bf16_t* xs = (bf16_t*)red;
    const int xstride = k_per_cta + 8;
    {
        // cp.async: every 16-byte chunk is issued at once (no register round trip, no serial chain)
        const int vec = k_per_cta / 8;
        const long kc0 = (long)blockIdx.y * k_per_cta;
        const u32 xs_addr = smem_addr(xs);
        for (int i = threadIdx.x; i < NTOK * vec; i += blockDim.x) {
            const int tok = i / vec, v = i % vec;
            const bool valid = tok < m;
            cp_async16(xs_addr + 2 * (tok * xstride + v * 8), x + (long)(valid ? tok : 0) * K + kc0 + v * 8, valid);
        }
        cp_async_wait_all();
    }
    __syncthreads();
    // ldmatrix row addresses: lanes 0-7 rows (tokens) of k 0-7, lanes 8-15 the same rows at k 8-15;
    // for .x4, lanes 16-31 repeat that for the next 8 tokens.
    const int lrow = (lane & 7) + ((lane >> 4) << 3);
    const int lcol = ((lane >> 3) & 1) * 8;
    const u32 xbase = smem_addr(xs) + 2 * (lrow * xstride + kw * kpw + lcol);
    for (int i = 0; i < nkb; i += U) {
#pragma unroll
        for (int u = 0; u < U; ++u) {
            const uint4 a = frag_decode(buf[u], hi.base4);
#if HILO
            const uint4 al = frag_decode(bufl[u], lo.base4);
#endif
            const int nx = i + U + u;
            if (nx < nkb) {
                buf[u] = frag_load(hi, f0 + (long)nx * 32);
#if HILO
                bufl[u] = frag_load(lo, f0 + (long)nx * 32);
#endif
            }
            const u32 kaddr = xbase + 2 * 16 * (i + u);
#pragma unroll
            for (int j = 0; j < NT; j += 2) {
                u32 b0, b1, b2, b3;
                if (j + 1 < NT) {
                    ldsm_x4(kaddr + 2 * (j * 8) * xstride, b0, b1, b2, b3);
                } else {
                    ldsm_x2(kaddr + 2 * (j * 8) * xstride, b0, b1);
                    b2 = b3 = 0u;
                }
                mma16816(acc[j], a, b0, b1);
#if HILO
                mma16816(acc[j], al, b0, b1);
#endif
                if (j + 1 < NT) {
                    mma16816(acc[j + 1], a, b2, b3);
#if HILO
                    mma16816(acc[j + 1], al, b2, b3);
#endif
                }
            }
        }
    }
    __syncthreads();  // x tile no longer needed; smem is reused for the reduction
#else
    // Rolling prefetch: slot u is reloaded with fragment i+U+u right after it is consumed.
    Frag buf[U];
#if HILO
    Frag bufl[U];
#endif
    u32 xb[U][NT][2];
#pragma unroll
    for (int u = 0; u < U; ++u) {
        buf[u] = frag_load(hi, f0 + u * 32);
#if HILO
        bufl[u] = frag_load(lo, f0 + u * 32);
#endif
#pragma unroll
        for (int j = 0; j < NT; ++j) {
            xb[u][j][0] = tv[j] ? ldg_x(xp[j] + u * 16) : 0u;
            xb[u][j][1] = tv[j] ? ldg_x(xp[j] + u * 16 + 8) : 0u;
        }
    }
    for (int i = 0; i < nkb; i += U) {
#pragma unroll
        for (int u = 0; u < U; ++u) {
            const uint4 a = frag_decode(buf[u], hi.base4);
#if HILO
            const uint4 al = frag_decode(bufl[u], lo.base4);
#endif
            u32 b[NT][2];
#pragma unroll
            for (int j = 0; j < NT; ++j) { b[j][0] = xb[u][j][0]; b[j][1] = xb[u][j][1]; }
            const int nx = i + U + u;
            if (nx < nkb) {
                buf[u] = frag_load(hi, f0 + (long)nx * 32);
#if HILO
                bufl[u] = frag_load(lo, f0 + (long)nx * 32);
#endif
#pragma unroll
                for (int j = 0; j < NT; ++j) {
                    xb[u][j][0] = tv[j] ? ldg_x(xp[j] + nx * 16) : 0u;
                    xb[u][j][1] = tv[j] ? ldg_x(xp[j] + nx * 16 + 8) : 0u;
                }
            }
#pragma unroll
            for (int j = 0; j < NT; ++j) {
                mma16816(acc[j], a, b[j][0], b[j][1]);
#if HILO
                mma16816(acc[j], al, b[j][0], b[j][1]);
#endif
            }
        }
    }
#endif
#if COMP
    esc_apply(acc, esc_hi, esc_kp, esc_val, x, K, m, g, t);
#if HILO
    esc_apply(acc, esc_lo, esc_kp_lo, esc_val_lo, x, K, m, g, t);
#endif
#endif

    // C fragment: acc[j][0..1] row g, tokens j*8+2t(+1); acc[j][2..3] row g+8.
    const int rows = R * 16;
    const int total = rows * NTOK;
#pragma unroll
    for (int j = 0; j < NT; ++j) {
        float* p = red + (kw * rows + r * 16 + g) * NTOK + j * 8 + 2 * t;
        p[0] = acc[j][0];
        p[1] = acc[j][1];
        p[8 * NTOK] = acc[j][2];
        p[8 * NTOK + 1] = acc[j][3];
    }
    __syncthreads();
    const long n0 = (long)blockIdx.x * rows;
#if CLUSTER
    for (int e = threadIdx.x; e < total; e += blockDim.x) {
        float v = red[e];
#pragma unroll
        for (int q = 1; q < KW; ++q) v += red[q * total + e];
        red[e] = v;
    }
    cluster_sync();
    const u32 sbase = smem_addr(red);
    const u32 me = cluster_rank();
    for (int e = me + CLUSTER * threadIdx.x; e < total; e += CLUSTER * blockDim.x) {
        const int ri = (e % rows) * NTOK + e / rows;   // e is row-fastest; red is [row][tok]
        float v = 0.f;
#pragma unroll
        for (int q = 0; q < CLUSTER; ++q) v += ld_cluster(sbase + 4 * ri, q);
        const int row = e % rows, tok = e / rows;
        if (tok < m) store_out(out, (long)tok * n + n0 + row, v);
    }
    cluster_sync();  // keep this CTA's shared memory alive until every peer has read it
#else
    for (int e = threadIdx.x; e < total; e += blockDim.x) {
        const int row = e % rows, tok = e / rows;   // row-fastest: coalesced output stores
        float v = 0.f;
#pragma unroll
        for (int q = 0; q < KW; ++q) v += red[q * total + row * NTOK + tok];
        if (tok < m) {
            if (S == 1) store_out(out, (long)tok * n + n0 + row, v);
            else atomicAdd(ws + (n0 + row) * NTOK + tok, v);
        }
    }
    if (S == 1) return;
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) is_last = atomicAdd(cnt + blockIdx.x, 1) == S - 1;
    __syncthreads();
    if (!is_last) return;
    __threadfence();
    for (int e = threadIdx.x; e < total; e += blockDim.x) {
        const int row = e % rows, tok = e / rows;
        if (tok < m) {
            volatile float* p = ws + (n0 + row) * NTOK + tok;
            store_out(out, (long)tok * n + n0 + row, *p);
            *p = 0.f;
        }
    }
    if (threadIdx.x == 0) cnt[blockIdx.x] = 0;
#endif
}
"""

_modules = {}


def kernel(ntok, R, KW, U, hilo, out_f32, comp, cluster, xsmem=0, xperm=0):
    key = (ntok, R, KW, U, hilo, out_f32, comp, cluster, xsmem, xperm)
    if key not in _modules:
        opts = ("--std=c++17", "-arch=sm_90", f"-DNTOK={ntok}", f"-DR={R}", f"-DKW={KW}", f"-DU={U}",
                f"-DHILO={int(hilo)}", f"-DOUTF32={int(out_f32)}", f"-DCOMP={int(comp)}", f"-DCLUSTER={cluster}",
                f"-DXSMEM={int(xsmem)}", f"-DXPERM={int(xperm)}")
        _modules[key] = cp.RawModule(code=SRC, options=opts).get_function("gemv_mma")
    return _modules[key]


def pack_frag(w, kperm=False):
    """[n, K] bf16 -> [n/16, K/16, 256]: per 16x16 block, 32 lanes x 8 elements in mma.m16n8k16 A order.
    kperm: within each 32-k super-block, logical column c of k-block h is physical k
    8*t + 4*h + 2*(c >> 3) + (c & 1) (t = (c % 8) // 2), so a lane's x for two k-blocks is contiguous."""
    n, K = w.shape
    lane = torch.arange(32)
    g, t = lane // 4, lane % 4
    rows = torch.stack([g, g, g + 8, g + 8, g, g, g + 8, g + 8], 1)
    cols = torch.stack([2 * t, 2 * t + 1, 2 * t, 2 * t + 1, 2 * t + 8, 2 * t + 9, 2 * t + 8, 2 * t + 9], 1)
    if kperm:
        sblocks = w.reshape(n // 16, 16, K // 32, 32).permute(0, 2, 1, 3).reshape(n // 16, K // 32, 512)
        halves = []
        for h in (0, 1):
            phys = 8 * ((cols % 8) // 2) + 4 * h + 2 * (cols // 8) + (cols % 2)
            halves.append(sblocks[:, :, (rows * 32 + phys).flatten().to(w.device)])
        return torch.stack(halves, 2).reshape(n // 16, K // 16, 256).contiguous()
    idx = (rows * 16 + cols).flatten().to(w.device)
    blocks = w.reshape(n // 16, 16, K // 16, 16).permute(0, 2, 1, 3).reshape(n // 16, K // 16, 256)
    return blocks[:, :, idx].contiguous()


class Packed:
    """A weight stream ready for the kernel: uncompressed fragments, or the 12-bit planes + escapes."""

    def __init__(self, w, comp, kperm=False):
        frag = pack_frag(w, kperm)                            # [nrb, KB, 256] bf16
        self.comp = comp
        self.kperm = kperm
        dev = w.device
        if not comp:
            self.a, self.b, self.base = frag, None, 0
            self.esc_off = self.esc_kp = self.esc_val = None
            self.nbytes = frag.numel() * 2
            return
        nrb, KB, _ = frag.shape
        bits = frag.view(torch.int16).to(torch.int32) & 0xFFFF
        top7 = (bits >> 8) & 0x7F
        sign = bits >> 15
        counts = torch.bincount(top7.flatten(), minlength=128)
        window = torch.stack([counts[b:b + 8].sum() for b in range(121)])
        base = int(window.argmax())
        off = top7 - base
        inwin = (off >= 0) & (off <= 7)
        code = (sign << 3) | torch.where(inwin, off, torch.zeros_like(off))
        code = code.view(nrb, KB, 32, 8)
        words = (code[..., 0:4] | (code[..., 4:8] << 4)).to(torch.uint8).contiguous()   # [nrb, KB, 32, 4]
        self.a = (bits & 0xFF).to(torch.uint8).contiguous()                              # [nrb, KB, 256]
        self.b = words
        self.base = base
        esc = (~inwin).nonzero()                                                         # sorted (rb, kb, pos)
        rbkb = esc[:, 0] * KB + esc[:, 1]
        self.esc_kp = ((esc[:, 1] << 8) | esc[:, 2]).to(torch.int32).contiguous()
        true_bits = bits[esc[:, 0], esc[:, 1], esc[:, 2]]
        dec_bits = (sign[esc[:, 0], esc[:, 1], esc[:, 2]] << 15) | (base << 8) | (true_bits & 0xFF)
        packed_val = true_bits.to(torch.int64) | (dec_bits.to(torch.int64) << 16)
        self.esc_val = torch.where(packed_val >= 2**31, packed_val - 2**32, packed_val).to(torch.int32).contiguous()
        counts_rbkb = torch.bincount(rbkb, minlength=nrb * KB)
        self.esc_off = torch.cat([torch.zeros(1, dtype=torch.int64, device=dev), counts_rbkb.cumsum(0)]).to(torch.int32)
        self.nbytes = self.a.numel() + self.b.numel()
        self.n_escapes = int(esc.shape[0])
        # Host-side check that decoding the planes (as the kernel does) reproduces every in-window bit pattern.
        c = code.view(nrb, KB, 256)
        hi = ((c & 7) + base) | ((c & 8) << 4)
        dec = (hi << 8) | (bits & 0xFF)
        assert bool(((dec == bits) | ~inwin).all()), "12-bit decode mismatch"


def launch(x, hi, out, ws, cnt, cfg, lo=None, cluster=False, xsmem=False):
    """cfg = (ntok, R, KW, U, S). x [m, K] bf16; hi/lo: Packed; out [m, n] (bf16, or f32 with lo)."""
    ntok, R, KW, U, S = cfg
    m, K = x.shape
    n = out.shape[1]
    hilo = lo is not None
    fn = kernel(ntok, R, KW, U, hilo, out.dtype == torch.float32, hi.comp, S if cluster and S > 1 else 0, int(xsmem),
                int(hi.kperm))
    smem = KW * R * 16 * ntok * 4
    if xsmem:
        smem = max(smem, ntok * (K // S + 8) * 2)
    if smem > 48 * 1024:
        fn.max_dynamic_shared_size_bytes = smem
    stream = cp.cuda.ExternalStream(torch.cuda.current_stream().cuda_stream)
    p = lambda t: np.uint64(t.data_ptr()) if t is not None else np.uint64(0)
    src = lo if hilo else hi
    fn((n // 16 // R, S), (32 * R * KW,),
       (p(hi.a), p(hi.b), np.int32(hi.base), p(hi.esc_off), p(hi.esc_kp), p(hi.esc_val),
        p(src.a), p(src.b), np.int32(src.base), p(src.esc_off), p(src.esc_kp), p(src.esc_val),
        p(x), p(out), p(ws), p(cnt), np.int32(m), np.int32(n), np.int32(K), np.int32(K // S)),
       shared_mem=smem, stream=stream)
    return out


def valid(cfg, m, n, K, xsmem=False, kperm=False):
    ntok, R, KW, U, S = cfg
    if xsmem and ntok * (K // S + 8) * 2 > 200 * 1024:
        return False
    if m > ntok or (n // 16) % R or K % S:
        return False
    kpc = K // S
    if kpc % (KW * 16):
        return False
    nkb = kpc // KW // 16
    step = 2 * U if kperm else U
    return nkb >= step and nkb % step == 0
