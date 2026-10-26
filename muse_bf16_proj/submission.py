# okc: problem=muse_bf16_proj
"""Dense projections: one fused Triton kernel per call.

out[m, n] = x[m, k] @ W[n, k]^T. At decode/verify sizes the weights dominate the traffic, so
the kernels stream W once with swap-AB tiles (W rows are the MMA's M, tokens its N) and
split-K for occupancy. The split-K reduction happens in the same launch: the last CTA to
arrive at a tile (an atomic counter) either sums the FP32 partials the others left in a
workspace, or (REDUCE=1) reads the tile every CTA atomically accumulated into. The router
runs its FP32 weights as a BF16 hi + lo pair, both dotted against the same x tile with FP32
accumulation.

Two kernels share that epilogue: one loads tiles through pointers (cp.async), the other
through TMA tensor descriptors.
"""

import statistics
import time
from typing import TypedDict

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from sglang.srt.layers.quantization.unquant import _bf16_gemm_dispatch_impl
from triton.tools.tensor_descriptor import TensorDescriptor

try:  # raw CUDA for the compressed-weight kernel, compiled in-process by NVRTC
    import cupy as cp
    import numpy as np
except ImportError:  # without CuPy, "c" plans fall back to the bucket-16 Triton plans
    cp = None


class Weights(TypedDict):
    qkv_gate: torch.Tensor  # bfloat16 [2304, 8192]
    o: torch.Tensor         # bfloat16 [8192, 1024]
    pooler: torch.Tensor    # bfloat16 [4096, 8192]
    unpooler: torch.Tensor  # bfloat16 [8192, 4096]
    router: torch.Tensor    # float32 [256, 8192]


class Config(TypedDict):
    m: int
    n: int      # output width; the unpooler's is 1024 up to 8 tokens (this GPU's slice), else 8192
    k: int
    layer: str  # which weight: "qkv_gate", "o", "pooler", "unpooler" or "router"


class Inputs(TypedDict):
    x: torch.Tensor  # bfloat16 [m, k]
    config: Config


TUNE = False            # dev: autotune and self-check in prepare(), print the results
TUNE_BUDGET_S = 210.0
# Which (layers, scored m) to tune; every other key keeps its PLANS entry.
TUNE_GROUPS = ((("router", "unpooler", "qkv_gate", "pooler", "o"), (128, 256)),)
MAX_TRITON_M = 256      # above this, cuBLAS
ROUTER_FP32_MAX_TOKENS = 7  # cuBLAS router fallback: FP32 GEMV up to here, hi/lo GEMMs above (E01)
WS_BYTES = 64 << 20
NUM_COUNTERS = 8192

# A Triton plan is (kind, BLOCK_N, BLOCK_M, BLOCK_K, SPLIT_K, num_warps, num_stages, REDUCE); kind "p" loads
# through pointers, "q" through pointers from a tile-packed copy of W, "t"/"u" through TMA descriptors.
# A "c" plan, (c, NTOK, R, KW, U, S, cluster), runs the compressed-weight CUDA kernel.
# Keyed by (layer, n, bucket of m); missing keys run cuBLAS. Triton plans from E06 (H200),
# "c" plans from H09 (H100).
PLANS = {
    # m = 1
    ("router", 256, 1): ("t", 64, 16, 256, 16, 4, 3, 1),
    ("unpooler", 1024, 1): ("c", 8, 1, 4, 8, 4, 1),
    ("qkv_gate", 2304, 1): ("c", 8, 1, 8, 8, 1, 0),
    ("pooler", 4096, 1): ("c", 8, 1, 8, 8, 1, 0),
    ("o", 8192, 1): ("c", 8, 1, 4, 4, 1, 0),
    # m = 2..8
    ("router", 256, 8): ("t", 64, 16, 128, 32, 4, 4, 1),
    ("unpooler", 1024, 8): ("c", 8, 1, 4, 8, 4, 1),
    ("qkv_gate", 2304, 8): ("c", 8, 1, 4, 8, 2, 1),
    ("pooler", 4096, 8): ("c", 8, 1, 8, 8, 1, 0),
    ("o", 8192, 8): ("p", 64, 16, 128, 1, 4, 4, 0),
    # m = 9..16
    ("router", 256, 16): ("t", 64, 16, 128, 32, 4, 4, 1),
    ("unpooler", 1024, 16): ("q", 64, 16, 128, 8, 4, 4, 1),
    ("qkv_gate", 2304, 16): ("t", 64, 16, 128, 4, 4, 4, 1),
    ("pooler", 4096, 16): ("q", 32, 16, 256, 1, 4, 4, 0),
    ("o", 8192, 16): ("p", 64, 16, 128, 1, 4, 4, 0),
    # m = 17..32
    ("router", 256, 32): ("t", 64, 32, 128, 32, 4, 4, 1),
    ("qkv_gate", 2304, 32): ("t", 64, 32, 128, 4, 4, 4, 1),
    ("pooler", 4096, 32): ("q", 64, 32, 256, 2, 4, 3, 1),
    ("o", 8192, 32): ("p", 64, 32, 128, 1, 4, 4, 0),
    # m = 65..256
    ("router", 256, 128): ("t", 64, 64, 128, 16, 4, 4, 1),
    ("router", 256, 256): ("t", 64, 128, 128, 16, 4, 3, 1),
}


@triton.jit
def _epilogue(acc, out_ptr, ws_ptr, cnt_ptr, M, stride_om, pid_m, pid_n, pid_k,
              BLOCK_N: tl.constexpr, BLOCK_M: tl.constexpr, SPLIT_K: tl.constexpr, REDUCE: tl.constexpr):
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    o_ptrs = out_ptr + offs_m[None, :] * stride_om + offs_n[:, None]
    m_mask = offs_m[None, :] < M
    if SPLIT_K == 1:
        tl.store(o_ptrs, acc.to(out_ptr.dtype.element_ty), mask=m_mask)
    else:
        tile = pid_n * tl.num_programs(0) + pid_m
        local = tl.arange(0, BLOCK_N)[:, None] * BLOCK_M + tl.arange(0, BLOCK_M)[None, :]
        if REDUCE == 0:  # each split leaves its partial; the last one sums them
            ws_tile = ws_ptr + tile * (SPLIT_K * BLOCK_N * BLOCK_M)
            tl.store(ws_tile + pid_k * (BLOCK_N * BLOCK_M) + local, acc, cache_modifier=".cg")
        else:  # every split accumulates into one zeroed tile; the last one reads and re-zeroes it
            ws_tile = ws_ptr + tile * (BLOCK_N * BLOCK_M)
            tl.atomic_add(ws_tile + local, acc, sem="relaxed", scope="gpu")
        tl.debug_barrier()
        arrived = tl.atomic_add(cnt_ptr + tile, 1, sem="acq_rel", scope="gpu")
        if arrived == SPLIT_K - 1:
            if REDUCE == 0:
                total = tl.zeros((BLOCK_N, BLOCK_M), dtype=tl.float32)
                for s in tl.static_range(SPLIT_K):
                    total += tl.load(ws_tile + s * (BLOCK_N * BLOCK_M) + local, cache_modifier=".cg")
            else:
                total = tl.load(ws_tile + local, cache_modifier=".cg")
                tl.store(ws_tile + local, tl.zeros((BLOCK_N, BLOCK_M), dtype=tl.float32), cache_modifier=".cg")
            tl.store(o_ptrs, total.to(out_ptr.dtype.element_ty), mask=m_mask)
            tl.atomic_xchg(cnt_ptr + tile, 0)


@triton.jit(do_not_specialize=["M"])
def _proj_kernel(x_ptr, w_ptr, out_ptr, ws_ptr, cnt_ptr, M, K, stride_xm, stride_wn, stride_om, lo_off,
                 BLOCK_N: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_K: tl.constexpr,
                 SPLIT_K: tl.constexpr, HI_LO: tl.constexpr, REDUCE: tl.constexpr, PACKED: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_k = tl.program_id(2)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_k = tl.arange(0, BLOCK_K)
    k_len = K // SPLIT_K
    k_start = pid_k * k_len
    if PACKED:  # tile-contiguous layout: block (pid_n, k step) is BLOCK_N * BLOCK_K consecutive elements
        w_ptrs = (w_ptr + (pid_n * (K // BLOCK_K) + k_start // BLOCK_K) * (BLOCK_N * BLOCK_K)
                  + tl.arange(0, BLOCK_N)[:, None] * BLOCK_K + offs_k[None, :])
        w_step = BLOCK_N * BLOCK_K
    else:
        w_ptrs = w_ptr + offs_n[:, None] * stride_wn + (k_start + offs_k)[None, :]
        w_step = BLOCK_K
    x_ptrs = x_ptr + offs_m[None, :] * stride_xm + (k_start + offs_k)[:, None]
    m_mask = offs_m[None, :] < M

    acc = tl.zeros((BLOCK_N, BLOCK_M), dtype=tl.float32)
    for _ in range(0, k_len, BLOCK_K):
        xt = tl.load(x_ptrs, mask=m_mask, other=0.0)
        w = tl.load(w_ptrs, eviction_policy="evict_first")
        acc = tl.dot(w, xt, acc)
        if HI_LO:  # the router's lo half sits lo_off elements after the hi half
            w_lo = tl.load(w_ptrs + lo_off, eviction_policy="evict_first")
            acc = tl.dot(w_lo, xt, acc)
        w_ptrs += w_step
        x_ptrs += BLOCK_K
    _epilogue(acc, out_ptr, ws_ptr, cnt_ptr, M, stride_om, pid_m, pid_n, pid_k, BLOCK_N, BLOCK_M, SPLIT_K, REDUCE)


@triton.jit(do_not_specialize=["M"])
def _proj_tma_kernel(x_desc, w_desc, out_ptr, ws_ptr, cnt_ptr, M, K, stride_om,
                     BLOCK_N: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_K: tl.constexpr,
                     SPLIT_K: tl.constexpr, HI_LO: tl.constexpr, REDUCE: tl.constexpr, SWAP: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_k = tl.program_id(2)
    off_m = pid_m * BLOCK_M
    off_n = pid_n * BLOCK_N
    k_len = K // SPLIT_K
    k_start = pid_k * k_len

    if SWAP:  # W rows are the MMA's M (small m)
        acc = tl.zeros((BLOCK_N, BLOCK_M), dtype=tl.float32)
        for kk in range(0, k_len, BLOCK_K):
            k = k_start + kk
            xt = tl.trans(x_desc.load([off_m, k]))  # rows past M arrive as zeros
            acc = tl.dot(w_desc.load([off_n, k]), xt, acc)
            if HI_LO:
                acc = tl.dot(w_desc.load([off_n, k + K]), xt, acc)
    else:  # tokens are the MMA's M (large m)
        acc_mn = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for kk in range(0, k_len, BLOCK_K):
            k = k_start + kk
            xb = x_desc.load([off_m, k])
            acc_mn = tl.dot(xb, tl.trans(w_desc.load([off_n, k])), acc_mn)
            if HI_LO:
                acc_mn = tl.dot(xb, tl.trans(w_desc.load([off_n, k + K])), acc_mn)
        acc = tl.trans(acc_mn)
    _epilogue(acc, out_ptr, ws_ptr, cnt_ptr, M, stride_om, pid_m, pid_n, pid_k, BLOCK_N, BLOCK_M, SPLIT_K, REDUCE)


def _bucket(m: int) -> int:
    """Plan key for m: 1 alone (its cuBLAS fallback differs), 2-8 (the compressed kernel's 8-token
    tile), then powers of two from 16."""
    return 1 if m == 1 else 8 if m <= 8 else max(16, triton.next_power_of_2(m))


def _pack(w, bn, bk):
    """[n, k] -> tile-contiguous: block (i, j) = w[i*bn:(i+1)*bn, j*bk:(j+1)*bk], row-major, blocks ordered by (i, j)."""
    n, k = w.shape
    return w.view(n // bn, bn, k // bk, bk).permute(0, 2, 1, 3).contiguous().view(-1)


def _packed(state, layer, bn, bk):
    """The packed copy of a layer's weight for this tiling; made in prepare(), never in kernel_fn."""
    key = (layer, bn, bk)
    if key not in state["packed"]:
        if layer == "router":
            state["packed"][key] = torch.cat([_pack(state["router_hi"], bn, bk), _pack(state["router_lo"], bn, bk)])
        else:
            state["packed"][key] = _pack(state[layer], bn, bk)
    return state["packed"][key]


def _launch(x, w, out, plan, state, hi_lo):
    kind, bn, bm, bk, sk, nw, ns, red = plan
    m, k = x.shape
    n = out.shape[1]
    grid = (triton.cdiv(m, bm), n // bn, sk)
    ws = state["ws_acc"] if red else state["ws_part"]
    meta = dict(BLOCK_N=bn, BLOCK_M=bm, BLOCK_K=bk, SPLIT_K=sk, HI_LO=hi_lo, REDUCE=red, num_warps=nw, num_stages=ns)
    if kind == "q":  # w is the packed copy: [hi tiles | lo tiles] for the router
        lo_off = w.numel() // 2 if hi_lo else 0
        _proj_kernel[grid](x, w, out, ws, state["cnt"], m, k, x.stride(0), 0, out.stride(0), lo_off,
                           PACKED=True, **meta)
    elif kind in ("t", "u"):  # "u": unswapped, tokens as the MMA's M
        x_desc = TensorDescriptor(x, [m, k], [x.stride(0), 1], [bm, bk])
        w_desc = TensorDescriptor(w, [n, w.shape[1]], [w.stride(0), 1], [bn, bk])
        _proj_tma_kernel[grid](x_desc, w_desc, out, ws, state["cnt"], m, k, out.stride(0), SWAP=kind == "t", **meta)
    else:
        _proj_kernel[grid](x, w, out, ws, state["cnt"], m, k, x.stride(0), w.stride(0), out.stride(0), k if hi_lo else 0,
                           PACKED=False, **meta)
    return out


def _fits(plan, m, n, k):
    kind, bn, bm, bk, sk, _, _, red = plan
    if n % bn or k % (sk * bk) or bm > max(16, triton.next_power_of_2(m)):
        return False
    tiles = (n // bn) * triton.cdiv(m, bm)
    ws_tiles = sk if red == 0 else 1
    return sk == 1 or (tiles <= NUM_COUNTERS and tiles * ws_tiles * bn * bm * 4 <= WS_BYTES)


def _candidates(m, n, k, layer):
    """Plans to time for this (layer, bucket of m), from E04's results: atomic reduction (REDUCE=1)
    for split-K, tile-packed weights ("q") for streaming, and a wider router search."""
    bucket = _bucket(m)
    tm = max(16, bucket)
    plans = []

    def add(kind, bn, bm, bk, sk, nw, ns, red):
        plan = (kind, bn, min(bm, tm), bk, sk, nw, ns, red if sk > 1 else 0)
        if plan not in plans and _fits(plan, bucket, n, k) and k // sk >= 2 * bk:
            plans.append(plan)

    if bucket >= 128:  # large m: wide W tiles to cut x re-reads from L2 (traffic ~ n / BLOCK_N), split-K for CTAs
        bases = [("u", 128, 128, 64, 8, 4), ("u", 256, 128, 64, 8, 3), ("u", 128, 64, 64, 4, 4), ("u", 256, 64, 64, 8, 4),
                 ("u", 128, 256, 64, 8, 3), ("t", 256, 128, 64, 8, 3), ("t", 128, 128, 64, 8, 4)]
        if layer == "router":
            bases += [("t", 64, 128, 64, 4, 4), ("u", 64, 128, 64, 4, 4)]
        for kind, bn, bm, bk, nw, ns in bases:
            if n % bn:
                continue
            tiles = (n // bn) * triton.cdiv(bucket, min(bm, tm))
            sk = 1
            while tiles * sk * 2 <= 160 and k // (sk * 2) >= 2 * bk:
                sk *= 2
            for split in sorted({sk, max(1, sk // 2)}):
                add(kind, bn, bm, bk, split, nw, ns, 1)
    elif layer == "router" and bucket <= 32:
        for bn, bk, sk, ns in [(64, 128, 16, 4), (64, 128, 32, 4), (64, 64, 32, 8), (64, 256, 8, 3), (64, 256, 16, 3),
                               (32, 128, 16, 6), (32, 128, 32, 4), (32, 256, 8, 4), (128, 128, 16, 4), (128, 128, 32, 4),
                               (128, 64, 64, 4)]:
            add("t", bn, tm, bk, sk, 4, ns, 1)
        add("t", 64, tm, 128, 16, 8, 4, 1)
        for bn, bk, sk, ns in [(64, 128, 16, 4), (64, 128, 32, 4), (32, 256, 8, 4), (32, 128, 16, 6)]:
            add("q", bn, tm, bk, sk, 4, ns, 1)
    elif layer == "router":
        for bn, bm, bk, sk, nw, ns in [(64, 128, 64, 32, 4, 4), (64, 128, 128, 16, 4, 3), (64, 128, 64, 16, 4, 4),
                                       (64, 128, 128, 32, 4, 3), (32, 128, 64, 32, 4, 4), (32, 128, 128, 16, 4, 4),
                                       (64, 64, 64, 32, 4, 4), (64, 64, 128, 16, 4, 4), (128, 128, 64, 32, 8, 4),
                                       (64, 256, 64, 32, 4, 3)]:
            add("t", bn, bm, bk, sk, nw, ns, 1)
    elif layer == "unpooler" and n == 1024:  # the M <= 8 slice: 8 MB, few output tiles
        for bn, bk, sk, ns in [(32, 128, 4, 6), (32, 128, 8, 4), (64, 128, 8, 4), (64, 128, 4, 4), (64, 256, 4, 3),
                               (128, 128, 8, 4), (128, 128, 16, 4), (32, 256, 4, 4), (64, 64, 16, 8)]:
            add("t", bn, tm, bk, sk, 4, ns, 1)
        for bn, bk, sk, ns in [(64, 128, 8, 4), (32, 256, 4, 4), (64, 256, 4, 3), (16, 256, 4, 4)]:
            add("q", bn, tm, bk, sk, 4, ns, 1)
    elif layer == "qkv_gate":
        for red in (0, 1):
            add("t", 64, tm, 128, 4, 4, 4, red)
            add("q", 64, tm, 128, 4, 4, 4, red)
        for kind, bn, bk, sk, ns in [("t", 64, 128, 8, 4), ("t", 128, 128, 8, 4), ("t", 32, 128, 4, 6), ("t", 64, 256, 4, 3),
                                     ("t", 64, 64, 4, 8), ("q", 64, 256, 4, 3), ("q", 32, 256, 4, 4), ("q", 128, 128, 8, 4)]:
            add(kind, bn, tm, bk, sk, 4, ns, 1)
    else:  # o, pooler, full unpooler: enough output tiles to stream without (much) split-K
        for kind in ("p", "q"):
            for bn, bk, sk, ns in [(32, 256, 1, 4), (64, 256, 1, 3), (64, 128, 1, 4), (64, 256, 2, 3), (64, 128, 2, 4)]:
                add(kind, bn, tm, bk, sk, 4, ns, 1)
        for kind, bn, bk, sk, ns in [("q", 128, 128, 1, 4), ("q", 128, 128, 2, 4), ("q", 16, 512, 1, 3), ("t", 64, 128, 2, 4)]:
            add(kind, bn, tm, bk, sk, 4, ns, 1)
    return plans


# ---------------------------------------------------------------- compressed-weight CUDA kernel ("c" plans)
#
# A Marlin-style GEMV-MMA for m <= 8: W repacked into mma.m16n8k16 A-fragment order and stored losslessly
# in 12 bits per weight (low byte + 4-bit sign/exponent-window code; the ~1e-4 of weights outside the
# window are corrected exactly), decoded in registers. dev/mma_gemv.py has the development version,
# EXPERIMENTS.md H05-H09 the measurements.

_CUDA_SRC = r"""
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
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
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
    const int k = kb * 16 + 2 * (owner & 3) + (el & 1) + 8 * (el >> 2);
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
    extern __shared__ float red[];          // [KW][R*16][NTOK]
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

_CUDA_MODULES = {}


def _cuda_kernel(ntok, R, KW, U, hilo, out_f32, comp, cluster):
    key = (ntok, R, KW, U, hilo, out_f32, comp, cluster)
    if key not in _CUDA_MODULES:
        opts = ("--std=c++17", "-arch=sm_90", f"-DNTOK={ntok}", f"-DR={R}", f"-DKW={KW}", f"-DU={U}",
                f"-DHILO={int(hilo)}", f"-DOUTF32={int(out_f32)}", f"-DCOMP={int(comp)}", f"-DCLUSTER={cluster}")
        _CUDA_MODULES[key] = cp.RawModule(code=_CUDA_SRC, options=opts).get_function("gemv_mma")
    return _CUDA_MODULES[key]


def _pack_frag(w):
    """[n, K] bf16 -> [n/16, K/16, 256]: per 16x16 block, 32 lanes x 8 elements in mma.m16n8k16 A order."""
    n, K = w.shape
    lane = torch.arange(32)
    g, t = lane // 4, lane % 4
    rows = torch.stack([g, g, g + 8, g + 8, g, g, g + 8, g + 8], 1)
    cols = torch.stack([2 * t, 2 * t + 1, 2 * t, 2 * t + 1, 2 * t + 8, 2 * t + 9, 2 * t + 8, 2 * t + 9], 1)
    idx = (rows * 16 + cols).flatten().to(w.device)
    blocks = w.reshape(n // 16, 16, K // 16, 16).permute(0, 2, 1, 3).reshape(n // 16, K // 16, 256)
    return blocks[:, :, idx].contiguous()


class _Packed:
    """A weight stream ready for the kernel: uncompressed fragments, or the 12-bit planes + escapes."""

    def __init__(self, w, comp):
        frag = _pack_frag(w)                                   # [nrb, KB, 256] bf16
        self.comp = comp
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


def _cuda_launch(x, hi, out, ws, cnt, cfg, lo=None, cluster=False):
    """cfg = (ntok, R, KW, U, S). x [m, K] bf16; hi/lo: _Packed; out [m, n] (bf16, or f32 with lo)."""
    ntok, R, KW, U, S = cfg
    m, K = x.shape
    n = out.shape[1]
    hilo = lo is not None
    fn = _cuda_kernel(ntok, R, KW, U, hilo, out.dtype == torch.float32, hi.comp, S if cluster and S > 1 else 0)
    smem = KW * R * 16 * ntok * 4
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


def _cuda_project(x, layer, n, state, plan):
    _, ntok, R, KW, U, S, cluster = plan
    packed = state["compressed"][(layer, n)]
    out = torch.empty((x.shape[0], n), dtype=torch.bfloat16, device=x.device)
    return _cuda_launch(x, packed, out, state["cuda_ws"], state["cuda_cnt"], (ntok, R, KW, U, S), cluster=bool(cluster))


def _cublas(x, layer, n, state):
    if layer != "router":
        return _bf16_gemm_dispatch_impl(x, state[layer][:n], None)
    if x.shape[0] <= ROUTER_FP32_MAX_TOKENS:
        return F.linear(x.float(), state["router"])
    output = torch.mm(x, state["router_hi_t"], out_dtype=torch.float32)
    output += torch.mm(x, state["router_lo_t"], out_dtype=torch.float32)
    return output


def _project(x, layer, n, state, plan):
    if plan[0] == "c":
        return _cuda_project(x, layer, n, state, plan)
    hi_lo = layer == "router"
    if plan[0] == "q":
        w = _packed(state, layer, plan[1], plan[3])
    else:
        w = state["router_hl"] if hi_lo else state[layer]
    out = torch.empty((x.shape[0], n), dtype=torch.float32 if hi_lo else torch.bfloat16, device=x.device)
    return _launch(x, w, out, plan, state, hi_lo)


# ---------------------------------------------------------------- dev-time tuning (TUNE)

LAYER_K = {"qkv_gate": 8192, "o": 1024, "pooler": 8192, "unpooler": 4096, "router": 8192}
LAYER_N = {"qkv_gate": 2304, "o": 8192, "pooler": 4096, "unpooler": 8192, "router": 256}


def _out_n(layer, m):
    return 1024 if layer == "unpooler" and m <= 8 else LAYER_N[layer]


def _graph_times_us(fn, flush, reps=30):
    """Median time of one CUDA-graph replay of fn after an L2 flush, as the judge times it."""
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


def _tune(state, weights, incumbents):
    t0 = time.time()
    props = torch.cuda.get_device_properties(0)
    print(f"OKC| torch {torch.__version__} triton {triton.__version__} {props.name} sms {props.multi_processor_count}", flush=True)
    flush = torch.empty(512 << 20, dtype=torch.uint8, device="cuda")
    # The judge subtracts a replay's fixed cost: one tiny kernel's graph minus the second kernel's increment.
    tiny = torch.zeros(1, device="cuda")
    one = _graph_times_us(lambda: tiny.add_(1), flush, reps=60)
    two = _graph_times_us(lambda: (tiny.add_(1), tiny.add_(1)), flush, reps=60)
    overhead = 2 * one - two
    print(f"OKC| replay overhead {overhead:.2f}us (one {one:.2f} two {two:.2f}); times below are net of it", flush=True)
    gen = torch.Generator(device="cuda").manual_seed(1)
    # One key per (layer, n, bucket of m), timed at its first scored m: the router first (largest
    # expected gain), then small m, then large m, so a budget cut-off lands on large-m shapes.
    keys = {}
    for layers, ms in TUNE_GROUPS:
        for layer in layers:
            for m in ms:
                keys.setdefault((layer, _out_n(layer, m), _bucket(m)), m)
    plans, errors = {}, {}
    for (layer, n, bucket), m in keys.items():
        k = LAYER_K[layer]
        x = torch.randn((m, k), device="cuda", generator=gen).to(torch.bfloat16)
        base = _graph_times_us(lambda: _cublas(x, layer, n, state), flush) - overhead
        incumbent = incumbents.get((layer, n, bucket))
        cands = ([incumbent] if incumbent else []) + [p for p in _candidates(m, n, k, layer) if p != incumbent]
        if time.time() - t0 > TUNE_BUDGET_S:
            cands = []
        results = []
        for plan in cands:
            try:
                results.append((_graph_times_us(lambda: _project(x, layer, n, state, plan), flush) - overhead, plan))
            except Exception as e:  # out of shared memory, unsupported layout and the like
                errors.setdefault(f"{plan[0]} {type(e).__name__}: {str(e)[:120]}", []).append(plan)
            if time.time() - t0 > TUNE_BUDGET_S:
                break
        results.sort()
        best_us, best = results[0] if results else (float("inf"), None)
        # Replace cuBLAS only with a clear margin: in-prepare() ties have lost in the judge (E03).
        plans[(layer, n, bucket)] = best if best_us < 0.98 * base else None
        top = " ".join(f"{p[0]}{p[1:]}={t:.2f}" for t, p in results[:4])
        inc = next((f"{t:.2f}" for t, p in results if p == incumbent), "-")
        print(f"OKC| {layer} n{n} b{bucket} m{m}: cublas {base:.2f} inc {inc} n{len(results)} | {top}", flush=True)
    for msg, failed in errors.items():
        print(f"OKC| ERR x{len(failed)} {msg} e.g. {failed[0]}", flush=True)
    print(f"OKC| tuned in {time.time() - t0:.1f}s", flush=True)
    return plans


def _self_check(state, weights, plans):
    """Check each plan against an FP64 reference at a few m; drop failures to cuBLAS."""
    gen = torch.Generator(device="cuda").manual_seed(2)
    for (layer, n, bucket), plan in list(plans.items()):
        if plan is None:
            continue
        k = LAYER_K[layer]
        tol = 2e-5 if layer == "router" else 2e-3
        worst = 0.0
        for m in [1] if bucket == 1 else sorted({bucket, bucket // 2 + 1, 2 if bucket == 16 else bucket - 3}):
            if _out_n(layer, m) != n:
                m = 8 if n == 1024 else max(m, 9)
            x = torch.randn((m, k), device="cuda", generator=gen).to(torch.bfloat16)
            ref = x.double() @ weights[layer][:n].double().T
            for _ in range(2):  # twice: the counters and accumulators must reset between calls
                out = _project(x, layer, n, state, plan)
            worst = max(worst, float((out.double() - ref).norm() / ref.norm()))
        ok = worst < tol
        print(f"OKC| check {layer} n{n} b{bucket} {plan}: err {worst:.2e} {'ok' if ok else 'FAIL'}", flush=True)
        if not ok:
            plans[(layer, n, bucket)] = None
    torch.cuda.synchronize()


# ---------------------------------------------------------------- the interface

def prepare(weights: Weights) -> dict:
    state = {name: weight.contiguous() for name, weight in weights.items()}
    router = weights["router"]
    router_hi = router.to(torch.bfloat16)
    router_lo = (router - router_hi.float()).to(torch.bfloat16)
    state["router_hi_t"] = router_hi.t().contiguous()
    state["router_lo_t"] = router_lo.t().contiguous()
    state["router_hi"], state["router_lo"] = router_hi, router_lo
    state["router_hl"] = torch.cat([router_hi, router_lo], dim=1).contiguous()  # [256, 2K]: hi | lo
    state["packed"] = {}
    state["ws_part"] = torch.empty(WS_BYTES // 4, dtype=torch.float32, device=router.device)
    state["ws_acc"] = torch.zeros(WS_BYTES // 4, dtype=torch.float32, device=router.device)  # kept zeroed
    state["cnt"] = torch.zeros(NUM_COUNTERS, dtype=torch.int32, device=router.device)
    state["compressed"] = {}
    state["cuda_ws"] = torch.zeros(8192 * 32, dtype=torch.float32, device=router.device)  # kept zeroed
    state["cuda_cnt"] = torch.zeros(4096, dtype=torch.int32, device=router.device)
    if cp is None:  # no CuPy: run the bucket-16 Triton plans instead
        for key, plan in list(PLANS.items()):
            if plan and plan[0] == "c":
                PLANS[key] = PLANS.get((key[0], key[1], 16))
    for (layer, n, _), plan in PLANS.items():
        if plan and plan[0] == "c" and (layer, n) not in state["compressed"]:
            state["compressed"][(layer, n)] = _Packed(state[layer][:n].contiguous(), comp=True)
    if TUNE:
        PLANS.update(_tune(state, weights, dict(PLANS)))
        _self_check(state, weights, PLANS)
        print("OKC| PLANS " + repr({key: plan for key, plan in PLANS.items() if plan}), flush=True)
    for (layer, n, bucket), plan in PLANS.items():  # compile every plan (and pack its weights) up front
        if plan:
            _project(torch.zeros((max(bucket, 1), LAYER_K[layer]), dtype=torch.bfloat16, device=router.device), layer, n, state, plan)
    torch.cuda.synchronize()
    return state


def kernel_fn(data: Inputs, state: dict) -> torch.Tensor:
    """Return x @ W[:n].T, where W is weights[config["layer"]]: bfloat16, or float32 for the router."""
    x = data["x"]
    layer, n = data["config"]["layer"], data["config"]["n"]
    m, k = x.shape
    plan = PLANS.get((layer, n, _bucket(m))) if m <= MAX_TRITON_M else None
    if plan is None or (plan[0] == "t" and x.data_ptr() % 16):
        return _cublas(x, layer, n, state)
    return _project(x.contiguous(), layer, n, state, plan)

# -----------------------------------------------------------------------------
# H16 mechanical flatten source map (2026-10-24 PT):
#   E09 fallback: dev/versions/e09.py
#     git commit 5305a1cfdceb1f81325aa60179dc5b06f789632c
#     git blob   f490f9d7ce0a00e8e63d80e18881374d06edd543
#   k-permuted/RW CUDA: dev/mma_gemv.py
#     git commit c22de07daa8eba4c0bac6f9bb1ddaaed7651e764
#     git blob   c5f6d644c1b6a94e0f479d660da1013a63e15bfc
#   validated dispatch: dev/versions/h15_b1.py
#     git commit b78856bb9bbcd12bc85ba990e0649f8d1549b0eb
#     git blob   2e5cc9db65231a712c9ae534c58aa1a02b40d2a5
# The block below is the full mma_gemv.py source; the final block implements only
# H15's selected dispatch.  There are no repository-local imports in this snapshot.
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
    const int k = (kb >> 1) * 32 + 8 * (owner & 3) + 4 * (kb & 1) + 2 * (el >> 2) + (el & 1);   // permuted k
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
    // Warp (r, kw) owns RW consecutive row blocks of 16 rows and the kw-th K slice of this CTA's K range.
    // k is permuted per 32-k super-block (pack_frag), so each lane's x for a pair of k-blocks is one
    // 16-byte load, reused for all RW row blocks.
    extern __shared__ __align__(16) float red[];   // [KW][R*RW*16][NTOK]
    __shared__ int is_last;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r = warp % R, kw = warp / R;
    const int g = lane >> 2, t = lane & 3;
    const int S = gridDim.y;
    const int kpw = k_per_cta / KW;
    const int nkb = kpw / 16;
    const int kstart = blockIdx.y * k_per_cta + kw * kpw;
    const long KB = K / 16;
    const long rb0 = ((long)blockIdx.x * R + r) * RW;
    long f0[RW];
#pragma unroll
    for (int rr = 0; rr < RW; ++rr) f0[rr] = ((rb0 + rr) * KB + kstart / 16) * 32 + lane;
    Stream hi;
    hi.a = wa; hi.b = wb; hi.base4 = (u32)base * 0x01010101u;
#if HILO
    Stream lo;
    lo.a = la; lo.b = lb; lo.base4 = (u32)base_lo * 0x01010101u;
#endif
    bool tv[NT];
    const bf16_t* xq[NT];
#pragma unroll
    for (int j = 0; j < NT; ++j) {
        tv[j] = j * 8 + g < m;
        xq[j] = x + (long)(tv[j] ? j * 8 + g : 0) * K + kstart + 8 * t;
    }
    float acc[RW][NT][4];
#pragma unroll
    for (int rr = 0; rr < RW; ++rr)
#pragma unroll
        for (int j = 0; j < NT; ++j) acc[rr][j][0] = acc[rr][j][1] = acc[rr][j][2] = acc[rr][j][3] = 0.f;
#if COMP
    Escapes esc_hi[RW];
#pragma unroll
    for (int rr = 0; rr < RW; ++rr) esc_hi[rr] = esc_prefetch(esc_off, esc_kp, esc_val, (rb0 + rr) * KB + kstart / 16, nkb, lane);
#if HILO
    Escapes esc_lo[RW];
#pragma unroll
    for (int rr = 0; rr < RW; ++rr) esc_lo[rr] = esc_prefetch(esc_off_lo, esc_kp_lo, esc_val_lo, (rb0 + rr) * KB + kstart / 16, nkb, lane);
#endif
#endif

    // Rolling prefetch over pairs of k-blocks: slot u is reloaded right after it is consumed.
    Frag buf[U][RW][2];
#if HILO
    Frag bufl[U][RW][2];
#endif
    uint4 xb[U][NT];
    const int npair = nkb / 2;
#pragma unroll
    for (int u = 0; u < U; ++u) {
#pragma unroll
        for (int rr = 0; rr < RW; ++rr)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                buf[u][rr][h] = frag_load(hi, f0[rr] + (2 * u + h) * 32);
#if HILO
                bufl[u][rr][h] = frag_load(lo, f0[rr] + (2 * u + h) * 32);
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
            uint4 q[NT];
#pragma unroll
            for (int j = 0; j < NT; ++j) q[j] = xb[u][j];
            uint4 a[RW][2];
#if HILO
            uint4 al[RW][2];
#endif
#pragma unroll
            for (int rr = 0; rr < RW; ++rr)
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    a[rr][h] = frag_decode(buf[u][rr][h], hi.base4);
#if HILO
                    al[rr][h] = frag_decode(bufl[u][rr][h], lo.base4);
#endif
                }
            const int nx = i + U + u;
            if (nx < npair) {
#pragma unroll
                for (int rr = 0; rr < RW; ++rr)
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        buf[u][rr][h] = frag_load(hi, f0[rr] + (long)(2 * nx + h) * 32);
#if HILO
                        bufl[u][rr][h] = frag_load(lo, f0[rr] + (long)(2 * nx + h) * 32);
#endif
                    }
#pragma unroll
                for (int j = 0; j < NT; ++j)
                    if (tv[j]) xb[u][j] = ldg_x128(xq[j] + 32 * nx);
            }
#pragma unroll
            for (int rr = 0; rr < RW; ++rr)
#pragma unroll
                for (int j = 0; j < NT; ++j) {
                    mma16816(acc[rr][j], a[rr][0], q[j].x, q[j].y);
                    mma16816(acc[rr][j], a[rr][1], q[j].z, q[j].w);
#if HILO
                    mma16816(acc[rr][j], al[rr][0], q[j].x, q[j].y);
                    mma16816(acc[rr][j], al[rr][1], q[j].z, q[j].w);
#endif
                }
        }
    }
#if COMP
#pragma unroll
    for (int rr = 0; rr < RW; ++rr) {
        esc_apply(acc[rr], esc_hi[rr], esc_kp, esc_val, x, K, m, g, t);
#if HILO
        esc_apply(acc[rr], esc_lo[rr], esc_kp_lo, esc_val_lo, x, K, m, g, t);
#endif
    }
#endif

    // C fragment: acc[rr][j][0..1] row g, tokens j*8+2t(+1); [2..3] row g+8.
    const int rows = R * RW * 16;
    const int total = rows * NTOK;
#pragma unroll
    for (int rr = 0; rr < RW; ++rr)
#pragma unroll
        for (int j = 0; j < NT; ++j) {
            float* p = red + (kw * rows + (r * RW + rr) * 16 + g) * NTOK + j * 8 + 2 * t;
            p[0] = acc[rr][j][0];
            p[1] = acc[rr][j][1];
            p[8 * NTOK] = acc[rr][j][2];
            p[8 * NTOK + 1] = acc[rr][j][3];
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


def kernel(ntok, R, RW, KW, U, hilo, out_f32, comp, cluster):
    key = (ntok, R, RW, KW, U, hilo, out_f32, comp, cluster)
    if key not in _modules:
        opts = ("--std=c++17", "-arch=sm_90", f"-DNTOK={ntok}", f"-DR={R}", f"-DRW={RW}", f"-DKW={KW}", f"-DU={U}",
                f"-DHILO={int(hilo)}", f"-DOUTF32={int(out_f32)}", f"-DCOMP={int(comp)}", f"-DCLUSTER={cluster}")
        _modules[key] = cp.RawModule(code=SRC, options=opts).get_function("gemv_mma")
    return _modules[key]


def pack_frag(w, kperm=True):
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

    def __init__(self, w, comp, kperm=True):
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


def launch(x, hi, out, ws, cnt, cfg, lo=None, cluster=False):
    """cfg = (ntok, R, RW, KW, U, S): R x RW row blocks and KW K-slices per CTA, U k-block pairs in flight
    per warp, S split-K CTAs. x [m, K] bf16; hi/lo: Packed (k-permuted); out [m, n] (bf16, or f32 with lo)."""
    ntok, R, RW, KW, U, S = cfg
    m, K = x.shape
    n = out.shape[1]
    hilo = lo is not None
    assert hi.kperm, "the kernel reads k-permuted fragments"
    fn = kernel(ntok, R, RW, KW, U, hilo, out.dtype == torch.float32, hi.comp, S if cluster and S > 1 else 0)
    smem = KW * R * RW * 16 * ntok * 4
    if smem > 48 * 1024:
        fn.max_dynamic_shared_size_bytes = smem
    stream = cp.cuda.ExternalStream(torch.cuda.current_stream().cuda_stream)
    p = lambda t: np.uint64(t.data_ptr()) if t is not None else np.uint64(0)
    src = lo if hilo else hi
    fn((n // 16 // (R * RW), S), (32 * R * KW,),
       (p(hi.a), p(hi.b), np.int32(hi.base), p(hi.esc_off), p(hi.esc_kp), p(hi.esc_val),
        p(src.a), p(src.b), np.int32(src.base), p(src.esc_off), p(src.esc_kp), p(src.esc_val),
        p(x), p(out), p(ws), p(cnt), np.int32(m), np.int32(n), np.int32(K), np.int32(K // S)),
       shared_mem=smem, stream=stream)
    return out


def valid(cfg, m, n, K):
    ntok, R, RW, KW, U, S = cfg
    if m > ntok or (n // 16) % (R * RW) or K % S:
        return False
    kpc = K // S
    if kpc % (KW * 32):
        return False
    nkb = kpc // KW // 16
    return nkb >= 2 * U and nkb % (2 * U) == 0

# ---------------------------------------------------------------- H15 B1 dispatch
_E09_PREPARE = prepare
_E09_KERNEL_FN = kernel_fn

# (NTOK, R, RW, KW, U, S), cluster.  All 11 entries passed H14's confirmation gate.
B1_PLANS = {
    ("qkv_gate", 2304, 1): ((8, 1, 1, 8, 4, 1), False),
    ("unpooler", 1024, 1): ((8, 1, 1, 8, 4, 1), False),
    ("router", 256, 1): ((8, 1, 1, 8, 2, 8), True),
    ("qkv_gate", 2304, 8): ((8, 1, 1, 8, 4, 1), False),
    ("pooler", 4096, 8): ((8, 1, 1, 8, 4, 1), False),
    ("unpooler", 1024, 8): ((8, 1, 1, 8, 4, 1), False),
    ("router", 256, 8): ((8, 1, 1, 8, 2, 8), True),
    ("qkv_gate", 2304, 16): ((16, 1, 2, 4, 4, 4), True),
    ("pooler", 4096, 16): ((16, 1, 2, 4, 4, 2), True),
    ("unpooler", 8192, 16): ((16, 2, 1, 4, 4, 1), False),
    ("router", 256, 16): ((16, 1, 1, 8, 2, 8), True),
}


def _b1_project(x, layer, n, state, plan):
    cfg, cluster = plan
    if layer == "router":
        hi = state["b1_router_hi"]
        lo = state["b1_router_lo"]
        dtype = torch.float32
    else:
        hi = state["b1_packed"][(layer, n)]
        lo = None
        dtype = torch.bfloat16
    out = torch.empty((x.shape[0], n), dtype=dtype, device=x.device)
    return launch(x.contiguous(), hi, out, state["cuda_ws"], state["cuda_cnt"],
                  cfg, lo, cluster=cluster)


def prepare(weights):
    state = _E09_PREPARE(weights)
    state["b1_packed"] = {}
    for layer, n in sorted({(layer, n) for layer, n, _ in B1_PLANS if layer != "router"}):
        state["b1_packed"][(layer, n)] = Packed(state[layer][:n].contiguous(), comp=True,
                                                kperm=True)
    state["b1_router_hi"] = Packed(state["router_hi"], comp=False, kperm=True)
    state["b1_router_lo"] = Packed(state["router_lo"], comp=False, kperm=True)
    for (layer, n, bucket), plan in B1_PLANS.items():
        K = state["router_hi"].shape[1] if layer == "router" else state[layer].shape[1]
        x = torch.zeros((bucket, K), dtype=torch.bfloat16, device=state["router_hi"].device)
        _b1_project(x, layer, n, state, plan)
    torch.cuda.synchronize()
    return state


def kernel_fn(data, state):
    x = data["x"]
    layer, n = data["config"]["layer"], data["config"]["n"]
    plan = B1_PLANS.get((layer, n, _bucket(x.shape[0])))
    if plan is not None:
        return _b1_project(x, layer, n, state, plan)
    return _E09_KERNEL_FN(data, state)
