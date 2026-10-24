# okc: problem=muse_decode_layer
"""One Muse Spark Open decoder layer (TP8/EP8, one H200), built on SGLang's path
(baseline.py, SGLang commit a55ab7d5) with these kernels replaced:

  experts       a Triton NVFP4 x BF16 grouped GEMV/GEMM pair instead of moe_align_block_size,
                two Marlin GEMMs and silu_and_mul. The E2M1 codes are repacked losslessly in
                prepare() (byte j of each 256-wide K block holds elements j and j + 128) so
                activations load contiguously; codes are expanded to FP16 with bit tricks
                (exact: e2m1 * 2^-14), scaled by the E4M3 block scales in FP16 (exact) and fed
                to FP16 tensor-core dots with FP32 accumulation; the FP32 tensor scale is
                applied to the accumulator. The pre-expert RMSNorm is folded into the first
                GEMM (x * (1 + w) in the K loop, the row's 1/rms applied to the accumulator)
                and SiLU(gate) * up into its epilogue. Token lists per local expert come from
                one small kernel on the router's side stream (hidden behind the pooler).
  post-expert   one Triton kernel: (1 + w) scale, RMSNorm and the routing-weighted sum.
  qk prep       one Triton kernel for the QK RMSNorm, interleaved RoPE (SGLang's cos/sin
                table), the FP8 query cast and the FP8 k/v cache stores (FusedQKNorm, three
                casts and store_cache before).
  ffn boundary  one Triton kernel that reads the unpooler's 1024-column slice directly (no
                zero pad) up to 8 tokens.
  attention     optionally (per shape) muse_attention_decode's fused Triton kernel: QK norm,
                RoPE, cache store, split-KV attention over page-table gathers, in-kernel split
                merge and RMSNorm x sigmoid(gate) in one launch, instead of qk prep + FA3 +
                FusedRMSNormGate.
  L2 prefetch   optionally (per shape), while attention runs, a side-stream kernel issues
                prefetch.global.L2 for the o projection and the head of the pooler, which the
                next GEMMs then partly read from L2.

Each replacement is self-checked against SGLang's own kernels in prepare() (untimed); a
replacement that fails its check falls back to SGLang's path. prepare() also times the
expert path against Marlin per token count and keeps whichever is faster."""

import math
import statistics
import time
import traceback
import types
from typing import TypedDict

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from sgl_kernel.flash_attn import flash_attn_with_kvcache
from sgl_kernel.scalar_type import scalar_types
from torch import nn

from sglang.kernels.ops.activation.activation import silu_and_mul
from sglang.kernels.ops.kvcache.kvcache import store_cache
from sglang.kernels.ops.moe.moe_wna16_marlin import moe_wna16_marlin_gemm
from sglang.kernels.ops.muse_spark_v12.fused_muse_spark_routing import FusedMuseSparkRouting
from sglang.kernels.ops.muse_spark_v12.fused_norm_gate import FusedRMSNormGate
from sglang.kernels.ops.muse_spark_v12.fused_norm_residual import FusedPostNormResidualPreNorm
from sglang.kernels.ops.muse_spark_v12.fused_post_expert_norm_weighted_sum_triton import (
    fused_post_expert_norm_weighted_sum,
)
from sglang.kernels.ops.muse_spark_v12.fused_qk_norm import FusedQKNorm
from sglang.srt.layers.moe.fused_moe_triton import moe_align_block_size
from sglang.srt.layers.muse_spark_layers import (
    MuseSpark1xNormPreservingResidualConnection,
    MuseSpark1xRMSNorm,
    MuseSpark1xRMSNormWithInputScale,
)
from sglang.srt.layers.quantization.marlin_utils import marlin_make_workspace
from sglang.srt.layers.quantization.marlin_utils_fp4 import prepare_moe_nvfp4_layer_for_marlin
from sglang.srt.layers.quantization.unquant import _bf16_gemm_dispatch_impl


class Weights(TypedDict):
    qkv_gate: torch.Tensor            # bfloat16 [2304, 8192]: q 16x64, k 2x64, v 2x64, output gate 16x64
    o: torch.Tensor                   # bfloat16 [8192, 1024]
    attn_residual_gate: torch.Tensor  # bfloat16 [8192], the post-attention residual gate's weight
    pre_ffn_norm: torch.Tensor        # bfloat16 [8192] (applied as 1 + w)
    router: torch.Tensor              # float32 [256, 8192]
    router_bias: torch.Tensor         # float32 [256], added to the scores only to choose experts
    pooler: torch.Tensor              # bfloat16 [4096, 8192]
    pre_expert_norm: torch.Tensor     # bfloat16 [4096] (applied as 1 + w)
    w13: torch.Tensor                 # uint8 [32, 8192, 2048]: this GPU's experts, gate then up rows, packed E2M1
    w13_sf: torch.Tensor              # float8_e4m3fn [32, 8192, 256]
    w13_gs: torch.Tensor              # float32 [32]
    w2: torch.Tensor                  # uint8 [32, 4096, 2048]
    w2_sf: torch.Tensor               # float8_e4m3fn [32, 4096, 256]
    w2_gs: torch.Tensor               # float32 [32]
    post_expert_norm: torch.Tensor    # bfloat16 [4096] (applied as 1 + w, before normalizing)
    unpooler: torch.Tensor            # bfloat16 [8192, 4096]; up to 8 tokens only rows 0-1023 (this GPU's slice)
    post_ffn_norm: torch.Tensor       # bfloat16 [8192] (applied as 1 + w, before normalizing)
    ffn_residual_gate: torch.Tensor   # bfloat16 [8192]
    next_pre_attn_norm: torch.Tensor  # bfloat16 [8192], the next layer's input norm (applied as 1 + w)


class Config(TypedDict):
    batch: int            # B sequences
    q_len: int            # L: 1 for decode, 8 for a verify block (causal inside it)
    tokens: int           # T = B * L, request-major
    hidden: int           # 8192
    num_q_heads: int      # 16 per GPU under TP8
    num_kv_heads: int     # 2
    head_dim: int         # 64
    page_size: int        # 1 in the scored cases, 64 in some tests
    window: int           # 2048 on sliding-window layers; 0 = all
    rope_theta: float     # 500000 on sliding-window layers (interleaved RoPE); 0 = no RoPE
    qk_scale_factor: float
    sm_scale: float       # 1/8
    kv_scale: float       # the cache scales' value
    n_experts: int        # 256
    top_k: int            # 8
    local_experts: int    # 32


class Inputs(TypedDict):
    stream: torch.Tensor      # float32 [T, 8192], the residual stream
    attn_input: torch.Tensor  # bfloat16 [T, 8192]
    k_cache: torch.Tensor     # float8_e4m3fn [pages, page_size, 2, 64], written in place
    v_cache: torch.Tensor     # float8_e4m3fn [pages, page_size, 2, 64], written in place
    positions: torch.Tensor   # int64 [T]
    cache_loc: torch.Tensor   # int64 [T]
    cache_seqlens: torch.Tensor  # int32 [B]
    cu_seqlens_q: torch.Tensor   # int32 [B+1]
    scheduler_metadata: torch.Tensor | None
    k_scale: torch.Tensor     # float32 []
    v_scale: torch.Tensor     # float32 []
    page_table: torch.Tensor  # int32 [B, max_pages]
    seq_lens: torch.Tensor    # int32 [B]
    local_start: torch.Tensor # int32 [1]
    config: Config


HIDDEN = 8192
RMS_EPS = 1e-5
POST_NORM_EPS = 1e-8
FP8 = torch.float8_e4m3fn
N_EXPERTS = 256
TOP_K = 8
LOCAL_EXPERTS = 32
D_EXPERT = 4096
ROUTER_FP32_MAX_TOKENS = 8
SLICED_UNPOOL_MAX_TOKENS = 8
UNPOOL_SLICE = HIDDEN // 8
BLOCK_SIZE_M_CANDIDATES = (8, 16, 32, 48, 64)
ROPE_POSITIONS = 1 << 21
ROPE_THETA = 500_000.0

DEV = True               # correctness gates in prepare() (each replacement falls back if it fails)
TUNE = False             # also time the options per shape in prepare() and keep the fastest; else HARD
# Per-shape choices for TUNE = False (from the dev runs' harness logs).
HARD = {
    # (batch, q_len, sliding) -> ("fa3" | "fused" | "bd", plan); H100 layer harness, 2026-10-23
    "attn_mode": {(1, 1, True): ("fused", (32, 64, 8, 2)), (1, 1, False): ("bd", (256, 64, 4, 4, True)),
                  (16, 1, True): ("fused", (8, 128, 4, 2)), (16, 1, False): ("bd", (24, 64, 4, 3, True)),
                  (32, 1, True): ("bd", (8, 64, 4, 3, True)), (32, 1, False): ("bd", (32, 128, 4, 3, True)),
                  (1, 8, True): ("fused", (16, 64, 8, 2)), (1, 8, False): ("fa3", None),
                  (16, 8, True): ("fused", (8, 64, 8, 2)), (16, 8, False): ("fa3", None),
                  (32, 8, True): ("fa3", None), (32, 8, False): ("fa3", None)},
    "prefetch": {},      # (tokens, sliding) -> pooler bytes (o is always prefetched when set)
    # token bucket -> muse_moe_w4a16 kernel plan (their H100 tuning, E03a): ("a", NT, XMODE, ASSIGN,
    # CTAs/SM) or ("b", NT, R, CTAs/SM) per GEMM, optional "pdl"
    "mw_plans": {1: {"g1": ("b", 1, 1, 2), "g2": ("a", 1, 1, 0, 4), "pdl": True},
                 8: {"g1": ("b", 1, 1, 4), "g2": ("b", 1, 1, 4)},
                 16: {"g1": ("b", 1, 1, 4), "g2": ("b", 1, 1, 4)},
                 32: {"g1": ("b", 2, 1, 4), "g2": ("b", 1, 1, 4)},
                 128: {"g1": ("b", 2, 2, 3), "g2": ("b", 2, 2, 2)},
                 256: {"g1": ("b", 2, 2, 3), "g2": ("b", 2, 2, 3)}},
}
TUNE_BUDGET_S = 120.0
ROUTER_TUNE = False      # H01: time router GEMV plans in prepare()


def _log(msg):
    print(f"OKC| {msg}", flush=True)


# ============================================================ Triton kernels

@triton.jit
def _qk_prep_kernel(qkv_ptr, pos_ptr, loc_ptr, cs_ptr, q_ptr, kc_ptr, vc_ptr, ks_ptr, vs_ptr,
                    ROPE: tl.constexpr, SCALED: tl.constexpr):
    """One token: RMSNorm of 16 q heads and 2 k heads (+ interleaved RoPE), q -> FP8 [16, 64],
    k and v -> FP8 cache row cache_loc[t]."""
    t = tl.program_id(0)
    row = qkv_ptr + t * 2304
    h = tl.arange(0, 32)[:, None]   # head: 0-15 q, 16-17 k
    i = tl.arange(0, 32)[None, :]   # rotary pair
    hm = (h < 18) & (i < 32)
    off = h * 64 + 2 * i
    ev = tl.load(row + off, mask=hm, other=0.0).to(tl.float32)
    od = tl.load(row + off + 1, mask=hm, other=0.0).to(tl.float32)
    r = tl.rsqrt((tl.sum(ev * ev, 1) + tl.sum(od * od, 1)) / 64.0 + 1e-5)
    ev = ev * r[:, None]
    od = od * r[:, None]
    if ROPE:
        p = tl.load(pos_ptr + t)
        c = tl.load(cs_ptr + p * 64 + i)
        s = tl.load(cs_ptr + p * 64 + 32 + i)
        ev, od = ev * c - od * s, ev * s + od * c
    # FusedQKNorm writes BF16.
    ev = ev.to(tl.bfloat16).to(tl.float32)
    od = od.to(tl.bfloat16).to(tl.float32)
    qm = (h < 16) & (i < 32)
    tl.store(q_ptr + t * 1024 + off, ev.to(tl.float8e4nv), mask=qm)
    tl.store(q_ptr + t * 1024 + off + 1, od.to(tl.float8e4nv), mask=qm)
    loc = tl.load(loc_ptr + t)
    if SCALED:
        kinv = 1.0 / tl.load(ks_ptr)
        ev = ev * kinv
        od = od * kinv
    km = (h >= 16) & hm
    kbase = kc_ptr + loc * 128 + (h - 16) * 64 + 2 * i
    tl.store(kbase, ev.to(tl.float8e4nv), mask=km)
    tl.store(kbase + 1, od.to(tl.float8e4nv), mask=km)
    j = tl.arange(0, 128)
    v = tl.load(row + 1152 + j).to(tl.float32)
    if SCALED:
        v = v / tl.load(vs_ptr)
    tl.store(vc_ptr + loc * 128 + j, v.to(tl.float8e4nv))


@triton.jit
def _ffn_boundary_kernel(s_ptr, f_ptr, wpf_ptr, a_ptr, b_ptr, wn_ptr, out_s_ptr, out_h_ptr,
                         NF: tl.constexpr):
    """stream2 = a * s + b * rms(f * wpf) (f zero past NF columns); h = rms(stream2) * wn."""
    t = tl.program_id(0)
    c = tl.arange(0, 8192)
    s = tl.load(s_ptr + t * 8192 + c)
    if NF == 8192:
        f = tl.load(f_ptr + t * NF + c).to(tl.float32)
    else:
        f = tl.load(f_ptr + t * NF + c, mask=c < NF, other=0.0).to(tl.float32)
    f = f * tl.load(wpf_ptr + c)
    rf = tl.rsqrt(tl.sum(f * f, 0) / 8192.0 + 1e-8)
    s2 = tl.load(a_ptr + c) * s + tl.load(b_ptr + c) * (f * rf)
    rs = tl.rsqrt(tl.sum(s2 * s2, 0) / 8192.0 + 1e-5)
    hh = s2 * rs * tl.load(wn_ptr + c)
    tl.store(out_s_ptr + t * 8192 + c, s2)
    tl.store(out_h_ptr + t * 8192 + c, hh.to(tl.bfloat16))


@triton.jit
def _moe_align_kernel(ids_ptr, start_ptr, lists_ptr, counts_ptr, items_ptr, nitems_ptr, R, T,
                      BM: tl.constexpr, CH: tl.constexpr, MC_P2: tl.constexpr):
    """One CTA. Routes r = t * 8 + slot whose expert is local (0-31 after local_start):
    lists[e, :counts[e]] = their route indices; work items (e << 16 | chunk) for every
    BM-route chunk of every local expert; nitems = their number."""
    start = tl.load(start_ptr)
    e_idx = tl.arange(0, 32)
    base = tl.zeros([32], dtype=tl.int32)
    for r0 in range(0, R, CH):
        r = r0 + tl.arange(0, CH)
        ids = tl.load(ids_ptr + r, mask=r < R, other=-1).to(tl.int32)
        loc = (ids - start + 512) % 256
        loc = tl.where(r < R, loc, 999)
        onehot = (loc[:, None] == e_idx[None, :]).to(tl.int32)        # [CH, 32]
        rank = tl.cumsum(onehot, 0) - 1 + base[None, :]
        vals = tl.broadcast_to(r[:, None], (CH, 32))
        tl.store(lists_ptr + e_idx[None, :] * T + rank, vals, mask=onehot > 0)
        base += tl.sum(onehot, 0)
    tl.store(counts_ptr + e_idx, base)
    chunks = (base + BM - 1) // BM
    first = tl.cumsum(chunks, 0) - chunks
    c = tl.arange(0, MC_P2)
    item = e_idx[:, None] * 65536 + c[None, :]
    tl.store(items_ptr + first[:, None] + c[None, :], item, mask=c[None, :] < chunks[:, None])
    tl.store(nitems_ptr, tl.sum(chunks, 0))


@triton.jit
def _fp4_unpack(b, ASM: tl.constexpr):
    """uint8 codes (lo nibble, hi nibble) -> two FP16 tensors holding e2m1 * 2^-14 (exact)."""
    if ASM:
        lo, hi = tl.inline_asm_elementwise(
            asm="""
            {
            .reg .b32 z, p0, p1, u0, u1;
            mov.b32 z, 0;
            prmt.b32 p0, $4, z, 0x4140;
            prmt.b32 p1, $4, z, 0x4342;
            shl.b32 u0, p0, 9;
            and.b32 u0, u0, 0x0E000E00;
            shl.b32 u1, p0, 12;
            and.b32 u1, u1, 0x80008000;
            or.b32 $0, u0, u1;
            shl.b32 u0, p1, 9;
            and.b32 u0, u0, 0x0E000E00;
            shl.b32 u1, p1, 12;
            and.b32 u1, u1, 0x80008000;
            or.b32 $1, u0, u1;
            shl.b32 u0, p0, 5;
            and.b32 u0, u0, 0x0E000E00;
            shl.b32 u1, p0, 8;
            and.b32 u1, u1, 0x80008000;
            or.b32 $2, u0, u1;
            shl.b32 u0, p1, 5;
            and.b32 u0, u0, 0x0E000E00;
            shl.b32 u1, p1, 8;
            and.b32 u1, u1, 0x80008000;
            or.b32 $3, u0, u1;
            }
            """,
            constraints="=r,=r,=r,=r,r",
            args=[b],
            dtype=(tl.float16, tl.float16),
            is_pure=True,
            pack=4,
        )
    else:
        b32 = b.to(tl.int32)
        lo = (((b32 & 0x7) << 9) | ((b32 & 0x8) << 12)).to(tl.uint16).to(tl.float16, bitcast=True)
        hi = (((b32 & 0x70) << 5) | ((b32 & 0x80) << 8)).to(tl.uint16).to(tl.float16, bitcast=True)
    return lo, hi


@triton.jit
def _fp4_dot(b_ptrs, s_ptrs, x_lo, x_hi, acc, BN: tl.constexpr, ASM: tl.constexpr):
    """acc += W[BN, 256] @ x[256, BM], W one repacked NVFP4 K block (block scales applied,
    tensor scale and 2^14 not)."""
    b = tl.load(b_ptrs, eviction_policy="evict_first")             # [BN, 8, 16] uint8
    s_lo = tl.load(s_ptrs, eviction_policy="evict_first").to(tl.float16)       # [BN, 8]
    s_hi = tl.load(s_ptrs + 8, eviction_policy="evict_first").to(tl.float16)
    lo, hi = _fp4_unpack(b, ASM)
    lo = tl.reshape(lo * s_lo[:, :, None], (BN, 128))
    hi = tl.reshape(hi * s_hi[:, :, None], (BN, 128))
    acc = tl.dot(lo, x_lo, acc)
    acc = tl.dot(hi, x_hi, acc)
    return acc


@triton.jit
def _moe_gemm_kernel(x_ptr, gw_ptr, w_ptr, sf_ptr, gs_ptr, lists_ptr, counts_ptr, items_ptr, nitems_ptr,
                     out_ptr, T,
                     N: tl.constexpr, K: tl.constexpr, GATED: tl.constexpr,
                     BN: tl.constexpr, BM: tl.constexpr, ASM: tl.constexpr):
    """Swap-AB grouped GEMM over work items (expert, BM-route chunk) x BN output rows.
    GATED: x rows are tokens (route // 8), pre-expert RMSNorm folded in, w holds gate rows
    [0, N) then up rows [N, 2N), output SiLU(gate) * up. Else x rows are routes."""
    pid_w = tl.program_id(0)
    pid_n = tl.program_id(1)
    if pid_w >= tl.load(nitems_ptr):
        return
    item = tl.load(items_ptr + pid_w)
    e = item >> 16
    c = item & 0xFFFF
    cnt = tl.load(counts_ptr + e)
    j = c * BM + tl.arange(0, BM)
    valid = j < cnt
    route = tl.load(lists_ptr + e * T + j, mask=valid, other=0)
    if GATED:
        xrow = route // 8
    else:
        xrow = route
    n = pid_n * BN + tl.arange(0, BN)
    if GATED:
        row = e.to(tl.int64) * (2 * N) + n
    else:
        row = e.to(tl.int64) * N + n
    g = tl.arange(0, 8)
    q = tl.arange(0, 16)
    kk = tl.arange(0, 128)
    b_ptrs = w_ptr + row[:, None, None] * (K // 2) + g[None, :, None] * 16 + q[None, None, :]
    s_ptrs = sf_ptr + row[:, None] * (K // 16) + g[None, :]
    x_ptrs = x_ptr + xrow[None, :].to(tl.int64) * K + kk[:, None]
    acc = tl.zeros((BN, BM), dtype=tl.float32)
    acc_u = tl.zeros((BN, BM), dtype=tl.float32)
    ss = tl.zeros((BM,), dtype=tl.float32)
    for k0 in range(0, K, 256):
        x_lo = tl.load(x_ptrs, mask=valid[None, :], other=0.0).to(tl.float32)
        x_hi = tl.load(x_ptrs + 128, mask=valid[None, :], other=0.0).to(tl.float32)
        if GATED:
            ss += tl.sum(x_lo * x_lo, 0) + tl.sum(x_hi * x_hi, 0)
            x_lo = x_lo * tl.load(gw_ptr + k0 + kk)[:, None]
            x_hi = x_hi * tl.load(gw_ptr + k0 + 128 + kk)[:, None]
        x_lo16 = x_lo.to(tl.float16)
        x_hi16 = x_hi.to(tl.float16)
        acc = _fp4_dot(b_ptrs, s_ptrs, x_lo16, x_hi16, acc, BN, ASM)
        if GATED:
            acc_u = _fp4_dot(b_ptrs + N * (K // 2), s_ptrs + N * (K // 16), x_lo16, x_hi16, acc_u, BN, ASM)
        b_ptrs += 128
        s_ptrs += 16
        x_ptrs += 256
    scale = tl.load(gs_ptr + e) * 16384.0
    if GATED:
        cs = scale * tl.rsqrt(ss / K + 1e-5)
        gt = acc * cs[None, :]
        up = acc_u * cs[None, :]
        res = gt * tl.sigmoid(gt) * up
    else:
        res = acc * scale
    o_ptrs = out_ptr + route[None, :].to(tl.int64) * N + n[:, None]
    tl.store(o_ptrs, res.to(tl.bfloat16), mask=valid[None, :])


@triton.jit
def _post_expert_kernel(y_ptr, ids_ptr, w_ptr, start_ptr, nw_ptr, out_ptr, H: tl.constexpr):
    """out[t] = sum over local slots s of w[t, s] * rms(y[t*8+s] * nw)."""
    t = tl.program_id(0)
    c = tl.arange(0, H)
    s = tl.arange(0, 8)
    start = tl.load(start_ptr)
    eid = tl.load(ids_ptr + t * 8 + s).to(tl.int32)
    ok = ((eid - start + 512) % 256) < 32
    wts = tl.load(w_ptr + t * 8 + s).to(tl.float32)
    y = tl.load(y_ptr + (t * 8 + s)[:, None].to(tl.int64) * H + c[None, :], mask=ok[:, None], other=0.0)
    y = y.to(tl.float32) * tl.load(nw_ptr + c)[None, :]
    r = tl.rsqrt(tl.sum(y * y, 1) / H + 1e-8)
    coef = tl.where(ok, wts * r, 0.0)
    out = tl.sum(y * coef[:, None], 0)
    tl.store(out_ptr + t * H + c, out.to(tl.bfloat16))


@triton.jit
def _l2_prefetch_kernel(ptr, nbytes, LINES: tl.constexpr):
    """Hint the L2 to fetch LINES 128-byte lines per program (fire and forget)."""
    pid = tl.program_id(0)
    offs = (pid * LINES + tl.arange(0, LINES)).to(tl.int64) * 128
    offs = tl.minimum(offs, nbytes - 128)
    tl.inline_asm_elementwise("prefetch.global.L2 [$1];\n\tmov.u32 $0, 0;", "=r,l", [ptr + offs],
                              dtype=tl.int32, is_pure=False, pack=1)


# ---- Fused gated attention (from muse_attention_decode E01, job 1bb8e15172504c51): QK norm, RoPE,
# cache store, split-KV attention with page-table gathers, in-kernel combine, norm x sigmoid(gate).
LOG2E = 1.4426950408889634


@triton.jit
def _cos_sin(ang):
    # Reduce to [-pi, pi] first (2*pi split hi/lo; k*hi is exact for k < 2^16), so the
    # approximate sin/cos stay accurate at angles up to ~4e5 rad.
    k = tl.floor(ang * 0.15915494309189535 + 0.5)
    r = ang - k * 6.28125
    r = r - k * 0.0019353071795864769
    return tl.cos(r), tl.sin(r)


@triton.jit
def _gated_attn_kernel(
    qkv_ptr, kc_ptr, vc_ptr, pt_ptr, seq_ptr, loc_ptr, freq_ptr, ks_ptr, vs_ptr,
    out_ptr, ws_o_ptr, ws_ml_ptr, cnt_ptr,
    pt_stride, qkv_stride, q_scale, n_splits,
    HQ: tl.constexpr, HKV: tl.constexpr, D: tl.constexpr, L: tl.constexpr,
    PAGE: tl.constexpr, WINDOW: tl.constexpr, ROPE: tl.constexpr,
    BLOCK_N: tl.constexpr, M_PAD: tl.constexpr, L_PAD: tl.constexpr,
    ONE_SPLIT: tl.constexpr, S_PAD: tl.constexpr, SC: tl.constexpr, EPS: tl.constexpr,
):
    G: tl.constexpr = HQ // HKV
    M: tl.constexpr = L * G
    s = tl.program_id(0)
    h = tl.program_id(1)
    b = tl.program_id(2)

    seq = tl.load(seq_ptr + b)
    ks = tl.load(ks_ptr)
    vs = tl.load(vs_ptr)

    rows = tl.arange(0, M_PAD)
    row_ok = rows < M
    j = rows // G
    head = h * G + rows % G
    d = tl.arange(0, D)
    tok = (b * L + j).to(tl.int64)
    qrow = qkv_ptr + tok[:, None] * qkv_stride + head[:, None] * D
    q = tl.load(qrow + d[None, :], mask=row_ok[:, None], other=0.0).to(tl.float32)
    # The gate is only needed by the program that finishes; load it early to hide its latency.
    gt = tl.load(qrow + (HQ + 2 * HKV) * D + d[None, :], mask=row_ok[:, None], other=0.0)
    q_inv = tl.rsqrt(tl.sum(q * q, 1) / D + EPS)
    sgn = tl.where(d % 2 == 0, -1.0, 1.0)
    pos_j = seq + j
    if ROPE:
        freq = tl.load(freq_ptr + d // 2)
        q_sw = tl.load(qrow + (d ^ 1)[None, :], mask=row_ok[:, None], other=0.0).to(tl.float32)
        cq, sq = _cos_sin(pos_j.to(tl.float32)[:, None] * freq[None, :])
        q = q * cq + sgn[None, :] * q_sw * sq
    # Everything that scales the logits goes into q: qk factor, softmax scale, log2(e), k scale.
    q16 = (q * (q_inv * (q_scale * ks))[:, None]).to(tl.float16)

    m_i = tl.full([M_PAD], -1.0e30, tl.float32)
    l_i = tl.zeros([M_PAD], tl.float32)
    acc = tl.zeros([M_PAD, D], tl.float32)

    if s == 0:
        # The block's own keys and values: normalize, rope, store to the cache, attend.
        jj = tl.arange(0, L_PAD)
        n_ok = jj < L
        ntok = (b * L + jj).to(tl.int64)
        krow = qkv_ptr + ntok[:, None] * qkv_stride + HQ * D + h * D
        kn = tl.load(krow + d[None, :], mask=n_ok[:, None], other=0.0).to(tl.float32)
        k_inv = tl.rsqrt(tl.sum(kn * kn, 1) / D + EPS)
        if ROPE:
            freq_k = tl.load(freq_ptr + d // 2)
            kn_sw = tl.load(krow + (d ^ 1)[None, :], mask=n_ok[:, None], other=0.0).to(tl.float32)
            ck, sk = _cos_sin((seq + jj).to(tl.float32)[:, None] * freq_k[None, :])
            kn = kn * ck + sgn[None, :] * kn_sw * sk
        kn = kn * k_inv[:, None]
        k8 = (kn / ks).to(tl.float8e4nv)
        vn = tl.load(qkv_ptr + ntok[:, None] * qkv_stride + (HQ + HKV) * D + h * D + d[None, :],
                     mask=n_ok[:, None], other=0.0).to(tl.float32)
        v8 = (vn / vs).to(tl.float8e4nv)
        loc = tl.load(loc_ptr + b * L + jj, mask=n_ok, other=0).to(tl.int64)
        coff = loc[:, None] * (HKV * D) + h * D + d[None, :]
        tl.store(kc_ptr + coff, k8.to(tl.uint8, bitcast=True), mask=n_ok[:, None])
        tl.store(vc_ptr + coff, v8.to(tl.uint8, bitcast=True), mask=n_ok[:, None])
        sc = tl.dot(q16, tl.trans(k8.to(tl.float16)))
        vis = (jj[None, :] <= j[:, None]) & n_ok[None, :]
        sc = tl.where(vis, sc, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(sc, 1))
        p = tl.exp2(sc - m_new[:, None])
        alpha = tl.exp2(m_i - m_new)
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.float16), v8.to(tl.float16))
        m_i = m_new

    # The cached keys this program covers: [lo, seq) split into BLOCK_N blocks, shared out evenly.
    if WINDOW > 0:
        lo = tl.maximum(seq - (WINDOW - 1), 0)
    else:
        lo = seq * 0
    nblk = tl.cdiv(seq - lo, BLOCK_N)
    per = tl.cdiv(nblk, n_splits)
    blk0 = s * per
    blk1 = tl.minimum(blk0 + per, nblk)
    offs_n = tl.arange(0, BLOCK_N)
    pt_row = pt_ptr + b.to(tl.int64) * pt_stride
    for blk in range(blk0, blk1):
        t = lo + blk * BLOCK_N + offs_n
        t_ok = t < seq
        if PAGE == 1:
            row = tl.load(pt_row + t, mask=t_ok, other=0).to(tl.int64)
        else:
            pg = tl.load(pt_row + t // PAGE, mask=t_ok, other=0).to(tl.int64)
            row = pg * PAGE + (t % PAGE)
        off = row[:, None] * (HKV * D) + h * D + d[None, :]
        kb = tl.load(kc_ptr + off, mask=t_ok[:, None], other=0).to(tl.float8e4nv, bitcast=True).to(tl.float16)
        vb = tl.load(vc_ptr + off, mask=t_ok[:, None], other=0).to(tl.float8e4nv, bitcast=True).to(tl.float16)
        sc = tl.dot(q16, tl.trans(kb))
        vis = t_ok[None, :]
        if WINDOW > 0:
            vis = vis & (t[None, :] > (pos_j - WINDOW)[:, None])
        sc = tl.where(vis, sc, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(sc, 1))
        p = tl.exp2(sc - m_new[:, None])
        alpha = tl.exp2(m_i - m_new)
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.float16), vb)
        m_i = m_new

    out_ptrs = out_ptr + tok[:, None] * (HQ * D) + head[:, None] * D + d[None, :]
    if ONE_SPLIT:
        a = acc / l_i[:, None] * vs
        r_inv = tl.rsqrt(tl.sum(a * a, 1) / D + EPS)
        y = a * r_inv[:, None] * tl.sigmoid(gt.to(tl.float32))
        tl.store(out_ptrs, y.to(tl.bfloat16), mask=row_ok[:, None])
    else:
        pair = b * HKV + h
        base = pair * n_splits
        idx = (base + s).to(tl.int64)
        tl.store(ws_o_ptr + idx * (M_PAD * D) + rows[:, None] * D + d[None, :], acc, mask=row_ok[:, None],
                 cache_modifier=".cg")
        tl.store(ws_ml_ptr + idx * (2 * M_PAD) + rows, m_i, mask=row_ok, cache_modifier=".cg")
        tl.store(ws_ml_ptr + idx * (2 * M_PAD) + M_PAD + rows, l_i, mask=row_ok, cache_modifier=".cg")
        tl.debug_barrier()
        done = tl.atomic_add(cnt_ptr + pair, 1, sem="acq_rel", scope="gpu")
        if done == n_splits - 1:
            sp = tl.arange(0, S_PAD)
            sp_ok = sp < n_splits
            ml = ws_ml_ptr + (base + sp).to(tl.int64)[:, None] * (2 * M_PAD) + rows[None, :]
            msk = sp_ok[:, None] & row_ok[None, :]
            ms = tl.load(ml, mask=msk, other=-1.0e30, cache_modifier=".cg")
            ls = tl.load(ml + M_PAD, mask=msk, other=0.0, cache_modifier=".cg")
            mg = tl.max(ms, 0)
            lg = tl.sum(tl.exp2(ms - mg[None, :]) * ls, 0)
            lg = tl.where(lg > 0, lg, 1.0)
            o = tl.zeros([M_PAD, D], tl.float32)
            tile = (rows[:, None] * D + d[None, :])[None, :, :]
            for c in range(0, n_splits, SC):
                spc = c + tl.arange(0, SC)
                okc = spc < n_splits
                gidx = (base + spc).to(tl.int64)
                mc = tl.load(ws_ml_ptr + gidx[:, None] * (2 * M_PAD) + rows[None, :],
                             mask=okc[:, None] & row_ok[None, :], other=-1.0e30, cache_modifier=".cg")
                wc = tl.exp2(mc - mg[None, :])
                oc = tl.load(ws_o_ptr + (gidx * (M_PAD * D))[:, None, None] + tile,
                             mask=okc[:, None, None] & row_ok[None, :, None], other=0.0, cache_modifier=".cg")
                o += tl.sum(oc * wc[:, :, None], 0)
            tl.atomic_xchg(cnt_ptr + pair, 0)
            a = o / lg[:, None] * vs
            r_inv = tl.rsqrt(tl.sum(a * a, 1) / D + EPS)
            y = a * r_inv[:, None] * tl.sigmoid(gt.to(tl.float32))
            tl.store(out_ptrs, y.to(tl.bfloat16), mask=row_ok[:, None])



@triton.jit
def _attn_bd_kernel(q_ptr, kc_ptr, vc_ptr, pt_ptr, cseq_ptr, qkv_ptr, out_ptr, ws_o_ptr, ws_ml_ptr, cnt_ptr,
                    ks_ptr, vs_ptr, pt_stride, qkv_stride, qk_scale, n_splits,
                    PAGE: tl.constexpr, WINDOW: tl.constexpr, BLOCK_N: tl.constexpr, S_PAD: tl.constexpr,
                    ONE_SPLIT: tl.constexpr, SEP_MERGE: tl.constexpr):
    """Decode attention (one query token per request), both KV heads per program: each cache
    row (2 heads x 64 E4M3 = 128 bytes) is gathered whole, and the 16 query heads form a
    block-diagonal [16, 128] FP16 operand (head h only in its KV head's 64 columns). The new
    token's k/v are already in the cache. Grid (splits, batch); the last split merges and
    applies RMSNorm x sigmoid(gate)."""
    s = tl.program_id(0)
    b = tl.program_id(1)
    seq = tl.load(cseq_ptr + b)
    r = tl.arange(0, 16)
    c = tl.arange(0, 128)
    own = (c[None, :] // 64) == (r[:, None] // 8)
    q = tl.load(q_ptr + b * 1024 + r[:, None] * 64 + (c[None, :] % 64), mask=own, other=0.0).to(tl.float16)
    scale = qk_scale * tl.load(ks_ptr)
    if WINDOW > 0:
        lo = tl.maximum(seq - WINDOW, 0)
    else:
        lo = seq * 0
    nblk = tl.cdiv(seq - lo, BLOCK_N)
    per = tl.cdiv(nblk, n_splits)
    blk0 = s * per
    blk1 = tl.minimum(blk0 + per, nblk)
    m_i = tl.full([16], -1.0e30, tl.float32)
    l_i = tl.zeros([16], tl.float32)
    acc = tl.zeros([16, 128], tl.float32)
    offs_n = tl.arange(0, BLOCK_N)
    pt_row = pt_ptr + b.to(tl.int64) * pt_stride
    for blk in range(blk0, blk1):
        t = lo + blk * BLOCK_N + offs_n
        ok = t < seq
        if PAGE == 1:
            row = tl.load(pt_row + t, mask=ok, other=0).to(tl.int64)
        else:
            row = tl.load(pt_row + t // PAGE, mask=ok, other=0).to(tl.int64) * PAGE + (t % PAGE)
        off = row[:, None] * 128 + c[None, :]
        kb = tl.load(kc_ptr + off, mask=ok[:, None], other=0).to(tl.float8e4nv, bitcast=True).to(tl.float16)
        vb = tl.load(vc_ptr + off, mask=ok[:, None], other=0).to(tl.float8e4nv, bitcast=True).to(tl.float16)
        sc = tl.dot(q, tl.trans(kb)) * scale
        sc = tl.where(ok[None, :], sc, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(sc, 1))
        p = tl.exp2(sc - m_new[:, None])
        alpha = tl.exp2(m_i - m_new)
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.float16), vb)
        m_i = m_new
    tile = r[:, None] * 128 + c[None, :]
    if ONE_SPLIT:
        _attn_bd_finish(acc, l_i, own, r, c, b, qkv_ptr, qkv_stride, vs_ptr, out_ptr)
    elif SEP_MERGE:  # partials only; _attn_bd_combine_kernel merges
        idx = (b * n_splits + s).to(tl.int64)
        tl.store(ws_o_ptr + idx * 2048 + tile, acc)
        tl.store(ws_ml_ptr + idx * 32 + r, m_i)
        tl.store(ws_ml_ptr + idx * 32 + 16 + r, l_i)
    else:
        idx = (b * n_splits + s).to(tl.int64)
        tl.store(ws_o_ptr + idx * 2048 + tile, acc, cache_modifier=".cg")
        tl.store(ws_ml_ptr + idx * 32 + r, m_i, cache_modifier=".cg")
        tl.store(ws_ml_ptr + idx * 32 + 16 + r, l_i, cache_modifier=".cg")
        tl.debug_barrier()
        done = tl.atomic_add(cnt_ptr + b, 1, sem="acq_rel", scope="gpu")
        if done == n_splits - 1:
            sp = tl.arange(0, S_PAD)
            sp_ok = sp < n_splits
            base = (b * n_splits + sp).to(tl.int64)
            ms = tl.load(ws_ml_ptr + base[:, None] * 32 + r[None, :], mask=sp_ok[:, None], other=-1.0e30,
                         cache_modifier=".cg")
            ls = tl.load(ws_ml_ptr + base[:, None] * 32 + 16 + r[None, :], mask=sp_ok[:, None], other=0.0,
                         cache_modifier=".cg")
            mg = tl.max(ms, 0)
            w = tl.exp2(ms - mg[None, :])                           # [S_PAD, 16]
            lg = tl.sum(w * ls, 0)
            o = tl.zeros([16, 128], tl.float32)
            for k in range(0, n_splits):
                wk = tl.sum(tl.where(sp[:, None] == k, w, 0.0), 0)  # [16]
                part = tl.load(ws_o_ptr + (b * n_splits + k).to(tl.int64) * 2048 + tile, cache_modifier=".cg")
                o += part * wk[:, None]
            tl.atomic_xchg(cnt_ptr + b, 0)
            _attn_bd_finish(o, lg, own, r, c, b, qkv_ptr, qkv_stride, vs_ptr, out_ptr)


@triton.jit
def _attn_bd_finish(o, lg, own, r, c, b, qkv_ptr, qkv_stride, vs_ptr, out_ptr):
    lg = tl.where(lg > 0, lg, 1.0)
    a = tl.where(own, o / lg[:, None] * tl.load(vs_ptr), 0.0)
    r_inv = tl.rsqrt(tl.sum(a * a, 1) / 64.0 + 1e-5)
    gptr = qkv_ptr + b.to(tl.int64) * qkv_stride + 1280 + r[:, None] * 64 + (c[None, :] % 64)
    g = tl.load(gptr, mask=own, other=0.0).to(tl.float32)
    y = a * r_inv[:, None] * tl.sigmoid(g)
    tl.store(out_ptr + b * 1024 + r[:, None] * 64 + (c[None, :] % 64), y.to(tl.bfloat16), mask=own)


@triton.jit
def _local_ids_kernel(ids_ptr, start_ptr, out_ptr, R, BLOCK: tl.constexpr):
    """This GPU's expert index (0-31) of every route, -1 for other GPUs' experts."""
    r = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    ok = r < R
    ids = tl.load(ids_ptr + r, mask=ok, other=0).to(tl.int32)
    loc = (ids - tl.load(start_ptr) + 512) % 256
    tl.store(out_ptr + r, tl.where(loc < 32, loc, -1), mask=ok)


@triton.jit
def _rmsnorm_rows_kernel(x_ptr, w_ptr, out_ptr, N: tl.constexpr, EPS: tl.constexpr):
    """out = bf16(x * rsqrt(mean(x^2) + eps) * w), one row per program (w = 1 + weight, FP32)."""
    t = tl.program_id(0)
    c = tl.arange(0, N)
    x = tl.load(x_ptr + t * N + c).to(tl.float32)
    r = tl.rsqrt(tl.sum(x * x, 0) / N + EPS)
    tl.store(out_ptr + t * N + c, (x * r * tl.load(w_ptr + c)).to(tl.bfloat16))


@triton.jit
def _router_gemv_kernel(x_ptr, w_ptr, out_ptr, T, K: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
                        TP: tl.constexpr, SPLIT: tl.constexpr):
    """out[T, 256] += x[T, K] @ w[256, K]^T in FP32 (CUDA-core FMAs, no TF32), split-K with atomics
    into a zeroed out; for the router at up to 8 tokens. The [BN, TP, BK] products accumulate across
    the K loop and are reduced once at the end."""
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)
    n = pid_n * BN + tl.arange(0, BN)
    t = tl.arange(0, TP)
    kk = tl.arange(0, BK)
    k_len: tl.constexpr = K // SPLIT
    k0 = pid_k * k_len
    acc = tl.zeros((BN, TP, BK), dtype=tl.float32)
    for k in range(k0, k0 + k_len, BK):
        w = tl.load(w_ptr + n[:, None] * K + (k + kk)[None, :], eviction_policy="evict_first")
        x = tl.load(x_ptr + t[:, None] * K + (k + kk)[None, :], mask=(t < T)[:, None], other=0.0).to(tl.float32)
        acc += w[:, None, :] * x[None, :, :]
    res = tl.sum(acc, 2)
    tl.atomic_add(out_ptr + t[None, :] * 256 + n[:, None], res, mask=(t < T)[None, :], sem="relaxed")


@triton.jit
def _router_dot_kernel(x_ptr, whl_ptr, out_ptr, T, K: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
                       TP: tl.constexpr, SPLIT: tl.constexpr):
    """out[T, 256] += x[T, K] @ (hi + lo)[256, K]^T: BF16 x against the BF16 hi/lo split of the FP32
    router (whl = [hi | lo] per row), tensor-core dots with FP32 accumulation, split-K atomics."""
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)
    n = pid_n * BN + tl.arange(0, BN)
    t = tl.arange(0, TP)
    kk = tl.arange(0, BK)
    k_len: tl.constexpr = K // SPLIT
    k0 = pid_k * k_len
    acc = tl.zeros((BN, TP), dtype=tl.float32)
    for k in range(k0, k0 + k_len, BK):
        x = tl.load(x_ptr + t[None, :] * K + (k + kk)[:, None], mask=(t < T)[None, :], other=0.0)
        wh = tl.load(whl_ptr + n[:, None] * (2 * K) + (k + kk)[None, :], eviction_policy="evict_first")
        wl = tl.load(whl_ptr + n[:, None] * (2 * K) + K + (k + kk)[None, :], eviction_policy="evict_first")
        acc = tl.dot(wh, x, acc)
        acc = tl.dot(wl, x, acc)
    tl.atomic_add(out_ptr + t[None, :] * 256 + n[:, None], acc, mask=(t < T)[None, :], sem="relaxed")


@triton.jit
def _attn_bd_combine_kernel(ws_o_ptr, ws_ml_ptr, qkv_ptr, vs_ptr, out_ptr, n_splits, qkv_stride,
                            S_PAD: tl.constexpr):
    """Merge the bd kernel's split partials for one (request, query head), then RMSNorm x sigmoid(gate)."""
    b = tl.program_id(0)
    r = tl.program_id(1)
    sp = tl.arange(0, S_PAD)
    ok = sp < n_splits
    d = tl.arange(0, 64)
    col = (r // 8) * 64 + d                               # this head's 64 columns of the 128-wide row
    base = (b * n_splits + sp).to(tl.int64)
    m = tl.load(ws_ml_ptr + base * 32 + r, mask=ok, other=-1.0e30)
    l = tl.load(ws_ml_ptr + base * 32 + 16 + r, mask=ok, other=0.0)
    w = tl.exp2(m - tl.max(m, 0))
    lg = tl.sum(w * l, 0)
    o = tl.load(ws_o_ptr + base[:, None] * 2048 + r * 128 + col[None, :], mask=ok[:, None], other=0.0)
    a = tl.sum(o * w[:, None], 0) / tl.where(lg > 0, lg, 1.0) * tl.load(vs_ptr)
    a = a * tl.rsqrt(tl.sum(a * a, 0) / 64.0 + 1e-5)
    g = tl.load(qkv_ptr + b.to(tl.int64) * qkv_stride + 1280 + r * 64 + d).to(tl.float32)
    tl.store(out_ptr + b * 1024 + r * 64 + d, (a * tl.sigmoid(g)).to(tl.bfloat16))


# ============================================================ SGLang modules (baseline)

def _gemm(x, w):
    return _bf16_gemm_dispatch_impl(x, w, None)


def _param(w):
    return nn.Parameter(w.contiguous(), requires_grad=False)


def _norm(cls, w, size, eps, **kw):
    norm = cls(size, eps=eps, has_weight=w is not None, zero_centered_gamma=True, **kw)
    if w is not None:
        norm.weight = _param(w)
        norm.precompute_effective_weight()
    return norm


def _residual(w):
    gate = MuseSpark1xNormPreservingResidualConnection(HIDDEN, temperature=0.3)
    gate.gate = _param(w)
    gate.precompute_coefficients()
    return gate


def _residual_coefficients(gate):
    w = gate.float() / 0.3
    beta = torch.sigmoid(w)
    alpha = torch.sqrt(torch.clamp(torch.sigmoid(-w) * (1.0 + beta), min=1e-3))
    return alpha.contiguous(), beta.contiguous()


def _marlin_bank(weights):
    device = weights["w13"].device
    layer = types.SimpleNamespace(
        quant_config=types.SimpleNamespace(group_size=16),
        moe_runner_config=types.SimpleNamespace(is_gated=True),
        intermediate_size_per_partition=weights["w13"].shape[1] // 2,
        params_dtype=torch.bfloat16,
        w13_weight=weights["w13"].contiguous().clone(),
        w2_weight=weights["w2"].contiguous().clone(),
        w13_weight_scale=weights["w13_sf"].contiguous().clone(),
        w2_weight_scale=weights["w2_sf"].contiguous().clone(),
        w13_weight_scale_2=weights["w13_gs"].contiguous().clone(),
        w2_weight_scale_2=weights["w2_gs"].contiguous().clone(),
    )
    prepare_moe_nvfp4_layer_for_marlin(layer)
    expert_map = torch.full((N_EXPERTS,), -1, dtype=torch.int32, device=device)
    expert_map[:LOCAL_EXPERTS] = torch.arange(LOCAL_EXPERTS, dtype=torch.int32, device=device)
    return {
        "w13": layer.w13_weight.data, "w13_s": layer.w13_weight_scale.data, "w13_gs": layer.w13_weight_scale_2.data,
        "w2": layer.w2_weight.data, "w2_s": layer.w2_weight_scale.data, "w2_gs": layer.w2_weight_scale_2.data,
        "expert_map": expert_map, "size_n": layer.intermediate_size_per_partition,
        "workspace": marlin_make_workspace(device, max_blocks_per_sm=4),
    }


def _repack_fp4(w):
    """Lossless E2M1 repack: byte j of each 256-wide K block holds element j (low nibble) and
    element j + 128 (high nibble), instead of elements 2j and 2j + 1."""
    out = torch.empty_like(w)
    for e in range(w.shape[0]):
        p = w[e]
        codes = torch.stack((p & 0x0F, p >> 4), dim=-1).flatten(-2)       # [rows, K] natural order
        blocks = codes.view(p.shape[0], -1, 2, 128)
        out[e] = (blocks[:, :, 0, :] | (blocks[:, :, 1, :] << 4)).reshape(p.shape)
    return out



# >>> muse_moe_w4a16 kernels (copied by dev/sync_moe.py from muse_moe_w4a16/submission.py; local_start patched
# to come from device memory). Swap-AB mma.sync grouped GEMMs on repacked NVFP4 (BF16x2-FMA
# dequant), SiLU*up fused in GEMM1, (1+w) scale and per-route sum of squares in GEMM2, a one-CTA
# route kernel and a finalize kernel (RMSNorm + routing-weighted sum). Family A: per-warp items;
# family B: a CTA shares each token chunk's x tile across warps.
import numpy as np  # noqa: E402

H = 4096
I = 4096
N_LOCAL = 32
SCALE_BIAS = 2.0 ** 22

CUDA_SRC = r"""
typedef unsigned int u32;
typedef unsigned short u16;
struct alignas(16) U4 { u32 x, y, z, w; };
struct alignas(16) F4 { float x, y, z, w; };
#define FULL 0xffffffffu
extern __shared__ U4 dsmem[];

__device__ __forceinline__ U4 ld_stream(const U4* p) {
  U4 r;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
  return r;
}
__device__ __forceinline__ U4 ld_nc(const void* p) {
  U4 r;
  asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
  return r;
}
__device__ __forceinline__ void prefetch_l2(const void* p) {
  asm volatile("prefetch.global.L2 [%0];" :: "l"(p));
}
__device__ __forceinline__ u32 smem_u32(const void* p) {
  u32 a;
  asm("{ .reg .u64 t; cvta.to.shared.u64 t, %1; cvt.u32.u64 %0, t; }" : "=r"(a) : "l"(p));
  return a;
}
__device__ __forceinline__ void cp_async16(u32 s, const void* g) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" :: "r"(s), "l"(g) : "memory");
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N>
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory"); }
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
__device__ __forceinline__ void mma16816(float* c, u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
               "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ u16 f2bf(float f) {
  u16 r;
  asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(r) : "f"(f));
  return r;
}
__device__ __forceinline__ u32 f2bf2(float lo, float hi) {
  u32 r;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}
__device__ __forceinline__ int ld_cg(const int* p) {
  int v;
  asm volatile("ld.global.cg.s32 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
}
// Programmatic dependent launch: no-ops unless the kernel was launched with the PDL attribute.
__device__ __forceinline__ void griddep_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
__device__ __forceinline__ void griddep_launch() { asm volatile("griddepcontrol.launch_dependents;" :::); }
__device__ __forceinline__ void red_add(float* p, float v) {
  asm volatile("red.global.add.f32 [%0], %1;" :: "l"(p), "f"(v) : "memory");
}

// ---------------------------------------------------------------- routing
extern "C" __global__ void route_kernel(const int* __restrict__ ids, int n, int M, const int* __restrict__ startp,
                                        int* __restrict__ cnt, int* __restrict__ list,
                                        float* __restrict__ ss) {
  __shared__ int sc[32];
  const int start = *startp;
  griddep_launch();
  if (threadIdx.x < 32) sc[threadIdx.x] = 0;
  __syncthreads();
  for (int i = threadIdx.x; i < n; i += blockDim.x) {
    ss[i] = 0.f;
    const int l = ids[i] - start;
    if ((unsigned)l < 32u) {
      const int pos = atomicAdd(&sc[l], 1);
      list[l * M + pos] = i;
    }
  }
  __syncthreads();
  if (threadIdx.x < 32) cnt[threadIdx.x] = sc[threadIdx.x];
}

// ---------------------------------------------------------------- shared GEMM pieces
// Block scales of K group d (0..7) of the current supergroup for A-rows g (lo) and g+8 (hi), as
// BF16x2 {s, s} with the E4M3 exponent rebiased by +224 (value = scale * 2^104).
__device__ __forceinline__ void group_scales(const U4& sc, int d, u32& s_lo, u32& s_hi) {
  const u32 sw = (d < 2) ? sc.x : (d < 4) ? sc.y : (d < 6) ? sc.z : sc.w;
  s_lo = prmt0(sw, (d & 1) ? 0x4242u : 0x4040u) * 16u + 0x70007000u;
  s_hi = prmt0(sw, (d & 1) ? 0x4343u : 0x4141u) * 16u + 0x70007000u;
}

// One 64-wide K group of one 16-row tile: 4 k16 steps; dequantize and MMA against ntl n-tiles.
template <int NT>
__device__ __forceinline__ void group_mma(float (&acc)[NT][4], const U4& w, u32 s_lo, u32 s_hi,
                                          const U4 (&xc)[NT][2], int ntl) {
  const u32 wv[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const u32 q = wv[j];
    u32 a0 = q & 0x81C081C0u;
    u32 a1 = (q << 3) & 0x81C081C0u;
    u32 a2 = ((q << 6) & 0x01C001C0u) | ((q << 2) & 0x80008000u);
    u32 a3 = ((q >> 3) & 0x01C001C0u) | ((q << 1) & 0x80008000u);
    a0 = bmul(a0, s_lo);
    a2 = bmul(a2, s_lo);
    a1 = bmul(a1, s_hi);
    a3 = bmul(a3, s_hi);
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
      if (nt < ntl) {
        const U4& xv = xc[nt][j >> 1];
        const u32 b0 = (j & 1) ? xv.z : xv.x;
        const u32 b1 = (j & 1) ? xv.w : xv.y;
        mma16816(acc[nt], a0, a1, a2, a3, b0, b1);
      }
    }
  }
}

// MODE 1: SiLU(gate) * up -> bf16 intermediate. MODE 2: z = y * gs * (1 + w) -> fp32, sum of squares.
template <int MODE, int NT>
__device__ __forceinline__ void epilogue(const float (&acc)[NT][4], int ntl, int col0, int ce,
                                         const int* __restrict__ lst, int tile, float gs, int g, int t,
                                         u16* __restrict__ inter, float* __restrict__ yout,
                                         float* __restrict__ ss, const float* __restrict__ nw1) {
  if (MODE == 1) {
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
      if (nt < ntl) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int idx = col0 + nt * 8 + 2 * t + h;
          if (idx < ce) {
            const int p = lst[idx];
            const float gt = acc[nt][h] * gs;
            const float up = acc[nt][2 + h] * gs;
            const float hv = gt / (1.f + __expf(-gt)) * up;
            inter[(size_t)p * 4096 + tile * 8 + g] = f2bf(hv);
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
          const float z0 = acc[nt][h] * w0;
          const float z1 = acc[nt][2 + h] * w1;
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

#define GEMM_PARAMS const U4* __restrict__ wq, const U4* __restrict__ wsf, const float* __restrict__ gsc, \
    const u16* __restrict__ src, const int* __restrict__ cnt, const int* __restrict__ list, int M, int ntiles, \
    u16* __restrict__ inter, float* __restrict__ yout, float* __restrict__ ss, const float* __restrict__ nw1
#define GEMM_PASS wq, wsf, gsc, src, cnt, list, M, ntiles, inter, yout, ss, nw1

// ---------------------------------------------------------------- family A: one item per warp
// Item = (expert, 16-row tile, chunk of 8*NT tokens), full K. XMODE 0: x fragments in registers one
// group ahead; XMODE 1: lane-private cp.async ring, 8 groups deep. ASSIGN 0: items round-robin over
// CTAs; ASSIGN 1: each CTA a contiguous equal range, its warps interleaved within it.
template <int MODE, int NT, int XMODE, int ASSIGN>
__device__ __forceinline__ void gemm_a(GEMM_PARAMS) {
  constexpr int TM = NT * 8;
  constexpr int XD = 8;
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int nwarps = blockDim.x >> 5;
  const int g = lane >> 2, t = lane & 3;

  if (MODE == 1) griddep_wait();
  griddep_launch();
  bool waited = (MODE == 1);
  const int c = ld_cg(cnt + lane);
  const int nch = (c + TM - 1) / TM;
  const int items = nch * ntiles;
  int pre = items;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const int v = __shfl_up_sync(FULL, pre, o);
    if (lane >= o) pre += v;
  }
  const int total = __shfl_sync(FULL, pre, 31);
  int it, iend, istep;
  if (ASSIGN == 0) {
    it = blockIdx.x + gridDim.x * warp; iend = total; istep = gridDim.x * nwarps;
  } else {
    it = (int)(((long long)blockIdx.x * total) / gridDim.x) + warp;
    iend = (int)(((long long)(blockIdx.x + 1) * total) / gridDim.x);
    istep = nwarps;
  }
  char* xs = (char*)dsmem + warp * (XD * NT * 1024);
  const u32 xsu = smem_u32(xs) + lane * 16;

  for (int item = it; item < iend; item += istep) {
    const int e = __popc(__ballot_sync(FULL, pre <= item));
    const int base = __shfl_sync(FULL, pre - items, e);
    const int ne = __shfl_sync(FULL, nch, e);
    const int ce = __shfl_sync(FULL, c, e);
    const int local = item - base;
    const int tile = local / ne;
    const int col0 = (local - tile * ne) * TM;
    const int ntl = min(NT, (ce - col0 + 7) >> 3);
    const int* lst = list + (size_t)e * M;
    const size_t tix = (size_t)e * ntiles + tile;
    const U4* wp = wq + tix * (64 * 32) + lane;
    const U4* sp = wsf + tix * (8 * 32) + lane;
    const char* wbase = (const char*)(wq + tix * (64 * 32));
    prefetch_l2((const char*)(wsf + tix * (8 * 32)) + lane * 128);
    prefetch_l2(wbase + 4096 + lane * 128);

    U4 wb[8];
#pragma unroll
    for (int d = 0; d < 8; ++d) wb[d] = ld_stream(wp + d * 32);
    U4 sc = ld_nc(sp);
    if (!waited) { griddep_wait(); waited = true; }

    const u16* xr[NT];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
      const int idx = min(col0 + nt * 8 + g, ce - 1);
      const int p = lst[idx];
      xr[nt] = src + (size_t)(MODE == 1 ? (p >> 3) : p) * 4096 + 16 * t;
    }
    float acc[NT][4];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) { acc[nt][0] = 0.f; acc[nt][1] = 0.f; acc[nt][2] = 0.f; acc[nt][3] = 0.f; }
    U4 xb[NT][2];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
      xb[nt][0] = U4{0u, 0u, 0u, 0u};
      xb[nt][1] = U4{0u, 0u, 0u, 0u};
    }
    if (XMODE == 0) {
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) {
        if (nt < ntl) { xb[nt][0] = ld_nc(xr[nt]); xb[nt][1] = ld_nc(xr[nt] + 8); }
      }
    } else {
#pragma unroll
      for (int d = 0; d < XD - 1; ++d) {
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
          if (nt < ntl) {
            const u32 so = xsu + (d * NT + nt) * 1024;
            cp_async16(so, xr[nt] + d * 64);
            cp_async16(so + 512, xr[nt] + d * 64 + 8);
          }
        }
        cp_commit();
      }
    }

#pragma unroll 1
    for (int sg = 0; sg < 8; ++sg) {
      if (sg + 2 < 8) prefetch_l2(wbase + (sg + 2) * 4096 + lane * 128);
      U4 scn = sc;
      if (sg + 1 < 8) scn = ld_nc(sp + (sg + 1) * 32);
#pragma unroll
      for (int d = 0; d < 8; ++d) {
        const int grp = sg * 8 + d;
        const U4 w = wb[d];
        if (sg < 7) wb[d] = ld_stream(wp + (grp + 8) * 32);
        U4 xc[NT][2];
        if (XMODE == 0) {
#pragma unroll
          for (int nt = 0; nt < NT; ++nt) { xc[nt][0] = xb[nt][0]; xc[nt][1] = xb[nt][1]; }
          if (grp + 1 < 64) {
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
              if (nt < ntl) {
                xb[nt][0] = ld_nc(xr[nt] + (grp + 1) * 64);
                xb[nt][1] = ld_nc(xr[nt] + (grp + 1) * 64 + 8);
              }
            }
          }
        } else {
          const int ng = grp + XD - 1;
          if (ng < 64) {
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
              if (nt < ntl) {
                const u32 so = xsu + (((d + XD - 1) % XD) * NT + nt) * 1024;
                cp_async16(so, xr[nt] + ng * 64);
                cp_async16(so + 512, xr[nt] + ng * 64 + 8);
              }
            }
          }
          cp_commit();
          cp_wait<XD - 1>();
#pragma unroll
          for (int nt = 0; nt < NT; ++nt) {
            xc[nt][0] = xb[nt][0];
            xc[nt][1] = xb[nt][1];
            if (nt < ntl) {
              const char* rp = xs + (d * NT + nt) * 1024 + lane * 16;
              xc[nt][0] = *(const U4*)rp;
              xc[nt][1] = *(const U4*)(rp + 512);
            }
          }
        }
        u32 s_lo, s_hi;
        group_scales(sc, d, s_lo, s_hi);
        group_mma<NT>(acc, w, s_lo, s_hi, xc, ntl);
      }
      sc = scn;
    }
    epilogue<MODE, NT>(acc, ntl, col0, ce, lst, tile, gsc[e], g, t, inter, yout, ss, nw1);
  }
  if (XMODE == 1) cp_wait<0>();
}

// ---------------------------------------------------------------- family B: one item per CTA
// Item = (expert, chunk of 8*NT tokens, 4*R consecutive tiles); warp w owns tiles [w*R, w*R+R).
// The chunk's x rows are staged per 512-wide supergroup in a 3-stage cp.async ring shared by the
// CTA's 4 warps (row stride 1040 B: conflict-free 16-byte fragment loads).
template <int MODE, int NT, int R>
__device__ __forceinline__ void gemm_b(GEMM_PARAMS) {
  constexpr int TM = NT * 8;
  constexpr int TPC = 4 * R;
  constexpr int RS = 1040;
  constexpr int STAGE = TM * RS;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int g = lane >> 2, t = lane & 3;
  char* smem = (char*)dsmem;
  int* rowoff = (int*)(smem + 3 * STAGE);
  const u32 sb = smem_u32(smem);

  if (MODE == 1) griddep_wait();
  griddep_launch();
  bool waited = (MODE == 1);
  const int c = ld_cg(cnt + lane);
  const int nch = (c + TM - 1) / TM;
  const int items = nch * (ntiles / TPC);
  int pre = items;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const int v = __shfl_up_sync(FULL, pre, o);
    if (lane >= o) pre += v;
  }
  const int total = __shfl_sync(FULL, pre, 31);

  for (int item = blockIdx.x; item < total; item += gridDim.x) {
    const int e = __popc(__ballot_sync(FULL, pre <= item));
    const int base = __shfl_sync(FULL, pre - items, e);
    const int ne = __shfl_sync(FULL, nch, e);
    const int ce = __shfl_sync(FULL, c, e);
    const int local = item - base;
    const int tgi = local / ne;
    const int col0 = (local - tgi * ne) * TM;
    const int ntl = min(NT, (ce - col0 + 7) >> 3);
    const int nchunks = ntl * 8 * 64;
    const int* lst = list + (size_t)e * M;

    const int tile0 = tgi * TPC + warp * R;
    const U4* wp[R];
    const U4* sp[R];
    const char* wbase[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
      const size_t tix = (size_t)e * ntiles + tile0 + r;
      wp[r] = wq + tix * (64 * 32) + lane;
      sp[r] = wsf + tix * (8 * 32) + lane;
      wbase[r] = (const char*)(wq + tix * (64 * 32));
      prefetch_l2((const char*)(wsf + tix * (8 * 32)) + lane * 128);
      prefetch_l2(wbase[r] + 4096 + lane * 128);
    }
    U4 wb[8][R];
#pragma unroll
    for (int d = 0; d < 8; ++d) {
#pragma unroll
      for (int r = 0; r < R; ++r) wb[d][r] = ld_stream(wp[r] + d * 32);
    }
    if (!waited) { griddep_wait(); waited = true; }

    if (tid < TM) {
      const int idx = min(col0 + tid, ce - 1);
      const int p = lst[idx];
      rowoff[tid] = (MODE == 1) ? (p >> 3) : p;
    }
    __syncthreads();
    for (int ci = tid; ci < nchunks; ci += 128) {
      const int row = ci >> 6, c16 = ci & 63;
      cp_async16(sb + row * RS + c16 * 16, src + (size_t)rowoff[row] * 4096 + c16 * 8);
    }
    cp_commit();
    for (int ci = tid; ci < nchunks; ci += 128) {
      const int row = ci >> 6, c16 = ci & 63;
      cp_async16(sb + STAGE + row * RS + c16 * 16, src + (size_t)rowoff[row] * 4096 + 512 + c16 * 8);
    }
    cp_commit();

    U4 sc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) sc[r] = ld_nc(sp[r]);
    float acc[R][NT][4];
#pragma unroll
    for (int r = 0; r < R; ++r) {
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) { acc[r][nt][0] = 0.f; acc[r][nt][1] = 0.f; acc[r][nt][2] = 0.f; acc[r][nt][3] = 0.f; }
    }

#pragma unroll 1
    for (int sg = 0; sg < 8; ++sg) {
      cp_wait<1>();
      __syncthreads();
      if (sg + 2 < 8) {
        const int stg = (sg + 2) % 3;
        for (int ci = tid; ci < nchunks; ci += 128) {
          const int row = ci >> 6, c16 = ci & 63;
          cp_async16(sb + stg * STAGE + row * RS + c16 * 16,
                     src + (size_t)rowoff[row] * 4096 + (sg + 2) * 512 + c16 * 8);
        }
#pragma unroll
        for (int r = 0; r < R; ++r) prefetch_l2(wbase[r] + (sg + 2) * 4096 + lane * 128);
      }
      cp_commit();
      U4 scn[R];
#pragma unroll
      for (int r = 0; r < R; ++r) {
        scn[r] = sc[r];
        if (sg + 1 < 8) scn[r] = ld_nc(sp[r] + (sg + 1) * 32);
      }
      const char* xst = smem + (sg % 3) * STAGE + g * RS + 32 * t;
#pragma unroll
      for (int d = 0; d < 8; ++d) {
        const int grp = sg * 8 + d;
        U4 xc[NT][2];
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
          xc[nt][0] = U4{0u, 0u, 0u, 0u};
          xc[nt][1] = U4{0u, 0u, 0u, 0u};
          if (nt < ntl) {
            const char* rp = xst + nt * 8 * RS + d * 128;
            xc[nt][0] = *(const U4*)rp;
            xc[nt][1] = *(const U4*)(rp + 16);
          }
        }
#pragma unroll
        for (int r = 0; r < R; ++r) {
          const U4 w = wb[d][r];
          if (sg < 7) wb[d][r] = ld_stream(wp[r] + (grp + 8) * 32);
          u32 s_lo, s_hi;
          group_scales(sc[r], d, s_lo, s_hi);
          group_mma<NT>(acc[r], w, s_lo, s_hi, xc, ntl);
        }
      }
#pragma unroll
      for (int r = 0; r < R; ++r) sc[r] = scn[r];
    }
    __syncthreads();
    const float gs = gsc[e];
#pragma unroll
    for (int r = 0; r < R; ++r)
      epilogue<MODE, NT>(acc[r], ntl, col0, ce, lst, tile0 + r, gs, g, t, inter, yout, ss, nw1);
  }
  cp_wait<0>();
}

#define DEF_A(MODE, NT, XM, AS) \
  extern "C" __global__ void __launch_bounds__(128) ga##MODE##_n##NT##_x##XM##_a##AS(GEMM_PARAMS) { \
    gemm_a<MODE, NT, XM, AS>(GEMM_PASS); }
#define DEF_B(MODE, NT, R) \
  extern "C" __global__ void __launch_bounds__(128) gb##MODE##_n##NT##_r##R(GEMM_PARAMS) { \
    gemm_b<MODE, NT, R>(GEMM_PASS); }
#define DEF_A_ALL(MODE) \
  DEF_A(MODE, 1, 0, 0) DEF_A(MODE, 1, 0, 1) DEF_A(MODE, 1, 1, 0) DEF_A(MODE, 1, 1, 1) \
  DEF_A(MODE, 2, 0, 0) DEF_A(MODE, 2, 0, 1) DEF_A(MODE, 2, 1, 0) DEF_A(MODE, 2, 1, 1)
#define DEF_B_ALL(MODE) \
  DEF_B(MODE, 1, 1) DEF_B(MODE, 2, 1) DEF_B(MODE, 2, 2) DEF_B(MODE, 4, 1) DEF_B(MODE, 4, 2)
DEF_A_ALL(1)
DEF_A_ALL(2)
DEF_B_ALL(1)
DEF_B_ALL(2)

// ---------------------------------------------------------------- normalise + weighted sum
extern "C" __global__ void __launch_bounds__(256) finalize_kernel(
    const int* __restrict__ ids, const float* __restrict__ tw, const int* __restrict__ startp, const float* __restrict__ y,
    const float* __restrict__ ss, u16* __restrict__ out) {
  griddep_wait();
  const int start = *startp;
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
  o0.x = f2bf2(acc[0], acc[1]);   o0.y = f2bf2(acc[2], acc[3]);
  o0.z = f2bf2(acc[4], acc[5]);   o0.w = f2bf2(acc[6], acc[7]);
  o1.x = f2bf2(acc[8], acc[9]);   o1.y = f2bf2(acc[10], acc[11]);
  o1.z = f2bf2(acc[12], acc[13]); o1.w = f2bf2(acc[14], acc[15]);
  U4* op = (U4*)(out + (size_t)tok * 4096 + c0);
  op[0] = o0;
  op[1] = o1;
}
"""

A_SPECS = [(nt, xm, asg) for nt in (1, 2) for xm in (0, 1) for asg in (0, 1)]
B_SPECS = [(1, 1), (2, 1), (2, 2), (4, 1), (4, 2)]
KERNEL_NAMES = (["route_kernel", "finalize_kernel"]
                + [f"ga{m}_n{nt}_x{xm}_a{asg}" for m in (1, 2) for nt, xm, asg in A_SPECS]
                + [f"gb{m}_n{nt}_r{r}" for m in (1, 2) for nt, r in B_SPECS])

# --- pack begin
# Per (tile of 16 A-rows, 64-wide K group, lane): one uint4 = 4 words, word j = MMA k-step j.
# Lane (g, t) owns A-rows g and g+8 and the 16-element NVFP4 block t of the group, so a K step j
# covers physical k = 64*grp + 16*t + 4*j + {0,1,2,3} (the same permutation is applied to x).
# Each word holds 8 E2M1 codes placed so a shift + mask yields BF16x2 bit patterns
# (sign at 15/31, 3 magnitude bits at 6..8 / 22..24): value = e2m1 * 2^-126.
# slot = (A-row +8?, k offset, half, magnitude bit, sign bit)
SLOTS = (
    (0, 0, 0, 6, 15), (0, 0, 1, 22, 31),   # a0: row g,   k+0 / k+1   -> q & mask
    (1, 0, 0, 3, 12), (1, 0, 1, 19, 28),   # a1: row g+8, k+0 / k+1   -> (q << 3) & mask
    (0, 2, 0, 0, 13), (0, 2, 1, 16, 29),   # a2: row g,   k+2 / k+3   -> mag q << 6, sign q << 2
    (1, 2, 0, 9, 14), (1, 2, 1, 25, 30),   # a3: row g+8, k+2 / k+3   -> mag q >> 3, sign q << 1
)


def rowmap13(tau, r):
    """A-row r of GEMM1 tile tau -> w13 row: rows 0-7 gate 8*tau+r, rows 8-15 up 4096+8*tau+r-8."""
    return (r >> 3) * 4096 + 8 * tau + (r & 7)


def rowmap2(tau, r):
    return 16 * tau + r


def pack_codes(xp, codes, rowmap, ntiles, tile0=0):
    """codes: int64 [rows, 4096] E2M1 codes -> int64 words [ntiles, 64, 32, 4]."""
    tau = xp.arange(ntiles).reshape(-1, 1, 1, 1) + tile0
    grp = xp.arange(64).reshape(1, -1, 1, 1)
    lane = xp.arange(32).reshape(1, 1, -1, 1)
    j = xp.arange(4).reshape(1, 1, 1, -1)
    g, t = lane >> 2, lane & 3
    word = None
    for hi8, koff, h, vb, sb in SLOTS:
        rows = rowmap(tau, g + 8 * hi8)
        k = 64 * grp + 16 * t + 4 * j + koff + h
        c = codes[rows, k]
        v = ((c & 7) << vb) | ((c >> 3) << sb)
        word = v if word is None else (word | v)
    return word


def pack_scales(xp, sf, rowmap, ntiles, tile0=0):
    """sf: int64 [rows, 256] E4M3 bytes -> int64 bytes [ntiles, 8, 32, 16]; byte 2i+h of a lane's
    16 = scale of A-row g+8h, block 4*(8*sg+i)+t (group i of supergroup sg)."""
    tau = xp.arange(ntiles).reshape(-1, 1, 1, 1) + tile0
    sg = xp.arange(8).reshape(1, -1, 1, 1)
    lane = xp.arange(32).reshape(1, 1, -1, 1)
    bi = xp.arange(16).reshape(1, 1, 1, -1)
    g, t = lane >> 2, lane & 3
    rows = rowmap(tau, g + 8 * (bi & 1))
    blk = 4 * (8 * sg + (bi >> 1)) + t
    return sf[rows, blk]
# --- pack end


def _codes(packed):
    """uint8 [rows, K/2] -> int64 [rows, K] E2M1 codes, element 2i in the low nibble."""
    p = packed.to(torch.int64)
    return torch.stack((p & 15, p >> 4), dim=-1).reshape(p.shape[0], -1)


def _scales_ok(sf_u8, codes):
    """Fast path needs every block scale to be a positive normal E4M3 (or 0 over an all-zero block)."""
    b = sf_u8.to(torch.int32)
    normal = ((b & 0x80) == 0) & ((b >> 3) >= 1) & (b != 0x7F)
    if bool(normal.all()):
        return True
    zero = b == 0
    if bool((~normal & ~zero).any()):
        return False
    mag = (codes & 7).reshape(codes.shape[0], -1, 16).amax(-1)
    return not bool((zero & (mag != 0)).any())


def _to_i32(word):
    return (word - ((word >> 31) & 1) * (1 << 32)).to(torch.int32)


def _pack_bank(w, sf, gs, rowmap, ntiles, start):
    """Pack experts [start, start+32) of one weight: words int32 [32, ntiles, 64, 32, 4],
    scales uint8 [32, ntiles, 8, 32, 16]; returns None if a scale is outside the fast path."""
    dev = w.device
    words = torch.empty((N_LOCAL, ntiles, 64, 32, 4), dtype=torch.int32, device=dev)
    scales = torch.empty((N_LOCAL, ntiles, 8, 32, 16), dtype=torch.uint8, device=dev)
    for e in range(N_LOCAL):
        codes = _codes(w[start + e])
        sfe = sf[start + e].view(torch.uint8)
        if not _scales_ok(sfe, codes):
            return None
        words[e] = _to_i32(pack_codes(torch, codes, rowmap, ntiles))
        scales[e] = pack_scales(torch, sfe.to(torch.int64), rowmap, ntiles).to(torch.uint8)
    gsc = (gs[start:start + N_LOCAL].float() * SCALE_BIAS).contiguous()
    return words, scales, gsc


BUCKETS = (1, 8, 16, 32, 128, 256)
DEFAULT_PLANS = {
    1: {"g1": ("a", 1, 1, 1, 4), "g2": ("a", 1, 1, 1, 4)},
    8: {"g1": ("a", 1, 1, 1, 4), "g2": ("a", 1, 1, 1, 4)},
    16: {"g1": ("a", 1, 1, 1, 4), "g2": ("a", 1, 1, 1, 4)},
    32: {"g1": ("a", 2, 1, 1, 4), "g2": ("a", 2, 1, 1, 4)},
    128: {"g1": ("b", 2, 2, 2), "g2": ("b", 2, 2, 2)},
    256: {"g1": ("b", 4, 2, 2), "g2": ("b", 4, 2, 2)},
}


def _bucket(m):
    for b in BUCKETS:
        if m <= b:
            return b
    return BUCKETS[-1]


def _kname(mode, spec):
    if spec[0] == "a":
        return f"ga{mode}_n{spec[1]}_x{spec[2]}_a{spec[3]}"
    return f"gb{mode}_n{spec[1]}_r{spec[2]}"


def _smem_bytes(spec):
    if spec[0] == "a":
        return 4 * 8 * spec[1] * 1024 if spec[2] else 0
    tm = 8 * spec[1]
    return 3 * tm * 1040 + tm * 4


class _Kernels:
    def __init__(self):
        import cupy as cp
        self.cp = cp
        t0 = time.time()
        self.mod = cp.RawModule(code=CUDA_SRC, options=("--std=c++17",))
        self.fn = {name: self.mod.get_function(name) for name in KERNEL_NAMES}
        for mode in (1, 2):
            for nt, xm, asg in A_SPECS:
                n = _smem_bytes(("a", nt, xm, asg, 1))
                if n > 48 * 1024:
                    self._set_smem(self.fn[_kname(mode, ("a", nt, xm, asg))], n)
            for nt, r in B_SPECS:
                n = _smem_bytes(("b", nt, r, 1))
                if n > 48 * 1024:
                    self._set_smem(self.fn[_kname(mode, ("b", nt, r))], n)
        self.compile_s = time.time() - t0
        self.pdl = None
        try:
            self.pdl = _PDL()
        except Exception as exc:  # noqa: BLE001
            print(f"OKC| PDL unavailable: {exc!r}", flush=True)

    def _set_smem(self, fn, n):
        try:
            fn.max_dynamic_shared_size_bytes = n
        except Exception:  # noqa: BLE001
            drv = self.cp.cuda.driver
            drv.funcSetAttribute(_fptr(fn), getattr(drv, "CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES", 8), n)

    def occupancy(self, name, smem):
        try:
            return int(self.cp.cuda.driver.occupancyMaxActiveBlocksPerMultiprocessor(_fptr(self.fn[name]), 128, smem))
        except Exception:  # noqa: BLE001
            return -1

    def launch(self, name, grid, block, args, smem=0, pdl=False):
        stream = torch.cuda.current_stream().cuda_stream
        if pdl and self.pdl is not None:
            self.pdl.launch(_fptr(self.fn[name]), grid, block, smem, stream, args)
            return
        cp = self.cp
        with cp.cuda.ExternalStream(stream):
            self.fn[name]((grid,), (block,), args, shared_mem=smem)


def _fptr(fn):
    for obj in (fn, getattr(fn, "kernel", None)):
        ptr = getattr(obj, "ptr", None)
        if ptr is not None:
            return int(ptr)
    raise AttributeError("no CUfunction pointer")


class _PDL:
    """Launch with programmatic stream serialization (cuLaunchKernelEx): the kernel may start while
    the previous one in the stream finishes; it calls griddepcontrol.wait before reading its results."""

    def __init__(self):
        from cuda.bindings import driver as cu
        self.cu = cu
        attr = cu.CUlaunchAttribute()
        attr.id = cu.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION
        attr.value.programmaticStreamSerializationAllowed = 1
        self.attr = attr

    def launch(self, fptr, grid, block, smem, stream, args):
        cu = self.cu
        cfg = cu.CUlaunchConfig()
        cfg.gridDimX, cfg.gridDimY, cfg.gridDimZ = grid, 1, 1
        cfg.blockDimX, cfg.blockDimY, cfg.blockDimZ = block, 1, 1
        cfg.sharedMemBytes = smem
        cfg.hStream = cu.CUstream(stream)
        cfg.attrs = [self.attr]
        cfg.numAttrs = 1
        store = [np.array([a]) for a in args]
        params = np.array([v.ctypes.data for v in store], dtype=np.uint64)
        res = cu.cuLaunchKernelEx(cfg, cu.CUfunction(fptr), params.ctypes.data, 0)
        err = res[0] if isinstance(res, tuple) else res
        if err != cu.CUresult.CUDA_SUCCESS:
            raise RuntimeError(f"cuLaunchKernelEx: {err}")


def _p(t):
    return np.uint64(t.data_ptr())


def _i(v):
    return np.int32(v)


# <<< muse_moe_w4a16 kernels


# ============================================================ layer pieces

def _attn_glue_sglang(qkv, data, state):
    cfg = data["config"]
    tokens, hq, hkv, d = cfg["tokens"], cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"]
    if cfg["rope_theta"]:
        q, k = state["qk_norm"](qkv, data["positions"], state["cos_sin"])
    else:
        q, k = state["qk_norm"](qkv)
    v = qkv[:, hq * d + hkv * d: hq * d + 2 * hkv * d]
    k = k.reshape(tokens, hkv * d)
    if cfg["kv_scale"] != 1.0:
        k, v = k / data["k_scale"], v / data["v_scale"]
    k_cache, v_cache = data["k_cache"], data["v_cache"]
    store_cache(k.to(FP8).view(torch.uint8), v.to(FP8).view(torch.uint8),
                k_cache.view(-1, hkv * d).view(torch.uint8), v_cache.view(-1, hkv * d).view(torch.uint8),
                data["cache_loc"], reserved_skip_index=-1)
    return q.view(tokens, hq, d).to(FP8)


def _attn_glue_triton(qkv, data, state):
    cfg = data["config"]
    tokens = cfg["tokens"]
    q8 = torch.empty((tokens, 16, 64), dtype=FP8, device=qkv.device)
    _qk_prep_kernel[(tokens,)](
        qkv, data["positions"], data["cache_loc"], state["cos_sin"], q8, data["k_cache"], data["v_cache"],
        data["k_scale"], data["v_scale"], ROPE=bool(cfg["rope_theta"]), SCALED=cfg["kv_scale"] != 1.0,
        num_warps=4)
    return q8


def _attn_default_plan(cfg, capacity):
    """(splits, BLOCK_N, num_warps, num_stages), as muse_attention_decode's default."""
    pairs = cfg["batch"] * cfg["num_kv_heads"]
    if cfg["window"]:
        plan = [max(1, min(16, 32 // pairs)), 64, 4, 2]
    else:
        plan = [max(1, min(64, 264 // pairs)), 128 if cfg["q_len"] == 1 else 64, 4, 3]
    span = min(capacity, cfg["window"]) if cfg["window"] else capacity
    plan[0] = max(1, min(plan[0], triton.cdiv(span, plan[1])))
    return tuple(plan)


# muse_attention_decode's tuned plans on the scored shapes, keyed (batch, q_len, sliding).
ATTN_PLANS = {(1, 1, True): (32, 64, 8, 2), (1, 1, False): (128, 128, 4, 4), (16, 1, True): (8, 128, 4, 2),
              (16, 1, False): (12, 128, 4, 4), (32, 1, True): (4, 128, 4, 2), (32, 1, False): (6, 128, 4, 4),
              (1, 8, True): (16, 64, 8, 2), (1, 8, False): (64, 128, 4, 3), (16, 8, True): (8, 64, 8, 2),
              (16, 8, False): (12, 64, 4, 4), (32, 8, True): (4, 64, 8, 2), (32, 8, False): (6, 64, 4, 2)}


def _attn_fused(qkv, data, state, plan=None):
    """qkv [T, 2304] -> gated attention output [T, 1024] BF16, writing the new cache rows."""
    cfg = data["config"]
    B, L = cfg["batch"], cfg["q_len"]
    hq, hkv, d, page = 16, 2, 64, cfg["page_size"]
    page_table = data["page_table"]
    if plan is None:
        plan = ATTN_PLANS.get((B, L, bool(cfg["window"]))) if page == 1 else None
        if plan is None:
            plan = _attn_default_plan(cfg, page_table.shape[1] * page)
    splits, bn, warps, stages = plan
    g = hq // hkv
    m_pad = max(16, triton.next_power_of_2(L * g))
    l_pad = max(16, triton.next_power_of_2(L))
    s_pad = triton.next_power_of_2(splits)
    sc = max(1, min(s_pad, 8192 // (m_pad * d)))
    out = torch.empty((B * L, hq * d), dtype=torch.bfloat16, device=qkv.device)
    if splits > 1:
        ws_o = torch.empty(B * hkv * splits * m_pad * d, dtype=torch.float32, device=qkv.device)
        ws_ml = torch.empty(B * hkv * splits * 2 * m_pad, dtype=torch.float32, device=qkv.device)
    else:
        ws_o = ws_ml = out
    rope = bool(cfg["rope_theta"])
    freq = state["inv_freq"] if rope else data["k_scale"]
    q_scale = cfg["qk_scale_factor"] * cfg["sm_scale"] * LOG2E
    _gated_attn_kernel[(splits, hkv, B)](
        qkv, data["k_cache"].view(torch.uint8), data["v_cache"].view(torch.uint8), page_table,
        data["seq_lens"], data["cache_loc"], freq, data["k_scale"], data["v_scale"],
        out, ws_o, ws_ml, state["attn_counters"],
        page_table.stride(0), qkv.stride(0), q_scale, splits,
        HQ=hq, HKV=hkv, D=d, L=L, PAGE=page, WINDOW=cfg["window"], ROPE=rope,
        BLOCK_N=bn, M_PAD=m_pad, L_PAD=l_pad, ONE_SPLIT=splits == 1, S_PAD=s_pad, SC=sc, EPS=RMS_EPS,
        num_warps=warps, num_stages=stages)
    return out


def _attention_fa3(qkv, data, state):
    """qk prep (Triton or SGLang), FA3, SGLang's norm-gate: [T, 1024] BF16."""
    cfg = data["config"]
    batch, length, tokens = cfg["batch"], cfg["q_len"], cfg["tokens"]
    hq, hkv, d = 16, 2, 64
    window = cfg["window"]
    gate = qkv[:, hq * d + 2 * hkv * d:]
    if state["use_qk_triton"]:
        q8 = _attn_glue_triton(qkv, data, state)
    else:
        q8 = _attn_glue_sglang(qkv, data, state)
    descale = {}
    if cfg["kv_scale"] != 1.0:
        descale = dict(k_descale=data["k_scale"].reshape(1, 1).expand(batch, hkv),
                       v_descale=data["v_scale"].reshape(1, 1).expand(batch, hkv))
    out = flash_attn_with_kvcache(
        q=q8, k_cache=data["k_cache"], v_cache=data["v_cache"], page_table=data["page_table"],
        cache_seqlens=data["cache_seqlens"], cu_seqlens_q=data["cu_seqlens_q"], max_seqlen_q=length,
        softmax_scale=cfg["sm_scale"] * cfg["qk_scale_factor"], causal=True,
        window_size=(window - 1, 0) if window else (-1, -1), scheduler_metadata=data["scheduler_metadata"],
        **descale)
    if isinstance(out, tuple):
        out = out[0]
    return state["o_norm_gate"](out.reshape(tokens, hq * d).to(torch.bfloat16), gate)


def _attn_bd(qkv, data, state, plan):
    """Decode only (q_len 1): Triton qk prep (stores the new k/v), then _attn_bd_kernel."""
    cfg = data["config"]
    B = cfg["batch"]
    splits, bn, warps, stages = plan[:4]
    sep = len(plan) > 4 and plan[4] and splits > 1
    q8 = _attn_glue_triton(qkv, data, state)
    out = torch.empty((B, 1024), dtype=torch.bfloat16, device=qkv.device)
    if splits > 1:
        ws_o = torch.empty(B * splits * 2048, dtype=torch.float32, device=qkv.device)
        ws_ml = torch.empty(B * splits * 32, dtype=torch.float32, device=qkv.device)
    else:
        ws_o = ws_ml = out
    _attn_bd_kernel[(splits, B)](
        q8, data["k_cache"].view(torch.uint8), data["v_cache"].view(torch.uint8), data["page_table"],
        data["cache_seqlens"], qkv, out, ws_o, ws_ml, state["bd_counters"], data["k_scale"], data["v_scale"],
        data["page_table"].stride(0), qkv.stride(0), cfg["qk_scale_factor"] * cfg["sm_scale"] * LOG2E, splits,
        PAGE=cfg["page_size"], WINDOW=cfg["window"], BLOCK_N=bn, S_PAD=max(2, triton.next_power_of_2(splits)),
        ONE_SPLIT=splits == 1, SEP_MERGE=sep, num_warps=warps, num_stages=stages)
    if sep:
        _attn_bd_combine_kernel[(B, 16)](ws_o, ws_ml, qkv, data["v_scale"], out, splits, qkv.stride(0),
                                         S_PAD=max(2, triton.next_power_of_2(splits)), num_warps=4)
    return out


def _attention(qkv, data, state):
    """Gated attention output [T, 1024] BF16 by the path chosen for this shape."""
    cfg = data["config"]
    mode = state["attn_mode"].get((cfg["batch"], cfg["q_len"], bool(cfg["window"])))
    if mode is None:
        fused = state["use_attn_fused"] and (cfg["q_len"] == 1 or bool(cfg["window"]))
        mode = ("fused", None) if fused else ("fa3", None)
    kind, plan = mode
    if kind == "bd":
        return _attn_bd(qkv, data, state, plan)
    if kind == "fused":
        return _attn_fused(qkv, data, state, plan)
    return _attention_fa3(qkv, data, state)


def _moe_bucket(tokens):
    for b in (1, 8, 16, 32, 64, 128, 256):
        if tokens <= b:
            return b
    return 1 << 30


def _moe_marlin(x, topk_weights, topk_ids, data, state):
    """SGLang: pre-expert norm, then Marlin experts and the Triton post-expert norm."""
    local_ids = (topk_ids - data["local_start"]) % N_EXPERTS
    return _experts_marlin(state["pre_expert_norm"](x), topk_weights, local_ids, state)


def _experts_marlin(x, topk_weights, topk_ids, state):
    bank = state["bank"]
    num_tokens, size_k = x.shape
    size_n = bank["size_n"]
    gemm1_n = 2 * size_n
    local_ids = bank["expert_map"][topk_ids].contiguous()
    topk_weights = topk_weights.to(torch.float32).contiguous()
    for block_size_m in BLOCK_SIZE_M_CANDIDATES:
        if num_tokens * TOP_K / LOCAL_EXPERTS / block_size_m < 0.9:
            break
    sorted_ids, block_experts, n_padded = moe_align_block_size(local_ids, block_size_m, N_EXPERTS)
    cache2 = torch.empty((num_tokens * TOP_K, size_n), device=x.device, dtype=x.dtype)
    cache13 = torch.empty((num_tokens * TOP_K * max(gemm1_n, size_k),), device=x.device, dtype=x.dtype)
    cache1 = cache13[: num_tokens * TOP_K * gemm1_n].view(-1, gemm1_n)
    cache3 = cache13[: num_tokens * TOP_K * size_k].view(-1, size_k)
    common = dict(moe_block_size=block_size_m, mul_topk_weights=False, is_ep=True,
                  b_q_type=scalar_types.float4_e2m1f, is_k_full=True, use_atomic_add=False,
                  use_fp32_reduce=True, is_zp_float=False)
    ws = bank["workspace"]
    cache1 = moe_wna16_marlin_gemm(
        x, cache1, bank["w13"], None, bank["w13_s"], bank["w13_gs"], None, None, None, ws,
        sorted_ids, block_experts, n_padded, topk_weights, top_k=TOP_K,
        size_m=num_tokens, size_n=gemm1_n, size_k=size_k, **common)
    silu_and_mul(cache1.view(-1, gemm1_n), cache2, expert_ids=local_ids.view(-1), expert_step=1)
    y = moe_wna16_marlin_gemm(
        cache2, cache3, bank["w2"], None, bank["w2_s"], bank["w2_gs"], None, None, None, ws,
        sorted_ids, block_experts, n_padded, topk_weights, top_k=1,
        size_m=num_tokens * TOP_K, size_n=size_k, size_k=size_n, **common).view(num_tokens, TOP_K, size_k)
    return fused_post_expert_norm_weighted_sum(
        y, topk_weights, norm_weight=state["post_expert_w"], eps=POST_NORM_EPS, weight_first=True,
        slot_expert_ids=local_ids)


def _marlin_route(topk_ids, local_start, tokens, state):
    """Local expert ids and Marlin's block alignment (on the router's side stream)."""
    routes = tokens * TOP_K
    local_ids = torch.empty((tokens, TOP_K), dtype=torch.int32, device=topk_ids.device)
    _local_ids_kernel[(triton.cdiv(routes, 1024),)](topk_ids, local_start, local_ids, routes, BLOCK=1024,
                                                     num_warps=4)
    for block_size_m in BLOCK_SIZE_M_CANDIDATES:
        if tokens * TOP_K / LOCAL_EXPERTS / block_size_m < 0.9:
            break
    sorted_ids, block_experts, n_padded = moe_align_block_size(local_ids, block_size_m, N_EXPERTS)
    return local_ids, sorted_ids, block_experts, n_padded, block_size_m


def _router_fp32(x, state):
    """FP32 router logits [T, 256] for T <= 8 (SGLang's F.linear in FP32, as one Triton launch)."""
    tokens = x.shape[0]
    out = torch.zeros((tokens, N_EXPERTS), dtype=torch.float32, device=x.device)
    bn, bk, split = state["router_plan"]
    _router_gemv_kernel[(N_EXPERTS // bn, split)](x, state["router"], out, tokens, K=HIDDEN, BN=bn, BK=bk,
                                                  TP=max(2, triton.next_power_of_2(tokens)), SPLIT=split,
                                                  num_warps=4, num_stages=3)
    return out


def _router_hilo(x, state):
    """Router logits [T, 256] for 8 < T <= 32 from BF16 x and the hi/lo pair (as SGLang above 8 tokens)."""
    tokens = x.shape[0]
    out = torch.zeros((tokens, N_EXPERTS), dtype=torch.float32, device=x.device)
    bn, bk, split = state["router_dot_plan"]
    _router_dot_kernel[(N_EXPERTS // bn, split)](x, state["router_hl"], out, tokens, K=HIDDEN, BN=bn, BK=bk,
                                                 TP=max(16, triton.next_power_of_2(tokens)), SPLIT=split,
                                                 num_warps=4, num_stages=3)
    return out


def _pre_expert_norm(x, state):
    out = torch.empty_like(x)
    _rmsnorm_rows_kernel[(x.shape[0],)](x, state["pre_expert_gain"], out, N=D_EXPERT, EPS=RMS_EPS, num_warps=4)
    return out


def _experts_marlin_routed(x, topk_weights, route, state):
    """MuseSpark1xFp4Experts' Marlin path on pre-normed x, with the routing prep done already."""
    local_ids, sorted_ids, block_experts, n_padded, block_size_m = route
    bank = state["bank"]
    num_tokens, size_k = x.shape
    size_n = bank["size_n"]
    gemm1_n = 2 * size_n
    topk_weights = topk_weights.to(torch.float32).contiguous()
    cache2 = torch.empty((num_tokens * TOP_K, size_n), device=x.device, dtype=x.dtype)
    cache13 = torch.empty((num_tokens * TOP_K * max(gemm1_n, size_k),), device=x.device, dtype=x.dtype)
    cache1 = cache13[: num_tokens * TOP_K * gemm1_n].view(-1, gemm1_n)
    cache3 = cache13[: num_tokens * TOP_K * size_k].view(-1, size_k)
    common = dict(moe_block_size=block_size_m, mul_topk_weights=False, is_ep=True,
                  b_q_type=scalar_types.float4_e2m1f, is_k_full=True, use_atomic_add=False,
                  use_fp32_reduce=True, is_zp_float=False)
    ws = bank["workspace"]
    cache1 = moe_wna16_marlin_gemm(
        x, cache1, bank["w13"], None, bank["w13_s"], bank["w13_gs"], None, None, None, ws,
        sorted_ids, block_experts, n_padded, topk_weights, top_k=TOP_K,
        size_m=num_tokens, size_n=gemm1_n, size_k=size_k, **common)
    silu_and_mul(cache1.view(-1, gemm1_n), cache2, expert_ids=local_ids.view(-1), expert_step=1)
    y = moe_wna16_marlin_gemm(
        cache2, cache3, bank["w2"], None, bank["w2_s"], bank["w2_gs"], None, None, None, ws,
        sorted_ids, block_experts, n_padded, topk_weights, top_k=1,
        size_m=num_tokens * TOP_K, size_n=size_k, size_k=size_n, **common).view(num_tokens, TOP_K, size_k)
    return fused_post_expert_norm_weighted_sum(
        y, topk_weights, norm_weight=state["post_expert_w"], eps=POST_NORM_EPS, weight_first=True,
        slot_expert_ids=local_ids)


def _cuda_moe_route(topk_ids, local_start, tokens, state):
    """Per-local-expert route lists (one CTA; on the router's side stream). Also zeroes ss."""
    dev = topk_ids.device
    cnt = torch.empty(N_LOCAL, dtype=torch.int32, device=dev)
    lst = torch.empty(N_LOCAL * tokens, dtype=torch.int32, device=dev)
    ss = torch.empty(tokens * TOP_K, dtype=torch.float32, device=dev)
    state["mw_k"].launch("route_kernel", 1, 1024, (_p(topk_ids), _i(tokens * TOP_K), _i(tokens), _p(local_start),
                                                   _p(cnt), _p(lst), _p(ss)))
    return cnt, lst, ss


def _cuda_moe(x, topk_weights, topk_ids, local_start, route, plan, state):
    """x: pre-normed expert input [T, 4096] BF16 -> expert output [T, 4096] BF16."""
    cnt, lst, ss = route
    m = x.shape[0]
    dev = x.device
    k = state["mw_k"]
    pdl = plan.get("pdl", False) and k.pdl is not None
    inter = torch.empty((m * TOP_K, I), dtype=torch.bfloat16, device=dev)
    y = torch.empty((m * TOP_K, H), dtype=torch.float32, device=dev)
    out = torch.empty((m, H), dtype=torch.bfloat16, device=dev)
    for mode, spec, w, sf, gs, src, ntiles in ((1, plan["g1"], state["w13q"], state["w13s"], state["g13"], x, 512),
                                                (2, plan["g2"], state["w2q"], state["w2s"], state["g2"], inter, 256)):
        k.launch(_kname(mode, spec), state["sms"] * spec[-1], 128,
                 (_p(w), _p(sf), _p(gs), _p(src), _p(cnt), _p(lst), _i(m), _i(ntiles), _p(inter), _p(y), _p(ss),
                  _p(state["post_expert_gain"])), _smem_bytes(spec), pdl=pdl)
    k.launch("finalize_kernel", m, 256, (_p(topk_ids), _p(topk_weights), _p(local_start), _p(y), _p(ss), _p(out)),
             pdl=pdl)
    return out


def _cuda_plan(tokens, state):
    return state["cuda_plans"].get(_moe_bucket(tokens))


def _moe_align(topk_ids, local_start, tokens, plan, state):
    """Token lists per local expert and the work items (runs on the router's stream)."""
    bm = plan[1]
    device = topk_ids.device
    routes = tokens * TOP_K
    mc = triton.cdiv(tokens, bm)
    w_max = min(LOCAL_EXPERTS * mc, triton.cdiv(routes, bm) + min(LOCAL_EXPERTS, routes))
    lists = torch.empty((LOCAL_EXPERTS, tokens), dtype=torch.int32, device=device)
    counts = torch.empty((LOCAL_EXPERTS,), dtype=torch.int32, device=device)
    items = torch.empty((w_max,), dtype=torch.int32, device=device)
    nitems = torch.empty((1,), dtype=torch.int32, device=device)
    _moe_align_kernel[(1,)](topk_ids, local_start, lists, counts, items, nitems, routes, tokens,
                            BM=bm, CH=256, MC_P2=max(2, triton.next_power_of_2(mc)), num_warps=4)
    return lists, counts, items, nitems, w_max


def _moe_gu(x, align, plan, state):
    bn, bm, nw, ns = plan
    lists, counts, items, nitems, w_max = align
    tokens = x.shape[0]
    inter = torch.empty((tokens * TOP_K, D_EXPERT), dtype=torch.bfloat16, device=x.device)
    _moe_gemm_kernel[(w_max, D_EXPERT // bn)](
        x, state["pre_expert_gain"], state["w13_r"], state["w13_sf"], state["w13_gs"], lists, counts, items, nitems,
        inter, tokens, N=D_EXPERT, K=D_EXPERT, GATED=True, BN=bn, BM=bm, ASM=state["fp4_asm"],
        num_warps=nw, num_stages=ns)
    return inter


def _moe_down(inter, tokens, align, plan, state):
    bn, bm, nw, ns = plan
    lists, counts, items, nitems, w_max = align
    y = torch.empty((tokens * TOP_K, D_EXPERT), dtype=torch.bfloat16, device=inter.device)
    _moe_gemm_kernel[(w_max, D_EXPERT // bn)](
        inter, state["pre_expert_gain"], state["w2_r"], state["w2_sf"], state["w2_gs"], lists, counts, items, nitems,
        y, tokens, N=D_EXPERT, K=D_EXPERT, GATED=False, BN=bn, BM=bm, ASM=state["fp4_asm"],
        num_warps=nw, num_stages=ns)
    return y


def _moe_post(y, topk_weights, topk_ids, local_start, tokens, state):
    out = torch.empty((tokens, D_EXPERT), dtype=torch.bfloat16, device=y.device)
    _post_expert_kernel[(tokens,)](y, topk_ids, topk_weights, local_start, state["post_expert_gain"], out,
                                   H=D_EXPERT, num_warps=16)
    return out


def _moe_triton(x, topk_weights, topk_ids, local_start, align, plan, state):
    """x: the pooler output [T, 4096] (pre-norm). Returns the expert output [T, 4096] BF16."""
    tokens = x.shape[0]
    inter = _moe_gu(x, align, plan, state)
    y = _moe_down(inter, tokens, align, plan, state)
    return _moe_post(y, topk_weights, topk_ids, local_start, tokens, state)


def _ffn_boundary(stream, ffn_out, tokens, state):
    if state["use_ffn_triton"] and ffn_out.shape[1] < HIDDEN:  # (slower than SGLang's on full rows)
        nf = ffn_out.shape[1]
        out_s = torch.empty_like(stream)
        out_h = torch.empty((tokens, HIDDEN), dtype=torch.bfloat16, device=stream.device)
        _ffn_boundary_kernel[(tokens,)](stream, ffn_out, state["post_ffn_gain"], state["ffn_alpha"],
                                        state["ffn_beta"], state["next_attn_gain"], out_s, out_h, NF=nf,
                                        num_warps=16)
        return out_h, out_s
    if ffn_out.shape[1] != HIDDEN:
        ffn_out = F.pad(ffn_out, (0, HIDDEN - ffn_out.shape[1]))
    h, s, _ = state["ffn_boundary"](stream, ffn_out, branch_dtype=torch.bfloat16)
    return h, s


def _l2_prefetch(nbytes_pooler, state):
    """Prefetch the o projection and the first nbytes_pooler bytes of the pooler into L2."""
    for w, n in ((state["o_bytes"], state["o_bytes"].numel()), (state["pooler_bytes"], nbytes_pooler)):
        n = min(n, w.numel())
        if n >= 128:
            _l2_prefetch_kernel[(triton.cdiv(n, 512 * 128),)](w, n, LINES=512, num_warps=4)


def kernel_fn(data, state):
    cfg = data["config"]
    batch, length, tokens = cfg["batch"], cfg["q_len"], cfg["tokens"]
    dense = state["dense"]
    qkv = _gemm(data["attn_input"], dense["qkv_gate"])
    window = cfg["window"]
    prefetch = state["prefetch"].get((tokens, bool(window)))
    if prefetch is not None:
        # Attention is latency-bound here: let the L2 pull in the next weights meanwhile.
        state["side_stream"].wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(state["side_stream"]):
            _l2_prefetch(prefetch, state)
    o = _attention(qkv, data, state)
    attn_output = _gemm(o, dense["o"])

    split_router = tokens > ROUTER_FP32_MAX_TOKENS
    ffn_input, stream, router_input = state["attn_boundary"](
        data["stream"], attn_output, branch_dtype=torch.bfloat16, router_dtype=None if split_router else torch.float32)
    plan = state["moe_plans"].get(_moe_bucket(tokens))
    cplan = _cuda_plan(tokens, state)
    main_stream, side_stream = torch.cuda.current_stream(), state["side_stream"]
    side_stream.wait_stream(main_stream)
    expert_input = _gemm(ffn_input, dense["pooler"])
    with torch.cuda.stream(side_stream):
        if split_router and tokens <= 32 and state["use_router_dot"]:
            logits = _router_hilo(ffn_input, state)
        elif split_router:
            logits = torch.mm(ffn_input, state["router_hi_t"], out_dtype=torch.float32)
            logits += torch.mm(ffn_input, state["router_lo_t"], out_dtype=torch.float32)
        elif state["use_router_triton"]:
            logits = _router_fp32(router_input, state)
        else:
            logits = F.linear(router_input, state["router"])
        topk_weights, topk_ids = state["routing"](None, logits, TOP_K, True)
        if cplan:
            topk_ids = topk_ids.to(torch.int32).contiguous()
            topk_weights = topk_weights.to(torch.float32).contiguous()
            align = _cuda_moe_route(topk_ids, data["local_start"], tokens, state)
        elif plan:
            align = _moe_align(topk_ids, data["local_start"], tokens, plan, state)
        elif state["marlin_side"]:
            align = _marlin_route(topk_ids, data["local_start"], tokens, state)
        else:
            align = None
    if cplan or (not plan and state["marlin_side"]):
        x_normed = _pre_expert_norm(expert_input, state)  # overlaps the router's tail
    main_stream.wait_stream(side_stream)
    if not torch.cuda.is_current_stream_capturing():
        for tensor in (topk_weights, topk_ids, *(align[:3] if cplan else align[:4] if align else ())):
            tensor.record_stream(main_stream)
    if cplan:
        expert_output = _cuda_moe(x_normed, topk_weights, topk_ids, data["local_start"], align, cplan, state)
    elif plan:
        expert_output = _moe_triton(expert_input, topk_weights, topk_ids, data["local_start"], align, plan, state)
    elif state["marlin_side"]:
        expert_output = _experts_marlin_routed(x_normed, topk_weights, align, state)
    else:
        expert_output = _moe_marlin(expert_input, topk_weights, topk_ids, data, state)
    if tokens <= SLICED_UNPOOL_MAX_TOKENS:
        ffn_output = _gemm(expert_output, dense["unpooler"][:UNPOOL_SLICE])
    else:
        ffn_output = _gemm(expert_output, dense["unpooler"])
    next_attn_input, stream = _ffn_boundary(stream, ffn_output, tokens, state)
    return next_attn_input, stream, topk_ids


# ============================================================ prepare and the dev harness

def prepare(weights):
    t0 = time.time()
    device = weights["qkv_gate"].device
    router = weights["router"]
    hi = router.to(torch.bfloat16)
    lo = (router - hi.float()).to(torch.bfloat16)
    inv_freq = 1.0 / (ROPE_THETA ** (torch.arange(0, 64, 2, dtype=torch.float, device=device) / 64))
    freqs = torch.einsum("i,j -> ij", torch.arange(ROPE_POSITIONS, dtype=torch.float, device=device), inv_freq)
    pre_ffn = _norm(MuseSpark1xRMSNorm, weights["pre_ffn_norm"], HIDDEN, RMS_EPS)
    next_pre_attn = _norm(MuseSpark1xRMSNorm, weights["next_pre_attn_norm"], HIDDEN, RMS_EPS)
    post_attn = _norm(MuseSpark1xRMSNorm, None, HIDDEN, POST_NORM_EPS, is_post_norm=True,
                      post_norm_gain_center_type="one", residual_id=1)
    post_ffn = _norm(MuseSpark1xRMSNormWithInputScale, weights["post_ffn_norm"], HIDDEN, POST_NORM_EPS,
                     is_post_norm=True, post_norm_gain_center_type="one", residual_id=2)
    post_expert = _norm(MuseSpark1xRMSNormWithInputScale, weights["post_expert_norm"], D_EXPERT, POST_NORM_EPS,
                        is_post_norm=True, post_norm_gain_center_type="one", residual_id=2)
    ffn_alpha, ffn_beta = _residual_coefficients(weights["ffn_residual_gate"])
    state = {
        "dense": {name: weights[name].contiguous() for name in ("qkv_gate", "o", "pooler", "unpooler")},
        "router": router.contiguous(),
        "router_hi_t": hi.t().contiguous(),
        "router_lo_t": lo.t().contiguous(),
        "routing": FusedMuseSparkRouting(expert_bias=weights["router_bias"].float().contiguous(), route_scale=1.0,
                                         router_output_multiplier=0.1767766952966369,
                                         router_score_division_eps=1e-15),
        "cos_sin": torch.cat((freqs.cos(), freqs.sin()), dim=-1).contiguous(),
        "qk_norm": FusedQKNorm(head_dim=64, num_q_heads=16, num_kv_heads=2, eps=RMS_EPS),
        "o_norm_gate": FusedRMSNormGate(MuseSpark1xRMSNorm(64, eps=RMS_EPS, has_weight=False), True, 64),
        "attn_boundary": FusedPostNormResidualPreNorm(post_attn, _residual(weights["attn_residual_gate"]), pre_ffn),
        "ffn_boundary": FusedPostNormResidualPreNorm(post_ffn, _residual(weights["ffn_residual_gate"]), next_pre_attn),
        "pre_expert_norm": _norm(MuseSpark1xRMSNorm, weights["pre_expert_norm"], D_EXPERT, RMS_EPS),
        "post_expert_w": post_expert._get_effective_weight().detach().to(torch.bfloat16),
        "bank": _marlin_bank(weights),
        "side_stream": torch.cuda.Stream(device),
        "_modules": (pre_ffn, next_pre_attn, post_attn, post_ffn, post_expert),
        # Triton paths.
        "w13_r": _repack_fp4(weights["w13"].contiguous()),
        "w2_r": _repack_fp4(weights["w2"].contiguous()),
        "w13_sf": weights["w13_sf"].contiguous(),
        "w2_sf": weights["w2_sf"].contiguous(),
        "w13_gs": weights["w13_gs"].float().contiguous(),
        "w2_gs": weights["w2_gs"].float().contiguous(),
        "pre_expert_gain": (1.0 + weights["pre_expert_norm"].float()).contiguous(),
        "post_expert_gain": (1.0 + weights["post_expert_norm"].float()).contiguous(),
        "post_ffn_gain": (1.0 + weights["post_ffn_norm"].float()).contiguous(),
        "next_attn_gain": (1.0 + weights["next_pre_attn_norm"].float()).contiguous(),
        "ffn_alpha": ffn_alpha,
        "ffn_beta": ffn_beta,
        "fp4_asm": True,
        "use_qk_triton": False,
        "use_ffn_triton": False,
        "moe_plans": {},
        "marlin_side": False,  # Marlin routing prep on the side stream + Triton pre-expert norm
        "use_router_triton": False,
        "router_plan": (4, 256, 8),  # (BN, BK, SPLIT): H02 probe
        "router_dot_plan": (16, 128, 16),  # H04 probe
        "use_router_dot": False,
        "router_hl": torch.cat([hi, lo], dim=1).contiguous(),  # [256, 2 * 8192] BF16: hi | lo
        "cuda_plans": {},      # token bucket -> (NT, blocks per SM) for the CUDA expert path
        "sms": torch.cuda.get_device_properties(device).multi_processor_count,
        "prefetch": {},   # (tokens, sliding) -> pooler bytes to prefetch along with o
        "inv_freq": inv_freq.contiguous(),
        "attn_counters": torch.zeros(1 << 16, dtype=torch.int32, device=device),
        "bd_counters": torch.zeros(1 << 12, dtype=torch.int32, device=device),
        "use_attn_fused": False,
        "attn_mode": {},  # (batch, q_len, sliding) -> ("fa3" | "fused" | "bd", plan), from the layer harness
    }
    state["o_bytes"] = state["dense"]["o"].view(-1).view(torch.uint8)
    state["pooler_bytes"] = state["dense"]["pooler"].view(-1).view(torch.uint8)
    del freqs
    torch.cuda.synchronize()
    _log(f"base prepare {time.time() - t0:.1f}s")
    if DEV:
        for name, fn in (("qk", _check_qk), ("ffn", _check_ffn), ("router", _check_router), ("moe", _check_marlin_side),
                         ("cuda-moe", _tune_cuda_moe), ("layer", _tune_layer)):
            try:
                fn(state, weights, t0)
            except Exception as exc:  # noqa: BLE001
                _log(f"{name} harness failed: {type(exc).__name__}: {str(exc)[:300]}")
                _log(traceback.format_exc()[-1200:].replace("\n", " | "))
            torch.cuda.synchronize()
    _log(f"use qk={state['use_qk_triton']} ffn={state['use_ffn_triton']} marlin_side={state['marlin_side']} "
         f"cuda_moe={state['cuda_plans']} prepare {time.time() - t0:.1f}s")
    torch.cuda.synchronize()
    return state


def _rel(a, b):
    return float((a.float() - b.float()).norm() / b.float().norm().clamp(min=1e-12))


def _bench_us(fn, flush, reps=20):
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


def _fake_data(tokens, kv_scale, rope, device, gen):
    rows = 4096
    cache = lambda: (torch.randn((rows, 1, 2, 64), generator=gen, device=device)).to(FP8)  # noqa: E731
    return {
        "positions": torch.randint(0, 300000, (tokens,), generator=gen, device=device),
        "cache_loc": torch.randperm(rows, generator=gen, device=device)[:tokens],
        "k_cache": cache(), "v_cache": cache(),
        "k_scale": torch.tensor(kv_scale, dtype=torch.float32, device=device),
        "v_scale": torch.tensor(kv_scale, dtype=torch.float32, device=device),
        "config": {"tokens": tokens, "num_q_heads": 16, "num_kv_heads": 2, "head_dim": 64,
                   "rope_theta": ROPE_THETA if rope else 0.0, "kv_scale": kv_scale},
    }


def _check_qk(state, weights, t0):
    device = weights["qkv_gate"].device
    gen = torch.Generator(device=device).manual_seed(11)
    worst = 0.0
    for tokens, kv_scale, rope in ((1, 1.0, True), (8, 1.0, False), (40, 0.015625, True), (256, 1.0, True)):
        qkv = (torch.randn((tokens, 2304), generator=gen, device=device) * 3).to(torch.bfloat16)
        d1 = _fake_data(tokens, kv_scale, rope, device, gen)
        d2 = dict(d1, k_cache=d1["k_cache"].clone(), v_cache=d1["v_cache"].clone())
        q_ref = _attn_glue_sglang(qkv, d1, state)
        q_new = _attn_glue_triton(qkv, d2, state)
        loc = d1["cache_loc"]
        errs = (_rel(q_new, q_ref),
                _rel(d2["k_cache"].view(-1, 128)[loc], d1["k_cache"].view(-1, 128)[loc]),
                _rel(d2["v_cache"].view(-1, 128)[loc], d1["v_cache"].view(-1, 128)[loc]),
                _rel(d2["k_cache"].float(), d1["k_cache"].float()))
        worst = max(worst, *errs)
        _log(f"qk T{tokens} scale{kv_scale} rope{rope}: q {errs[0]:.2e} k {errs[1]:.2e} v {errs[2]:.2e} all {errs[3]:.2e}")
    state["use_qk_triton"] = worst < 2e-2
    if not TUNE:
        return
    flush = torch.empty(512 << 20, dtype=torch.uint8, device=device)
    for tokens, rope in ((1, True), (256, False)):
        qkv = torch.randn((tokens, 2304), generator=gen, device=device).to(torch.bfloat16)
        dd = _fake_data(tokens, 1.0, rope, device, gen)
        _log(f"qk T{tokens} us: sglang {_bench_us(lambda: _attn_glue_sglang(qkv, dd, state), flush):.1f} "
             f"triton {_bench_us(lambda: _attn_glue_triton(qkv, dd, state), flush):.1f}")
    del flush


def _check_ffn(state, weights, t0):
    device = weights["qkv_gate"].device
    gen = torch.Generator(device=device).manual_seed(12)
    worst = 0.0
    for tokens in (1, 8, 9, 256):
        nf = UNPOOL_SLICE if tokens <= SLICED_UNPOOL_MAX_TOKENS else HIDDEN
        stream = torch.randn((tokens, HIDDEN), generator=gen, device=device) + 0.5
        f = torch.randn((tokens, nf), generator=gen, device=device).to(torch.bfloat16)
        state["use_ffn_triton"] = False
        h_ref, s_ref = _ffn_boundary(stream, f, tokens, state)
        state["use_ffn_triton"] = True
        h_new, s_new = _ffn_boundary(stream, f, tokens, state)
        alpha = state["ffn_alpha"]
        e_s = _rel(s_new - alpha * stream, s_ref - alpha * stream)
        e_h = _rel(h_new, h_ref)
        worst = max(worst, e_s, e_h)
        _log(f"ffn T{tokens}: update {e_s:.2e} hidden {e_h:.2e}")
    state["use_ffn_triton"] = worst < 2e-2
    if not TUNE:
        return
    flush = torch.empty(512 << 20, dtype=torch.uint8, device=device)
    for tokens in (1, 256):
        nf = UNPOOL_SLICE if tokens <= SLICED_UNPOOL_MAX_TOKENS else HIDDEN
        stream = torch.randn((tokens, HIDDEN), generator=gen, device=device)
        f = torch.randn((tokens, nf), generator=gen, device=device).to(torch.bfloat16)
        use = state["use_ffn_triton"]
        state["use_ffn_triton"] = False
        t_ref = _bench_us(lambda: _ffn_boundary(stream, f, tokens, state), flush)
        state["use_ffn_triton"] = True
        t_new = _bench_us(lambda: _ffn_boundary(stream, f, tokens, state), flush)
        state["use_ffn_triton"] = use
        _log(f"ffn T{tokens} us: sglang {t_ref:.1f} triton {t_new:.1f}")
    del flush


def _check_router(state, weights, t0):
    device = weights["qkv_gate"].device
    gen = torch.Generator(device=device).manual_seed(17)
    worst = 0.0
    for tokens in (1, 5, 8):
        x = torch.randn((tokens, HIDDEN), generator=gen, device=device)
        ref = x.double() @ state["router"].double().T
        for _ in range(2):
            out = _router_fp32(x, state)
        cub = F.linear(x, state["router"])
        e_new, e_cub = _rel(out, ref), _rel(cub, ref)
        worst = max(worst, e_new / max(e_cub, 1e-9))
        _log(f"router T{tokens}: triton {e_new:.2e} cublas {e_cub:.2e}")
    state["use_router_triton"] = worst < 4.0
    worst = 0.0
    for tokens in (9, 16, 32):
        x = torch.randn((tokens, HIDDEN), generator=gen, device=device).to(torch.bfloat16)
        ref = x.double() @ state["router"].double().T
        for _ in range(2):
            out = _router_hilo(x, state)
        cub = torch.mm(x, state["router_hi_t"], out_dtype=torch.float32)
        cub += torch.mm(x, state["router_lo_t"], out_dtype=torch.float32)
        e_new, e_cub = _rel(out, ref), _rel(cub, ref)
        worst = max(worst, e_new / max(e_cub, 1e-9))
        _log(f"router hi/lo T{tokens}: triton {e_new:.2e} cublas {e_cub:.2e}")
    state["use_router_dot"] = worst < 4.0
    if not (TUNE or ROUTER_TUNE):
        return
    flush = torch.empty(512 << 20, dtype=torch.uint8, device=device)
    for tokens in (1, 8):
        x = torch.randn((tokens, HIDDEN), generator=gen, device=device)
        res = []
        for plan in ((16, 128, 8), (8, 128, 8), (8, 128, 16), (16, 64, 16), (4, 256, 8), (8, 256, 4)):
            state["router_plan"] = plan
            res.append((_bench_us(lambda: _router_fp32(x, state), flush), plan))
        _log(f"router T{tokens} cublas {_bench_us(lambda: F.linear(x, state['router']), flush):.1f} | "
             + " ".join(f"{p}={u:.1f}" for u, p in res))
    state["router_plan"] = min(res)[1]
    del flush


def _fake_routing(tokens, device, gen, local_start):
    """Skewed top-8 of 256 per token, as fresh routing would look on the busiest GPU."""
    pop = torch.randn((N_EXPERTS,), generator=gen, device=device) * 1.3
    pop[local_start:local_start + LOCAL_EXPERTS] += 0.6
    probs = torch.softmax(pop, 0).expand(tokens, N_EXPERTS).contiguous()
    ids = torch.multinomial(probs, TOP_K, replacement=False, generator=gen).to(torch.int32)
    w = torch.rand((tokens, TOP_K), generator=gen, device=device) + 0.1
    return ids.contiguous(), (w / w.sum(-1, keepdim=True)).float().contiguous()


def _check_marlin_side(state, weights, t0):
    """Marlin with the routing prep on the side stream and the Triton pre-norm vs SGLang's order."""
    device = weights["qkv_gate"].device
    gen = torch.Generator(device=device).manual_seed(15)
    local_start = 64
    start_t = torch.tensor([local_start], dtype=torch.int32, device=device)
    worst = 0.0
    for tokens in (1, 9, 40, 256):
        x = torch.randn((tokens, D_EXPERT), generator=gen, device=device).to(torch.bfloat16)
        ids, w = _fake_routing(tokens, device, gen, local_start)
        ref = _moe_marlin(x, w, ids, {"local_start": start_t}, state)
        route = _marlin_route(ids, start_t, tokens, state)
        out = _experts_marlin_routed(_pre_expert_norm(x, state), w, route, state)
        err = _rel(out, ref)
        worst = max(worst, err)
        _log(f"marlin-side T{tokens}: err {err:.2e}")
    state["marlin_side"] = worst < 1e-2


def _tune_cuda_moe(state, weights, t0):
    """Compile and pack muse_moe_w4a16's expert kernels, check them against SGLang's Marlin path, and
    use them per token count (HARD plans, or with TUNE the faster of each plan +-PDL and Marlin)."""
    device = weights["qkv_gate"].device
    k = _Kernels()
    _log(f"moe kernels compiled in {k.compile_s:.1f}s, pdl {k.pdl is not None}")
    b13 = _pack_bank(weights["w13"], weights["w13_sf"], weights["w13_gs"], rowmap13, 512, 0)
    b2 = _pack_bank(weights["w2"], weights["w2_sf"], weights["w2_gs"], rowmap2, 256, 0)
    if b13 is None or b2 is None:
        _log("cuda moe: scales outside the fast path")
        return
    state["mw_k"] = k
    state["w13q"], state["w13s"], state["g13"] = b13
    state["w2q"], state["w2s"], state["g2"] = b2
    torch.cuda.synchronize()
    _log(f"cuda moe packed at {time.time() - t0:.1f}s")
    gen = torch.Generator(device=device).manual_seed(16)
    local_start = 96
    start_t = torch.tensor([local_start], dtype=torch.int32, device=device)
    data = {"local_start": start_t}

    def run(x, ids, w, plan):
        route = _cuda_moe_route(ids, start_t, x.shape[0], state)
        return _cuda_moe(_pre_expert_norm(x, state), w, ids, start_t, route, plan, state)

    def run_marlin(x, ids, w):
        route = _marlin_route(ids, start_t, x.shape[0], state)
        return _experts_marlin_routed(_pre_expert_norm(x, state), w, route, state)

    plans = {b: dict(p) for b, p in HARD["mw_plans"].items()}
    specs = {(1, p["g1"]) for p in plans.values()} | {(2, p["g2"]) for p in plans.values()}
    worst = 0.0
    for tokens in (1, 9, 40, 257):
        x = torch.randn((tokens, D_EXPERT), generator=gen, device=device).to(torch.bfloat16)
        ids, w = _fake_routing(tokens, device, gen, local_start)
        ref = _moe_marlin(x, w, ids, data, state)
        for plan in plans.values():
            for pdl in (False, True):
                for _ in range(2):
                    out = run(x, ids, w, dict(plan, pdl=pdl))
                worst = max(worst, _rel(out, ref))
        _log(f"cuda moe check T{tokens}: worst err vs marlin so far {worst:.2e}")
    if worst > 1.5e-2:
        _log(f"cuda moe: error {worst:.2e}, keeping Marlin")
        return
    if not TUNE:
        state["cuda_plans"].update(plans)
        for b, src in ((64, 128), (1 << 30, 256)):
            if src in plans:
                state["cuda_plans"][b] = plans[src]
        return
    flush = torch.empty(512 << 20, dtype=torch.uint8, device=device)
    for tokens, plan in plans.items():
        x = torch.randn((tokens, D_EXPERT), generator=gen, device=device).to(torch.bfloat16)
        ids, w = _fake_routing(tokens, device, gen, local_start)
        base = _bench_us(lambda: run_marlin(x, ids, w), flush)
        res = [(_bench_us(lambda: run(x, ids, w, dict(plan, pdl=pdl)), flush), pdl) for pdl in (False, True)]
        best_us, pdl = min(res)
        if best_us < base:
            state["cuda_plans"][tokens] = dict(plan, pdl=pdl)
        _log(f"cuda moe T{tokens}: marlin {base:.1f} | " + " ".join(f"pdl{int(p_)}={u:.1f}" for u, p_ in res))
    for b, src in ((64, 128), (1 << 30, 256)):
        if src in state["cuda_plans"]:
            state["cuda_plans"][b] = state["cuda_plans"][src]
    del flush


def _moe_plans_for(tokens):
    if tokens <= 32:
        return [(32, 16, 4, 4), (64, 16, 4, 3)]
    return [(64, 16, 4, 3), (64, 32, 4, 3)]


def _tune_moe(state, weights, t0):
    device = weights["qkv_gate"].device
    gen = torch.Generator(device=device).manual_seed(13)
    flush = torch.empty(512 << 20, dtype=torch.uint8, device=device)
    local_start = 64
    start_t = torch.tensor([local_start], dtype=torch.int32, device=device)
    data = {"local_start": start_t}

    def run_triton(x, ids, w, plan):
        align = _moe_align(ids, start_t, x.shape[0], plan, state)
        return _moe_triton(x, w, ids, start_t, align, plan, state)

    # Correctness first (also decides the FP4 unpack path).
    x = torch.randn((9, D_EXPERT), generator=gen, device=device).to(torch.bfloat16)
    ids, w = _fake_routing(9, device, gen, local_start)
    ref = _moe_marlin(x, w, ids, data, state)
    for asm in (True, False):
        state["fp4_asm"] = asm
        try:
            out = run_triton(x, ids, w, _moe_plans_for(9)[0])
            torch.cuda.synchronize()
            err = _rel(out, ref)
            _log(f"moe check asm={asm}: err vs marlin {err:.2e} (ref norm {float(ref.float().norm()):.2f})")
            if err < 2e-2:
                break
        except Exception as exc:  # noqa: BLE001
            _log(f"moe asm={asm} failed: {type(exc).__name__}: {str(exc)[:400]}")
    else:
        _log("moe: no working Triton path, keeping Marlin")
        return
    for tokens in (1, 8, 16, 32, 128, 256):
        x = torch.randn((tokens, D_EXPERT), generator=gen, device=device).to(torch.bfloat16)
        ids, w = _fake_routing(tokens, device, gen, local_start)
        local = ((ids.long() - local_start) % N_EXPERTS) < LOCAL_EXPERTS
        ref = _moe_marlin(x, w, ids, data, state)
        base_us = _bench_us(lambda: _moe_marlin(x, w, ids, data, state), flush)
        results = []
        for plan in _moe_plans_for(tokens):
            if time.time() - t0 > TUNE_BUDGET_S and results:
                break
            try:
                out = run_triton(x, ids, w, plan)
                err = _rel(out, ref)
                us = _bench_us(lambda: run_triton(x, ids, w, plan), flush)
                results.append((us, plan, err))
            except Exception as exc:  # noqa: BLE001
                _log(f"moe T{tokens} {plan} failed: {type(exc).__name__}: {str(exc)[:200]}")
        good = sorted(r for r in results if r[2] < 2e-2)
        msg = " ".join(f"{p}={u:.1f}/{e:.1e}" for u, p, e in sorted(results))
        _log(f"moe T{tokens} routes {int(local.sum())} experts {int(ids[local].unique().numel())}: "
             f"marlin {base_us:.1f} | {msg}")
        if good and good[0][0] < base_us:
            state["moe_plans"][tokens] = good[0][1]
        if good:  # where the time goes, best plan
            try:
                plan = good[0][1]
                align = _moe_align(ids, start_t, tokens, plan, state)
                inter = _moe_gu(x, align, plan, state)
                y = _moe_down(inter, tokens, align, plan, state)
                parts = (_bench_us(lambda: _moe_align(ids, start_t, tokens, plan, state), flush),
                         _bench_us(lambda: _moe_gu(x, align, plan, state), flush),
                         _bench_us(lambda: _moe_down(inter, tokens, align, plan, state), flush),
                         _bench_us(lambda: _moe_post(y, w, ids, start_t, tokens, state), flush))
                _log(f"moe T{tokens} parts align {parts[0]:.1f} gu {parts[1]:.1f} down {parts[2]:.1f} "
                     f"post {parts[3]:.1f}")
            except Exception as exc:  # noqa: BLE001
                _log(f"moe parts failed: {type(exc).__name__}: {str(exc)[:200]}")
    # Buckets without a timing take a neighbour's plan: 64 from 128 (else 32), above 256 from 256.
    plans = state["moe_plans"]
    if 64 not in plans:
        src = 128 if 128 in plans else 32 if 32 in plans else None
        if src is not None:
            plans[64] = plans[src]
    if 256 in plans:
        plans[1 << 30] = plans[256]
    del flush


# Scored shapes: (batch, q_len, sliding).
SCORED = [(b, q, sl) for q in (1, 8) for b in (1, 16, 32) for sl in (True, False)]
PREFETCH_OPTIONS = ()  # E03 (H100): never faster
LAYER_BUDGET_S = 270.0


def _gen_layer_data(batch, q_len, sliding, gen, device, ctx=80000, page=1, kv_scale=1.0):
    """Synthetic layer inputs shaped like the scored cases (agentic spread above batch 1)."""
    tokens = batch * q_len
    if batch == 1:
        seq, longest = torch.full((1,), ctx, dtype=torch.int64, device=device), ctx
    else:
        longest = math.ceil(ctx * 1.075)
        u = torch.rand((batch,), generator=gen, device=device)
        seq = (ctx * (1 + 0.075 * (2 * u - 1))).long().clamp(1, longest)
    pages_per = (seq + q_len + page - 1) // page
    max_pages = (longest + q_len + page - 1) // page
    total = batch * max_pages
    perm = torch.randperm(total, generator=gen, device=device).to(torch.int32)
    page_table = torch.full((batch, max_pages), -1, dtype=torch.int32, device=device)
    offsets = (torch.cumsum(pages_per, 0) - pages_per).tolist()
    for b, n in enumerate(pages_per.tolist()):
        page_table[b, :n] = perm[offsets[b]:offsets[b] + n]

    def cache():
        mag = torch.randint(0x20, 0x40, (total, page, 2, 64), generator=gen, device=device, dtype=torch.uint8)
        sign = torch.randint(0, 2, (total, page, 2, 64), generator=gen, device=device, dtype=torch.uint8) << 7
        return (mag | sign).view(FP8)

    positions = (seq[:, None] + torch.arange(q_len, device=device)).reshape(-1)
    pos = positions.view(batch, q_len)
    cache_loc = (torch.gather(page_table.long(), 1, pos // page) * page + pos % page).reshape(-1)
    cache_seqlens = (seq + q_len).to(torch.int32)
    cu_seqlens_q = torch.arange(0, tokens + 1, q_len, dtype=torch.int32, device=device)
    sched = None
    if not sliding and q_len == 1 and device != "cpu":
        from sgl_kernel.flash_attn import get_scheduler_metadata
        sched = get_scheduler_metadata(
            batch_size=batch, max_seqlen_q=1, max_seqlen_k=int(cache_seqlens.max()), num_heads=16,
            num_heads_k=2, headdim=64, cache_seqlens=cache_seqlens, qkv_dtype=FP8,
            cu_seqlens_q=cu_seqlens_q, page_size=page, causal=True, num_splits=0)
    stream = torch.randn((tokens, HIDDEN), generator=gen, device=device)
    attn_input = (stream * torch.rsqrt(stream.pow(2).mean(-1, keepdim=True) + RMS_EPS)).to(torch.bfloat16)
    return {
        "stream": stream, "attn_input": attn_input, "k_cache": cache(), "v_cache": cache(),
        "positions": positions, "cache_loc": cache_loc, "cache_seqlens": cache_seqlens,
        "cu_seqlens_q": cu_seqlens_q, "scheduler_metadata": sched,
        "k_scale": torch.tensor(kv_scale, dtype=torch.float32, device=device),
        "v_scale": torch.tensor(kv_scale, dtype=torch.float32, device=device),
        "page_table": page_table, "seq_lens": seq.to(torch.int32),
        "local_start": torch.zeros((1,), dtype=torch.int32, device=device),
        "config": {"batch": batch, "q_len": q_len, "tokens": tokens, "hidden": HIDDEN, "num_q_heads": 16,
                   "num_kv_heads": 2, "head_dim": 64, "page_size": page, "window": 2048 if sliding else 0,
                   "rope_theta": ROPE_THETA if sliding else 0.0, "qk_scale_factor": 5.4730064863875,
                   "sm_scale": 0.125, "kv_scale": kv_scale, "n_experts": N_EXPERTS, "top_k": TOP_K,
                   "local_experts": LOCAL_EXPERTS},
    }


def _bd_plans(batch, sliding):
    if sliding:
        return {1: [(8, 64, 4, 3), (16, 64, 4, 3)], 16: [(1, 64, 4, 3), (2, 64, 4, 3), (4, 64, 4, 3)],
                32: [(1, 64, 4, 3), (2, 64, 4, 3)]}[batch]
    return {1: [(32, 64, 4, 3), (64, 64, 4, 3)], 16: [(8, 64, 4, 3), (16, 64, 4, 3), (24, 64, 4, 3)],
            32: [(4, 64, 4, 3), (8, 64, 4, 3), (12, 64, 4, 3)]}[batch]


def _ref_attention(qkv, data, state):
    """FP32 gated attention from qkv and the cache (whose new rows the path under test wrote)."""
    cfg = data["config"]
    B, L, page, window = cfg["batch"], cfg["q_len"], cfg["page_size"], cfg["window"]
    T = B * L
    q = qkv[:, :1024].float().view(T, 16, 64)
    q = q * torch.rsqrt(q.pow(2).mean(-1, keepdim=True) + RMS_EPS)
    if cfg["rope_theta"]:
        cs = state["cos_sin"][data["positions"]]
        c, s_ = cs[:, None, :32], cs[:, None, 32:]
        ev, od = q[..., 0::2], q[..., 1::2]
        q = torch.stack([ev * c - od * s_, ev * s_ + od * c], -1).flatten(-2)
    kc = data["k_cache"].view(-1, 2, 64).float() * data["k_scale"]
    vc = data["v_cache"].view(-1, 2, 64).float() * data["v_scale"]
    out = torch.empty((T, 16, 64), device=qkv.device)
    scale = cfg["sm_scale"] * cfg["qk_scale_factor"]
    for b in range(B):
        seq = int(data["cache_seqlens"][b])
        lo = max(seq - L - window + 1, 0) if window else 0
        t = torch.arange(lo, seq, device=qkv.device)
        rows = data["page_table"][b].long()[t // page] * page + t % page
        K, V = kc[rows], vc[rows]
        for j in range(L):
            pos = seq - L + j
            vis = t <= pos
            if window:
                vis &= t > pos - window
            for h in range(2):
                sc = (q[b * L + j, 8 * h:8 * h + 8] @ K[:, h].T) * scale
                sc = sc.masked_fill(~vis[None, :], float("-inf"))
                out[b * L + j, 8 * h:8 * h + 8] = torch.softmax(sc, -1) @ V[:, h]
    out = out * torch.rsqrt(out.pow(2).mean(-1, keepdim=True) + RMS_EPS)
    return (out * torch.sigmoid(qkv[:, 1280:].float().view(T, 16, 64))).reshape(T, 1024)


def _check_attention(state, device, gen):
    """Each attention path vs an FP32 reference; a path passes within 2.5x FA3's own error (+1%)."""
    ok = {"bd": True, "fused": True}
    for batch, q_len, sliding, ctx, page, kv in ((3, 1, False, 3000, 64, 1.0), (4, 1, True, 5000, 1, 0.015625),
                                                 (2, 8, True, 3000, 64, 1.0), (5, 1, False, 20000, 1, 1.0),
                                                 (3, 8, False, 6000, 1, 1.0)):
        data = _gen_layer_data(batch, q_len, sliding, gen, device, ctx=ctx, page=page, kv_scale=kv)
        qkv = (torch.randn((batch * q_len, 2304), generator=gen, device=device) * 2).to(torch.bfloat16)
        outs = {"fa3": _attention_fa3(qkv, data, state)}
        ref = _ref_attention(qkv, data, state)
        if q_len == 1:
            outs["bd"] = _attn_bd(qkv, data, state, (3, 64, 4, 3))
            outs["bd-sep"] = _attn_bd(qkv, data, state, (7, 64, 4, 3, True))
        outs["fused"] = _attn_fused(qkv, data, state)
        errs = {k: _rel(v, ref) for k, v in outs.items()}
        bound = 2.5 * errs["fa3"] + 1e-2
        for k in ("bd", "bd-sep", "fused"):
            if k in errs:
                ok[k.split("-")[0]] &= errs[k] <= bound
        _log(f"attn check B{batch} L{q_len} {'sliding' if sliding else 'full'} page{page} kv{kv}: "
             + " ".join(f"{k} {e:.1e}" for k, e in errs.items()))
    return ok


def _tune_layer(state, weights, t0):
    """Whole-layer CUDA-graph timings per scored shape: attention path, then L2 prefetch amount."""
    device = weights["qkv_gate"].device
    gen = torch.Generator(device=device).manual_seed(14)
    try:
        ok = _check_attention(state, device, gen)
    except Exception as exc:  # noqa: BLE001
        ok = {"bd": False, "fused": False}
        _log(f"attention check failed: {type(exc).__name__}: {str(exc)[:300]}")
    state["use_attn_fused"] = ok["fused"]
    if not TUNE:
        for key, mode in HARD["attn_mode"].items():
            if mode[0] == "fa3" or ok.get(mode[0]):
                state["attn_mode"][key] = mode
        state["prefetch"].update(HARD["prefetch"])
        _log(f"ATTN {state['attn_mode']} PREFETCH {state['prefetch']}")
        return
    flush = torch.empty(512 << 20, dtype=torch.uint8, device=device)
    for batch, q_len, sliding in SCORED:
        if time.time() - t0 > LAYER_BUDGET_S:
            _log("layer harness: out of time")
            break
        data = _gen_layer_data(batch, q_len, sliding, gen, device)
        key_a, key_p = (batch, q_len, sliding), (batch * q_len, sliding)
        modes = [("fa3", None)]
        if ok["fused"]:
            modes.append(("fused", ATTN_PLANS.get(key_a)))
        if ok["bd"] and q_len == 1:
            modes += [("bd", p) for p in _bd_plans(batch, sliding)]
        res = []
        state["prefetch"][key_p] = None
        for mode in modes:
            state["attn_mode"][key_a] = mode
            try:
                res.append((_bench_us(lambda: kernel_fn(data, state), flush, reps=15), mode, None))
            except Exception as exc:  # noqa: BLE001
                _log(f"layer {key_a} {mode} failed: {type(exc).__name__}: {str(exc)[:200]}")
        best = min(res, key=lambda r: r[0])
        state["attn_mode"][key_a] = best[1]
        for pf in PREFETCH_OPTIONS:
            state["prefetch"][key_p] = pf
            res.append((_bench_us(lambda: kernel_fn(data, state), flush, reps=15), best[1], pf))
        best_pf = min(res, key=lambda r: r[0])
        state["prefetch"][key_p] = best_pf[2] if best_pf[0] < 0.98 * best[0] else None
        _log(f"layer B{batch} L{q_len} {'sliding' if sliding else 'full'}: "
             + " ".join(f"{m[0]}{'' if m[1] is None else m[1][0]}/{'-' if p is None else p >> 20}={u:.1f}"
                        for u, m, p in res))
        del data
        torch.cuda.empty_cache()
    _log(f"ATTN {state['attn_mode']} PREFETCH {state['prefetch']}")
    torch.cuda.synchronize()
    del flush
