# okc: problem=muse_prefill_layer
"""Muse prefill layer: SGLang's layer (baseline.py) with the routed experts optionally run by a
Triton grouped GEMM that dequantizes NVFP4 in-kernel (wgmma on BF16), instead of Marlin.

B00: kernel_fn is SGLang's; prepare() prints the environment and benchmarks the Triton MoE
against Marlin on the judge GPU (untimed)."""

from typing import TypedDict

import statistics
import time
import types

import numpy as np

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
    q_len: int            # L: 1 for decode, 8 for a verify block (causal inside it); 200-16384 on muse_prefill_layer
    tokens: int           # T = B * L, request-major
    hidden: int           # 8192
    num_q_heads: int      # 16 per GPU under TP8
    num_kv_heads: int     # 2
    head_dim: int         # 64
    page_size: int        # 1 in the scored cases (as SGLang serves Muse on H200), 64 in some tests
    window: int           # 2048 on sliding-window layers (a token and the 2,047 before it); 0 = all
    rope_theta: float     # 500000 on sliding-window layers (interleaved RoPE); 0 = no RoPE
    qk_scale_factor: float
    sm_scale: float       # 1/8
    kv_scale: float       # the cache scales' value: 1 in the scored cases (SGLang leaves them unset)
    n_experts: int        # 256
    top_k: int            # 8
    local_experts: int    # 32: this GPU computes experts local_start .. local_start + 31


class Inputs(TypedDict):
    stream: torch.Tensor      # float32 [T, 8192], the residual stream
    attn_input: torch.Tensor  # bfloat16 [T, 8192], the normalized stream (the previous layer's boundary wrote it)
    k_cache: torch.Tensor     # float8_e4m3fn [pages, page_size, 2, 64], written in place
    v_cache: torch.Tensor     # float8_e4m3fn [pages, page_size, 2, 64], written in place
    positions: torch.Tensor   # int64 [T], each new token's position
    cache_loc: torch.Tensor   # int64 [T], each new token's flat cache row
    cache_seqlens: torch.Tensor  # int32 [B], seq_lens + L
    cu_seqlens_q: torch.Tensor   # int32 [B+1], 0, L, 2L, ...
    scheduler_metadata: torch.Tensor | None  # int32, FA3's tile schedule on full-attention decode steps
    k_scale: torch.Tensor     # float32 [], key = e4m3 * k_scale
    v_scale: torch.Tensor     # float32 []
    page_table: torch.Tensor  # int32 [B, max_pages], physical page of each logical page (-1 unused)
    seq_lens: torch.Tensor    # int32 [B], cached tokens per request; the block starts at this position
    local_start: torch.Tensor # int32 [1], this GPU's first expert (a multiple of 32; its weights are w13[0], ...)
    config: Config


HIDDEN = 8192
RMS_EPS = 1e-5
POST_NORM_EPS = 1e-8
FP8 = torch.float8_e4m3fn
N_EXPERTS = 256
TOP_K = 8
LOCAL_EXPERTS = 32
D_EXPERT = 4096
# MuseSpark1xRouter switches to the split BF16 GEMMs above this many tokens.
ROUTER_FP32_MAX_TOKENS = 8
# Up to this many tokens the unpooler runs on this GPU's slice and is all-gathered.
SLICED_UNPOOL_MAX_TOKENS = 8
UNPOOL_SLICE = HIDDEN // 8
# MuseSpark1xFp4Experts' candidates, smallest first.
BLOCK_SIZE_M_CANDIDATES = (8, 16, 32, 48, 64)
ROPE_POSITIONS = 1 << 21
ROPE_THETA = 500_000.0


def _gemm(x, w):
    return _bf16_gemm_dispatch_impl(x, w, None)


def _param(w):
    return nn.Parameter(w.contiguous(), requires_grad=False)


def _norm(cls, w, size, eps, **kw):
    """A Muse norm module holding w (applied as 1 + w), as the checkpoint loads it."""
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


def _marlin_bank(weights):
    """The local experts in Marlin's layout, via SGLang's own loader step."""
    device = weights["w13"].device
    layer = types.SimpleNamespace(
        quant_config=types.SimpleNamespace(group_size=16),
        moe_runner_config=types.SimpleNamespace(is_gated=True),
        intermediate_size_per_partition=weights["w13"].shape[1] // 2,
        params_dtype=torch.bfloat16,
        w13_weight=weights["w13"].contiguous(),
        w2_weight=weights["w2"].contiguous(),
        w13_weight_scale=weights["w13_sf"].contiguous(),
        w2_weight_scale=weights["w2_sf"].contiguous(),
        w13_weight_scale_2=weights["w13_gs"].contiguous(),
        w2_weight_scale_2=weights["w2_gs"].contiguous(),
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


def prepare(weights):
    device = weights["qkv_gate"].device
    router = weights["router"]
    hi = router.to(torch.bfloat16)
    lo = (router - hi.float()).to(torch.bfloat16)
    # [2^21, 64] float32 cos | sin, as SGLang's RotaryEmbedding builds it.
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
    state = {
        "dense": {name: weights[name].contiguous() for name in ("qkv_gate", "o", "pooler", "unpooler")},
        "router": router.contiguous(),
        "router_hi_t": hi.t().contiguous(),
        "router_lo_t": lo.t().contiguous(),
        "routing": FusedMuseSparkRouting(expert_bias=weights["router_bias"].float().contiguous(), route_scale=1.0,
                                         router_output_multiplier=0.1767766952966369,
                                         router_score_division_eps=1e-15),
        "cos_sin": torch.cat((freqs.cos(), freqs.sin()), dim=-1),
        "qk_norm": FusedQKNorm(head_dim=64, num_q_heads=16, num_kv_heads=2, eps=RMS_EPS),
        "o_norm_gate": FusedRMSNormGate(MuseSpark1xRMSNorm(64, eps=RMS_EPS, has_weight=False), True, 64),
        "attn_boundary": FusedPostNormResidualPreNorm(post_attn, _residual(weights["attn_residual_gate"]), pre_ffn),
        "ffn_boundary": FusedPostNormResidualPreNorm(post_ffn, _residual(weights["ffn_residual_gate"]), next_pre_attn),
        "pre_expert_norm": _norm(MuseSpark1xRMSNorm, weights["pre_expert_norm"], D_EXPERT, RMS_EPS),
        # MuseSpark1xFp4Experts binds the post-expert norm's effective (1 + w) weight.
        "post_expert_w": post_expert._get_effective_weight().detach().to(torch.bfloat16),
        "bank": _marlin_bank(weights),
        "side_stream": torch.cuda.Stream(device),
        "_modules": (pre_ffn, next_pre_attn, post_attn, post_ffn, post_expert),
    }
    del freqs
    state["tbank"] = _triton_bank(weights)
    torch.cuda.synchronize()
    global _BENCHED
    if BENCH and not _BENCHED:
        _BENCHED = True
        try:
            _env_report()
        except Exception as exc:  # noqa: BLE001
            print(f"OKC| env report failed: {type(exc).__name__}: {str(exc)[:200]}", flush=True)
        try:
            _moe_bench(state, weights)
        except Exception as exc:  # noqa: BLE001
            print(f"OKC| moe bench failed: {type(exc).__name__}: {str(exc)[:400]}", flush=True)
        torch.cuda.synchronize()
    state["moe_route"] = dict(MOE_ROUTE)
    state["cu"] = None
    if any(r is not None and r[0] in ("cu", "hybrid") for r in MOE_ROUTE.values()):
        state["cu"] = _cu_prepare(weights)
        if state["cu"] is None:  # no CuPy or scales outside the fast path: SGLang's Marlin path
            state["moe_route"] = {b: (None if r is not None and r[0] == "cu" else ("dg",) if r is not None and
                                      r[0] == "hybrid" else r) for b, r in MOE_ROUTE.items()}
    state["dq_stream"] = torch.cuda.Stream(device)
    return state


def _experts(x, topk_weights, topk_ids, state, block_size=None):
    """MuseSpark1xFp4Experts._marlin_expert_outputs and its post-expert-norm finalize."""
    bank = state["bank"]
    num_tokens, size_k = x.shape
    size_n = bank["size_n"]
    gemm1_n = 2 * size_n
    local_ids = bank["expert_map"][topk_ids].contiguous()
    topk_weights = topk_weights.to(torch.float32).contiguous()
    for block_size_m in BLOCK_SIZE_M_CANDIDATES:
        if num_tokens * TOP_K / LOCAL_EXPERTS / block_size_m < 0.9:
            break
    if block_size is not None:
        block_size_m = block_size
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


# ---------------------------------------------------------------- Triton NVFP4 grouped MoE
#
# Routes are sorted by local expert (torch.sort on a key that sends other GPUs' routes to a
# 33rd bucket); a persistent kernel walks (expert, block of BM routes, block of BN outputs)
# tiles, gathers the routes' activation rows, dequantizes the NVFP4 weight tile in registers
# and runs BF16 tensor-core dots (wgmma) with FP32 accumulation; the per-expert FP32 global
# scale is applied in the epilogue. GEMM1 fuses SiLU(gate) * up; GEMM2 scatters each route's
# row to its (token, slot) row, and SGLang's post-expert-norm weighted sum finishes as in the
# baseline.
#
# Dequantization (v3): the weights are repacked losslessly (the same E2M1 codes, moved between
# nibbles) so that one 32-bit word holds 8 codes; inline PTX (one instance per int32 word, so
# independent of Triton's register layout) turns them into four bf16x2 registers with
# and/shift/or (Marlin's trick: sign to bit 15, exponent and mantissa to bits 8-6: the E2M1
# value times 2^-126, BF16-subnormal for the 0.5 code), then one mul.rn.bf16x2 by the E4M3
# block scales times 2^119 (exact in BF16): the weights times 2^-7. Each bf16x2 half covers a
# contiguous 16-element K chunk (one scale group), so a 128-element K block is 8 K=16 dots;
# the epilogue multiplies by 2^7 * global scale. v1 (B00's tensor-op dequant, ~12 instr/elem)
# stays as the bench's GEMM-level reference.


BENCH = False        # dev: benchmark and tune the Triton MoE against Marlin in prepare() and print
_BENCHED = False
PK = 128             # K elements per nibble-packing block
EMU = False          # emulate the dequant PTX with tensor ops (for the CPU interpreter)
MOE_PLAN = {}        # T bucket -> (cfg1, cfg2); filled by prepare()'s tuning (empty: Marlin)
# Hardcoded per token bucket (< 1500, < 8000, more): None = Marlin, ("fused", cfg1, cfg2) = the v4
# fused GEMMs, ("dg",) = dequantize (on a side stream from the start of the layer) + grouped GEMMs.
MOE_ROUTE = {0: ("cu", (6, 2, 8, 1), (6, 2, 8, 1)), 1: ("hybrid", (6, 2, 8, 1), 512), 2: ("hybrid", (6, 2, 8, 1), 256)}


def _t_bucket(tokens):
    return 0 if tokens < 1500 else 1 if tokens < 8000 else 2


def _repack_v1(packed):
    """B00's layout: within each PK-element block, byte j holds element j (low nibble) and
    element j + PK/2 (high nibble)."""
    codes = torch.stack((packed & 0x0F, packed >> 4), dim=-1).flatten(-2)
    codes = codes.view(*codes.shape[:-1], -1, PK)
    return (codes[..., : PK // 2] | (codes[..., PK // 2:] << 4)).reshape(packed.shape).contiguous()


def _repack_v3(packed):
    """v3's layout (the same E2M1 codes, moved between nibbles). With C[q][w] = element 16q + w
    of a PK-element block, 32-bit word w (bytes 4w .. 4w+3, little-endian) holds nibbles
    n0..n7 = C6, C4, C2, C0, C7, C5, C3, C1 at w, so that the PTX's shifts by 4r bits pair
    (n[3-r], n[7-r]) = (element 32r + w, element 32r + 16 + w): each output half is a
    contiguous 16-element K chunk, i.e. exactly one NVFP4 scale group."""
    codes = torch.stack((packed & 0x0F, packed >> 4), dim=-1).flatten(-2)
    c = codes.view(*codes.shape[:-1], -1, 8, 16)
    b0 = c[..., 6, :] | (c[..., 4, :] << 4)
    b1 = c[..., 2, :] | (c[..., 0, :] << 4)
    b2 = c[..., 7, :] | (c[..., 5, :] << 4)
    b3 = c[..., 3, :] | (c[..., 1, :] << 4)
    return torch.stack((b0, b1, b2, b3), dim=-1).reshape(packed.shape).contiguous()


def _triton_bank(weights, versions=(4,)):
    dev = weights["w13"].device
    bank = {
        "w13_sf": weights["w13_sf"].contiguous(), "w13_gs": weights["w13_gs"].float().contiguous(),
        "w2_sf": weights["w2_sf"].contiguous(), "w2_gs": weights["w2_gs"].float().contiguous(),
        "ar33": torch.arange(LOCAL_EXPERTS + 1, dtype=torch.int32, device=dev),
        "sms": torch.cuda.get_device_properties(dev).multi_processor_count if dev.type == "cuda" else 4,
    }
    for v in versions:
        repack = {1: _repack_v1, 3: _repack_v3, 4: _repack_v4}[v]
        for name in ("w13", "w2"):
            out = torch.empty_like(weights[name])
            for e in range(LOCAL_EXPERTS):
                out[e] = repack(weights[name][e])
            bank[f"{name}_v{v}"] = out
    return bank


# ---- v1 (B00): tensor-op dequant, validated on the judge; the bench's GEMM-level reference.

@triton.jit
def _dq_v1(nib, s, BN: tl.constexpr, HB: tl.constexpr):
    """E2M1 codes (int32 [BN, HB], 0-15) and FP32 block scales x 64 ([BN, HB // 16]) -> BF16."""
    code = ((nib & 8) << 4) | ((nib & 7) << 2)
    v = code.to(tl.uint8).to(tl.float8e4nv, bitcast=True).to(tl.float32)
    sb = tl.reshape(tl.broadcast_to(s[:, :, None], (BN, HB // 16, 16)), (BN, HB))
    return (v * sb).to(tl.bfloat16)


@triton.jit
def _moe_v1_kernel(a_ptr, w_ptr, sf_ptr, gs_ptr, order_ptr, off_ptr, out_ptr,
                   K: tl.constexpr, N: tl.constexpr, W_ROWS: tl.constexpr, GATED: tl.constexpr,
                   TOPK: tl.constexpr, NUM_E: tl.constexpr, PK: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
                   NUM_PROGS: tl.constexpr):
    pid = tl.program_id(0)
    eidx = tl.arange(0, NUM_E)
    starts = tl.load(off_ptr + eidx)
    ends = tl.load(off_ptr + eidx + 1)
    nblk = (ends - starts + BM - 1) // BM
    cum = tl.cumsum(nblk, 0)
    total = tl.sum(nblk, 0) * (N // BN)
    offs_m = tl.arange(0, BM)
    offs_n = tl.arange(0, BN)
    offs_h = tl.arange(0, PK // 2)
    offs_g = tl.arange(0, PK // 32)
    for t in range(pid, total, NUM_PROGS):
        mb = t // (N // BN)
        nt = t % (N // BN)
        e = tl.sum((cum <= mb).to(tl.int32), 0)
        sel = eidx == e
        blk0 = tl.sum(tl.where(sel, cum - nblk, 0), 0)
        start = tl.sum(tl.where(sel, starts, 0), 0)
        end = tl.sum(tl.where(sel, ends, 0), 0)
        rows = start + (mb - blk0) * BM + offs_m
        rmask = rows < end
        route = tl.load(order_ptr + rows, mask=rmask, other=0)
        if GATED:
            a_rows = route // TOPK
        else:
            a_rows = rows
        a_ptrs = a_ptr + a_rows.to(tl.int64)[:, None] * K + offs_h[None, :]
        n_rows = nt * BN + offs_n
        w_ptrs = w_ptr + e.to(tl.int64) * (W_ROWS * (K // 2)) + n_rows[:, None] * (K // 2) + offs_h[None, :]
        s_ptrs = sf_ptr + e.to(tl.int64) * (W_ROWS * (K // 16)) + n_rows[:, None] * (K // 16) + offs_g[None, :]
        acc = tl.zeros((BN, BM), dtype=tl.float32)
        acc2 = tl.zeros((BN, BM), dtype=tl.float32)
        for kb in range(0, K // PK):
            a_lo = tl.load(a_ptrs, mask=rmask[:, None], other=0.0)
            a_hi = tl.load(a_ptrs + PK // 2, mask=rmask[:, None], other=0.0)
            wb = tl.load(w_ptrs).to(tl.int32)
            w_lo = _dq_v1(wb & 15, tl.load(s_ptrs).to(tl.float32) * 64.0, BN, PK // 2)
            w_hi = _dq_v1((wb >> 4) & 15, tl.load(s_ptrs + PK // 32).to(tl.float32) * 64.0, BN, PK // 2)
            acc = tl.dot(w_lo, tl.trans(a_lo), acc)
            acc = tl.dot(w_hi, tl.trans(a_hi), acc)
            if GATED:
                ub = tl.load(w_ptrs + N * (K // 2)).to(tl.int32)
                u_lo = _dq_v1(ub & 15, tl.load(s_ptrs + N * (K // 16)).to(tl.float32) * 64.0, BN, PK // 2)
                u_hi = _dq_v1((ub >> 4) & 15, tl.load(s_ptrs + N * (K // 16) + PK // 32).to(tl.float32) * 64.0,
                              BN, PK // 2)
                acc2 = tl.dot(u_lo, tl.trans(a_lo), acc2)
                acc2 = tl.dot(u_hi, tl.trans(a_hi), acc2)
            a_ptrs += PK
            w_ptrs += PK // 2
            s_ptrs += PK // 16
        gs = tl.load(gs_ptr + e)
        if GATED:
            g = (acc * gs).to(tl.bfloat16).to(tl.float32)
            u = (acc2 * gs).to(tl.bfloat16).to(tl.float32)
            res = g / (1.0 + tl.exp(-g)) * u
            o_rows = rows
        else:
            res = acc * gs
            o_rows = route
        o_ptrs = out_ptr + o_rows.to(tl.int64)[None, :] * N + n_rows[:, None]
        tl.store(o_ptrs, res.to(tl.bfloat16), mask=rmask[None, :])


# ---- v3: packed PTX dequant on int32 words (pack=1: no dependence on Triton's register layout).

@triton.jit
def _e2m1_pair(q):
    """The nibbles at bits 12-15 and 28-31 of q as a bf16x2 (value x 2^-126): sign kept,
    exponent and mantissa moved to bits 8-6 of each half."""
    return (q & -2147450880) | ((q >> 6) & 29360576)


@triton.jit
def _bf16x2_mul_emu(a, b):
    """mul.rn.bf16x2 emulated in FP32 (exact for these operands)."""
    plo = ((a << 16).to(tl.float32, bitcast=True) * (b << 16).to(tl.float32, bitcast=True)).to(tl.int32, bitcast=True)
    phi = ((a & -65536).to(tl.float32, bitcast=True) * (b & -65536).to(tl.float32, bitcast=True)).to(
        tl.int32, bitcast=True)
    return ((plo >> 16) & 65535) | (phi & -65536)


@triton.jit
def _dq_v3(q, s0, s1, s2, s3, EMU: tl.constexpr):
    """q int32 words (v3 layout), s_r int32 bf16x2 scale pairs (groups 2r, 2r+1, x 2^119), all the
    same shape -> four int32 bf16x2 tensors; output r holds (element 32r + w, element 32r + 16 + w)
    times 2^-7."""
    if EMU:
        o0 = _bf16x2_mul_emu(_e2m1_pair(q), s0)
        o1 = _bf16x2_mul_emu(_e2m1_pair(q << 4), s1)
        o2 = _bf16x2_mul_emu(_e2m1_pair(q << 8), s2)
        o3 = _bf16x2_mul_emu(_e2m1_pair(q << 12), s3)
    else:
        o0, o1, o2, o3 = tl.inline_asm_elementwise(
            asm="""
            {
            .reg .b32 q, t, u;
            mov.b32 q, $4;
            and.b32 t, q, 0x80008000;
            shr.b32 u, q, 6;
            and.b32 u, u, 0x01C001C0;
            or.b32 t, t, u;
            mul.rn.bf16x2 $0, t, $5;
            shl.b32 q, q, 4;
            and.b32 t, q, 0x80008000;
            shr.b32 u, q, 6;
            and.b32 u, u, 0x01C001C0;
            or.b32 t, t, u;
            mul.rn.bf16x2 $1, t, $6;
            shl.b32 q, q, 4;
            and.b32 t, q, 0x80008000;
            shr.b32 u, q, 6;
            and.b32 u, u, 0x01C001C0;
            or.b32 t, t, u;
            mul.rn.bf16x2 $2, t, $7;
            shl.b32 q, q, 4;
            and.b32 t, q, 0x80008000;
            shr.b32 u, q, 6;
            and.b32 u, u, 0x01C001C0;
            or.b32 t, t, u;
            mul.rn.bf16x2 $3, t, $8;
            }
            """,
            constraints="=r,=r,=r,=r,r,r,r,r,r",
            args=[q, s0, s1, s2, s3],
            dtype=(tl.int32, tl.int32, tl.int32, tl.int32),
            is_pure=True,
            pack=1,
        )
    return o0, o1, o2, o3


@triton.jit
def _lo16(o):
    return o.to(tl.int16).to(tl.bfloat16, bitcast=True)


@triton.jit
def _hi16(o):
    return (o >> 16).to(tl.int16).to(tl.bfloat16, bitcast=True)


@triton.jit
def _scale_pairs(sp, BN: tl.constexpr):
    """The 8 E4M3 block scales of a 128-element K block ([BN] row pointers) -> 4 int32 bf16x2
    pairs (scale x 2^119; groups 2r and 2r+1), each [BN, 1]."""
    sc = tl.load(sp[:, None] + tl.arange(0, 8)[None, :])
    bits = (sc.to(tl.float32) * 6.646139978924579e+35).to(tl.bfloat16).to(tl.int16, bitcast=True).to(tl.int32) & 65535
    ev, od = tl.split(tl.reshape(bits, (BN, 4, 2)))
    pr = ev | (od << 16)
    a, b = tl.split(tl.reshape(pr, (BN, 2, 2)))
    p0, p2 = tl.split(a)
    p1, p3 = tl.split(b)
    return p0[:, None], p1[:, None], p2[:, None], p3[:, None]


@triton.jit
def _dot_acc(acc, w, x, SWAP: tl.constexpr):
    if SWAP:
        return tl.dot(w, tl.trans(x), acc)
    else:
        return tl.dot(x, tl.trans(w), acc)


@triton.jit
def _block_dots(acc, q, sp, x0, x1, x2, x3, x4, x5, x6, x7, BN: tl.constexpr, SWAP: tl.constexpr,
                EMU: tl.constexpr):
    p0, p1, p2, p3 = _scale_pairs(sp, BN)
    o0, o1, o2, o3 = _dq_v3(q, tl.broadcast_to(p0, q.shape), tl.broadcast_to(p1, q.shape),
                            tl.broadcast_to(p2, q.shape), tl.broadcast_to(p3, q.shape), EMU)
    acc = _dot_acc(acc, _lo16(o0), x0, SWAP)
    acc = _dot_acc(acc, _hi16(o0), x1, SWAP)
    acc = _dot_acc(acc, _lo16(o1), x2, SWAP)
    acc = _dot_acc(acc, _hi16(o1), x3, SWAP)
    acc = _dot_acc(acc, _lo16(o2), x4, SWAP)
    acc = _dot_acc(acc, _hi16(o2), x5, SWAP)
    acc = _dot_acc(acc, _lo16(o3), x6, SWAP)
    acc = _dot_acc(acc, _hi16(o3), x7, SWAP)
    return acc


@triton.jit
def _moe_v3_kernel(a_ptr, w_ptr, sf_ptr, gs_ptr, order_ptr, off_ptr, out_ptr,
                   K: tl.constexpr, N: tl.constexpr, W_ROWS: tl.constexpr, GATED: tl.constexpr,
                   SWAP: tl.constexpr, PREFETCH: tl.constexpr, EMU: tl.constexpr, TOPK: tl.constexpr,
                   NUM_E: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, NUM_PROGS: tl.constexpr):
    """GATED (GEMM1): out[p] = silu(x[tok] @ Wg^T) * (x[tok] @ Wu^T) at sorted position p.
    Else (GEMM2): out[route] = a[p] @ W^T. w_ptr: int32 words [NUM_E, W_ROWS, K // 8] (v3)."""
    pid = tl.program_id(0)
    eidx = tl.arange(0, NUM_E)
    starts = tl.load(off_ptr + eidx)
    ends = tl.load(off_ptr + eidx + 1)
    nblk = (ends - starts + BM - 1) // BM
    cum = tl.cumsum(nblk, 0)
    total = tl.sum(nblk, 0) * (N // BN)
    offs_m = tl.arange(0, BM)
    offs_n = tl.arange(0, BN)
    offs_16 = tl.arange(0, 16)
    for t in range(pid, total, NUM_PROGS):
        mb = t // (N // BN)
        nt = t % (N // BN)
        e = tl.sum((cum <= mb).to(tl.int32), 0)
        sel = eidx == e
        blk0 = tl.sum(tl.where(sel, cum - nblk, 0), 0)
        start = tl.sum(tl.where(sel, starts, 0), 0)
        end = tl.sum(tl.where(sel, ends, 0), 0)
        rows = start + (mb - blk0) * BM + offs_m
        rmask = rows < end
        route = tl.load(order_ptr + rows, mask=rmask, other=0)
        if GATED:
            a_rows = route // TOPK
        else:
            a_rows = rows
        a_ptrs = a_ptr + a_rows.to(tl.int64)[:, None] * K + offs_16[None, :]
        n_rows = nt * BN + offs_n
        w_ptrs = w_ptr + e.to(tl.int64) * (W_ROWS * (K // 8)) + n_rows[:, None] * (K // 8) + offs_16[None, :]
        s_ptrs = sf_ptr + e.to(tl.int64) * (W_ROWS * (K // 16)) + n_rows * (K // 16)
        if SWAP:
            acc = tl.zeros((BN, BM), dtype=tl.float32)
            acc2 = tl.zeros((BN, BM), dtype=tl.float32)
        else:
            acc = tl.zeros((BM, BN), dtype=tl.float32)
            acc2 = tl.zeros((BM, BN), dtype=tl.float32)
        if PREFETCH:
            qg_next = tl.load(w_ptrs)
            if GATED:
                qu_next = tl.load(w_ptrs + N * (K // 8))
        for kb in range(0, K // 128):
            if PREFETCH:
                qg = qg_next
                nxt = ((kb + 1) % (K // 128)) * 16
                qg_next = tl.load(w_ptrs + nxt)
                if GATED:
                    qu = qu_next
                    qu_next = tl.load(w_ptrs + N * (K // 8) + nxt)
            else:
                qg = tl.load(w_ptrs + kb * 16)
                if GATED:
                    qu = tl.load(w_ptrs + N * (K // 8) + kb * 16)
            xb = a_ptrs + kb * 128
            xm = rmask[:, None]
            x0 = tl.load(xb, mask=xm, other=0.0)
            x1 = tl.load(xb + 16, mask=xm, other=0.0)
            x2 = tl.load(xb + 32, mask=xm, other=0.0)
            x3 = tl.load(xb + 48, mask=xm, other=0.0)
            x4 = tl.load(xb + 64, mask=xm, other=0.0)
            x5 = tl.load(xb + 80, mask=xm, other=0.0)
            x6 = tl.load(xb + 96, mask=xm, other=0.0)
            x7 = tl.load(xb + 112, mask=xm, other=0.0)
            acc = _block_dots(acc, qg, s_ptrs + kb * 8, x0, x1, x2, x3, x4, x5, x6, x7, BN, SWAP, EMU)
            if GATED:
                acc2 = _block_dots(acc2, qu, s_ptrs + N * (K // 16) + kb * 8, x0, x1, x2, x3, x4, x5, x6, x7,
                                   BN, SWAP, EMU)
        gs = tl.load(gs_ptr + e) * 128.0
        if GATED:
            # As SGLang: the GEMM writes BF16 gate and up, silu_and_mul runs in FP32.
            g = (acc * gs).to(tl.bfloat16).to(tl.float32)
            u = (acc2 * gs).to(tl.bfloat16).to(tl.float32)
            res = g / (1.0 + tl.exp(-g)) * u
            o_rows = rows
        else:
            res = acc * gs
            o_rows = route
        if SWAP:
            o_ptrs = out_ptr + o_rows.to(tl.int64)[None, :] * N + n_rows[:, None]
            tl.store(o_ptrs, res.to(tl.bfloat16), mask=rmask[None, :])
        else:
            o_ptrs = out_ptr + o_rows.to(tl.int64)[:, None] * N + n_rows[None, :]
            tl.store(o_ptrs, res.to(tl.bfloat16), mask=rmask[:, None])


def _moe_gemm(a, tb, which, order, off, out, cfg):
    """which: "w13" (GEMM1, gated) or "w2". cfg: (swap, BM, BN, warps, stages, programs per SM,
    version, prefetch)."""
    swap, bm, bn, nw, ns, mult, ver, pf = cfg
    ws = mult >= 10
    mult = mult % 10
    nprog = tb["sms"] * mult
    w = tb[f"{which}_v{ver}"]
    common = dict(K=D_EXPERT, N=D_EXPERT, W_ROWS=w.shape[1], GATED=which == "w13", TOPK=TOP_K,
                  NUM_E=LOCAL_EXPERTS, BM=bm, BN=bn, NUM_PROGS=nprog, num_warps=nw, num_stages=ns)
    if ver == 1:
        return _moe_v1_kernel[(nprog,)](a, w, tb[f"{which}_sf"], tb[f"{which}_gs"], order, off, out, PK=PK, **common)
    if ver == 4:
        return _moe_v4_kernel[(nprog,)](a, w.view(torch.int32), tb[f"{which}_sf"], tb[f"{which}_gs"], order, off, out,
                                        SWAP=swap, KB=pf, EMU=EMU, WS=ws, **common)
    return _moe_v3_kernel[(nprog,)](a, w.view(torch.int32), tb[f"{which}_sf"], tb[f"{which}_gs"], order, off, out,
                                    SWAP=swap, PREFETCH=bool(pf), EMU=EMU, **common)


def _repack_v4(packed):
    """v4's layout: each 32-bit word keeps its own 8 codes (elements 8w .. 8w+7), with the
    nibbles permuted to c3, c1, c2, c0, c7, c5, c6, c4 (n0 first) so that the PTX outputs, split
    into bf16 halves and joined (see _dq_tile), come out in K order. Lossless."""
    codes = torch.stack((packed & 0x0F, packed >> 4), dim=-1).flatten(-2)
    c = codes.view(*codes.shape[:-1], -1, 8)
    b0 = c[..., 3] | (c[..., 1] << 4)
    b1 = c[..., 2] | (c[..., 0] << 4)
    b2 = c[..., 7] | (c[..., 5] << 4)
    b3 = c[..., 6] | (c[..., 4] << 4)
    return torch.stack((b0, b1, b2, b3), dim=-1).reshape(packed.shape).contiguous()


@triton.jit
def _dq_tile(q, sp, BN: tl.constexpr, NW: tl.constexpr, EMU: tl.constexpr):
    """q int32 [BN, NW]: NW words (v4 layout) = 8 * NW consecutive K elements of BN rows; sp [BN]:
    pointers to each row's NW // 2 E4M3 block scales for them -> BF16 [BN, 8 * NW] in K order,
    the weights times 2^-7 (exact)."""
    sc = tl.load(sp[:, None] + tl.arange(0, NW // 2)[None, :])
    bits = (sc.to(tl.float32) * 6.646139978924579e+35).to(tl.bfloat16).to(tl.int16, bitcast=True).to(tl.int32) & 65535
    pair = bits | (bits << 16)
    s = tl.reshape(tl.broadcast_to(pair[:, :, None], (BN, NW // 2, 2)), (BN, NW))
    o0, o1, o2, o3 = _dq_v3(q, s, s, s, s, EMU)
    p0 = tl.reshape(tl.join(_lo16(o0), _hi16(o0)), (BN, 2 * NW))
    p1 = tl.reshape(tl.join(_lo16(o1), _hi16(o1)), (BN, 2 * NW))
    p2 = tl.reshape(tl.join(_lo16(o2), _hi16(o2)), (BN, 2 * NW))
    p3 = tl.reshape(tl.join(_lo16(o3), _hi16(o3)), (BN, 2 * NW))
    return tl.reshape(tl.join(tl.join(p0, p1), tl.join(p2, p3)), (BN, 8 * NW))


@triton.jit
def _moe_v4_kernel(a_ptr, w_ptr, sf_ptr, gs_ptr, order_ptr, off_ptr, out_ptr,
                   K: tl.constexpr, N: tl.constexpr, W_ROWS: tl.constexpr, GATED: tl.constexpr,
                   SWAP: tl.constexpr, KB: tl.constexpr, EMU: tl.constexpr, TOPK: tl.constexpr,
                   NUM_E: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, NUM_PROGS: tl.constexpr,
                   WS: tl.constexpr = False):
    """GATED (GEMM1): out[p] = silu(x[tok] @ Wg^T) * (x[tok] @ Wu^T) at sorted position p.
    Else (GEMM2): out[route] = a[p] @ W^T. w_ptr: int32 words [NUM_E, W_ROWS, K // 8] (v4)."""
    NW: tl.constexpr = KB // 8
    pid = tl.program_id(0)
    eidx = tl.arange(0, NUM_E)
    starts = tl.load(off_ptr + eidx)
    ends = tl.load(off_ptr + eidx + 1)
    nblk = (ends - starts + BM - 1) // BM
    cum = tl.cumsum(nblk, 0)
    total = tl.sum(nblk, 0) * (N // BN)
    offs_m = tl.arange(0, BM)
    offs_n = tl.arange(0, BN)
    for t in range(pid, total, NUM_PROGS):
        mb = t // (N // BN)
        nt = t % (N // BN)
        e = tl.sum((cum <= mb).to(tl.int32), 0)
        sel = eidx == e
        blk0 = tl.sum(tl.where(sel, cum - nblk, 0), 0)
        start = tl.sum(tl.where(sel, starts, 0), 0)
        end = tl.sum(tl.where(sel, ends, 0), 0)
        rows = start + (mb - blk0) * BM + offs_m
        rmask = rows < end
        route = tl.load(order_ptr + rows, mask=rmask, other=0)
        if GATED:
            a_rows = route // TOPK
        else:
            a_rows = rows
        a_ptrs = a_ptr + a_rows.to(tl.int64)[:, None] * K + tl.arange(0, KB)[None, :]
        n_rows = nt * BN + offs_n
        w_ptrs = w_ptr + e.to(tl.int64) * (W_ROWS * (K // 8)) + n_rows[:, None] * (K // 8) + tl.arange(0, NW)[None, :]
        s_ptrs = sf_ptr + e.to(tl.int64) * (W_ROWS * (K // 16)) + n_rows * (K // 16)
        if SWAP:
            acc = tl.zeros((BN, BM), dtype=tl.float32)
            acc2 = tl.zeros((BN, BM), dtype=tl.float32)
        else:
            acc = tl.zeros((BM, BN), dtype=tl.float32)
            acc2 = tl.zeros((BM, BN), dtype=tl.float32)
        for kb in tl.range(0, K // KB, warp_specialize=WS):
            xa = tl.load(a_ptrs + kb * KB, mask=rmask[:, None], other=0.0)
            wg = _dq_tile(tl.load(w_ptrs + kb * NW), s_ptrs + kb * (KB // 16), BN, NW, EMU)
            acc = _dot_acc(acc, wg, xa, SWAP)
            if GATED:
                wu = _dq_tile(tl.load(w_ptrs + N * (K // 8) + kb * NW), s_ptrs + N * (K // 16) + kb * (KB // 16),
                              BN, NW, EMU)
                acc2 = _dot_acc(acc2, wu, xa, SWAP)
        gs = tl.load(gs_ptr + e) * 128.0
        if GATED:
            # As SGLang: the GEMM writes BF16 gate and up, silu_and_mul runs in FP32.
            g = (acc * gs).to(tl.bfloat16).to(tl.float32)
            u = (acc2 * gs).to(tl.bfloat16).to(tl.float32)
            res = g / (1.0 + tl.exp(-g)) * u
            o_rows = rows
        else:
            res = acc * gs
            o_rows = route
        if SWAP:
            o_ptrs = out_ptr + o_rows.to(tl.int64)[None, :] * N + n_rows[:, None]
            tl.store(o_ptrs, res.to(tl.bfloat16), mask=rmask[None, :])
        else:
            o_ptrs = out_ptr + o_rows.to(tl.int64)[:, None] * N + n_rows[None, :]
            tl.store(o_ptrs, res.to(tl.bfloat16), mask=rmask[:, None])


# ---- DG: dequantize every local expert to exact BF16, then CUTLASS grouped GEMMs (torch._grouped_mm).

@triton.jit
def _dequant_kernel(w_ptr, sf_ptr, out_ptr, off_ptr, K: tl.constexpr, BN: tl.constexpr, KB: tl.constexpr,
                    RB: tl.constexpr, ROWS_PER_E: tl.constexpr, SKIP: tl.constexpr, EMU: tl.constexpr):
    """Rows [pid0 * RB, + RB) (BN at a time), K block pid1 of a v4 bank (rows of all experts
    flattened) -> BF16. With SKIP, experts that no route uses (off[e] == off[e + 1]) are skipped."""
    if SKIP:
        e = tl.program_id(0) * RB // ROWS_PER_E
        if tl.load(off_ptr + e + 1) == tl.load(off_ptr + e):
            return
    kb = tl.program_id(1)
    for r0 in range(0, RB, BN):
        rows = (tl.program_id(0) * RB + r0 + tl.arange(0, BN)).to(tl.int64)
        q = tl.load(w_ptr + rows[:, None] * (K // 8) + kb * (KB // 8) + tl.arange(0, KB // 8)[None, :])
        w = _dq_tile(q, sf_ptr + rows * (K // 16) + kb * (KB // 16), BN, KB // 8, EMU)
        w = (w.to(tl.float32) * 128.0).to(tl.bfloat16)
        tl.store(out_ptr + rows[:, None] * K + kb * KB + tl.arange(0, KB)[None, :], w)


@triton.jit
def _gather_kernel(x_ptr, order_ptr, off_ptr, a_ptr, inv_ptr, K: tl.constexpr, NUM_E: tl.constexpr,
                   TOPK: tl.constexpr, BR: tl.constexpr, BC: tl.constexpr):
    """a[p] = x[order[p] // TOPK] and inv[order[p]] = p for the R = off[NUM_E] local routes."""
    R = tl.load(off_ptr + NUM_E)
    if tl.program_id(0) * BR >= R:
        return
    rows = tl.program_id(0) * BR + tl.arange(0, BR)
    m = rows < R
    route = tl.load(order_ptr + rows, mask=m, other=0)
    if tl.program_id(1) == 0:
        tl.store(inv_ptr + route, rows, mask=m)
    cols = tl.program_id(1) * BC + tl.arange(0, BC)
    v = tl.load(x_ptr + (route // TOPK).to(tl.int64)[:, None] * K + cols[None, :], mask=m[:, None])
    tl.store(a_ptr + rows.to(tl.int64)[:, None] * K + cols[None, :], v, mask=m[:, None])


@triton.jit
def _silu_kernel(h_ptr, gs_ptr, off_ptr, out_ptr, N: tl.constexpr, NUM_E: tl.constexpr, BR: tl.constexpr,
                 BC: tl.constexpr):
    """out[p] = silu(g) * u with g, u = BF16(h[p, :N] * gs[e]), BF16(h[p, N:] * gs[e]); p < R."""
    R = tl.load(off_ptr + NUM_E)
    if tl.program_id(0) * BR >= R:
        return
    rows = tl.program_id(0) * BR + tl.arange(0, BR)
    m = rows < R
    ends = tl.load(off_ptr + 1 + tl.arange(0, NUM_E))
    e = tl.sum((ends[None, :] <= rows[:, None]).to(tl.int32), 1)
    gs = tl.load(gs_ptr + e, mask=m, other=0.0)[:, None]
    cols = tl.program_id(1) * BC + tl.arange(0, BC)
    base = h_ptr + rows.to(tl.int64)[:, None] * (2 * N) + cols[None, :]
    g = (tl.load(base, mask=m[:, None], other=0.0).to(tl.float32) * gs).to(tl.bfloat16).to(tl.float32)
    u = (tl.load(base + N, mask=m[:, None], other=0.0).to(tl.float32) * gs).to(tl.bfloat16).to(tl.float32)
    tl.store(out_ptr + rows.to(tl.int64)[:, None] * N + cols[None, :], (g / (1.0 + tl.exp(-g)) * u).to(tl.bfloat16),
             mask=m[:, None])


@triton.jit
def _finalize_kernel(y_ptr, inv_ptr, slot_ptr, tw_ptr, gs_ptr, nw_ptr, out_ptr, eps, H: tl.constexpr,
                     TOPK: tl.constexpr):
    """out[t] = sum over t's local slots of weight * rmsnorm(BF16(y[inv[slot]] * gs[e]) * nw), as
    SGLang's fused_post_expert_norm_weighted_sum (weight_first) on Marlin's BF16 output."""
    tok = tl.program_id(0)
    offs = tl.arange(0, H)
    nw = tl.load(nw_ptr + offs).to(tl.float32)
    acc = tl.zeros((H,), dtype=tl.float32)
    for k in tl.static_range(TOPK):
        e = tl.load(slot_ptr + tok * TOPK + k)
        if e >= 0:
            p = tl.load(inv_ptr + tok * TOPK + k)
            y = (tl.load(y_ptr + p.to(tl.int64) * H + offs).to(tl.float32) * tl.load(gs_ptr + e)).to(tl.bfloat16)
            y = y.to(tl.float32) * nw
            y = y * tl.rsqrt(tl.sum(y * y, 0) / H + eps)
            acc += y * tl.load(tw_ptr + tok * TOPK + k)
    tl.store(out_ptr + tok * H + offs, acc.to(tl.bfloat16))


DQ_TILE = (16, 1024, 8)      # dequant (rows, K elements, warps) per step
DQ_ROWS = 128                # rows per dequant program
SILU_TILE = (8, 512, 4)
GATHER_TILE = (16, 1024, 4)


def _dequant_bank(state, off=None):
    """The local experts' w13 and w2 as exact BF16 (recomputed per call, never stored). With the
    route offsets `off`, experts without routes are skipped (their rows stay uninitialized and are
    never read: their groups in the grouped GEMMs are empty)."""
    tb = state["tbank"]
    dev = tb["w13_sf"].device
    out = []
    bn, kb, nw = DQ_TILE
    for src, rows in (("w13", 2 * D_EXPERT), ("w2", D_EXPERT)):
        dst = torch.empty((LOCAL_EXPERTS, rows, D_EXPERT), dtype=torch.bfloat16, device=dev)
        _dequant_kernel[(LOCAL_EXPERTS * rows // DQ_ROWS, D_EXPERT // kb)](
            tb[f"{src}_v4"].view(torch.int32), tb[f"{src}_sf"], dst, off if off is not None else dst, K=D_EXPERT,
            BN=bn, KB=kb, RB=DQ_ROWS, ROWS_PER_E=rows, SKIP=off is not None, EMU=EMU, num_warps=nw)
        out.append(dst)
    return out


def _experts_dg(x, topk_weights, topk_ids, local_start, state, w13=None, w2=None):
    """Dequantize-then-grouped-GEMM path for large token counts. w13 / w2: BF16 banks from
    _dequant_bank (dequantized here if not given)."""
    tb = state["tbank"]
    T = x.shape[0]
    cap = T * TOP_K
    dev = x.device
    order, off, slot_ids = _route_prep_triton(topk_ids, local_start, tb)
    if w13 is None:
        w13, w2 = _dequant_bank(state, off)
    a = torch.empty((cap, D_EXPERT), dtype=torch.bfloat16, device=dev)
    inv = torch.empty((cap,), dtype=torch.int32, device=dev)
    br, bc, nw = GATHER_TILE
    _gather_kernel[(triton.cdiv(cap, br), D_EXPERT // bc)](x, order, off, a, inv, K=D_EXPERT, NUM_E=LOCAL_EXPERTS,
                                                          TOPK=TOP_K, BR=br, BC=bc, num_warps=nw)
    ends = off[1:]
    h = torch._grouped_mm(a, w13.transpose(1, 2), offs=ends)
    inter = torch.empty((cap, D_EXPERT), dtype=torch.bfloat16, device=dev)
    br, bc, nw = SILU_TILE
    _silu_kernel[(triton.cdiv(cap, br), D_EXPERT // bc)](h, tb["w13_gs"], off, inter, N=D_EXPERT, NUM_E=LOCAL_EXPERTS,
                                                        BR=br, BC=bc, num_warps=nw)
    y = torch._grouped_mm(inter, w2.transpose(1, 2), offs=ends)
    out = torch.empty((T, D_EXPERT), dtype=torch.bfloat16, device=dev)
    _finalize_kernel[(T,)](y, inv, slot_ids, topk_weights.to(torch.float32).contiguous(), tb["w2_gs"],
                           state["post_expert_w"], out, POST_NORM_EPS, H=D_EXPERT, TOPK=TOP_K, num_warps=8)
    return out


def _route_prep(lid, tb):
    """lid int32 [T, 8]: experts with this GPU's first at 0. Returns the routes sorted by local
    expert (int32 flat route indices), the 33 bucket offsets, and the slot ids (-1: not local)."""
    is_local = lid < LOCAL_EXPERTS
    key = torch.where(is_local, lid, LOCAL_EXPERTS).view(-1)
    sorted_key, order = torch.sort(key)
    off = torch.searchsorted(sorted_key, tb["ar33"]).to(torch.int32)
    slot_ids = torch.where(is_local, lid, -1)
    return order.to(torch.int32), off, slot_ids


ALIGN_CHUNK = 512    # routes per CTA in the align kernels
ALIGN_BINS = 64      # buckets: 32 local experts, 32 = another GPU's, 63 = padding


@triton.jit
def _align_count_kernel(ids_ptr, start_ptr, cnt_ptr, slot_ptr, n, NUM_E: tl.constexpr, CH: tl.constexpr,
                        NB: tl.constexpr):
    """Per chunk of CH routes: a histogram of local experts (bucket NUM_E: not local), and each
    route's local expert id or -1."""
    pid = tl.program_id(0)
    offs = pid * CH + tl.arange(0, CH)
    m = offs < n
    ids = tl.load(ids_ptr + offs, mask=m, other=0)
    lid = (ids - tl.load(start_ptr) + 256) % 256
    local = lid < NUM_E
    tl.store(slot_ptr + offs, tl.where(local, lid, -1), mask=m)
    key = tl.where(m, tl.where(local, lid, NUM_E), NB - 1)
    tl.store(cnt_ptr + pid * NB + tl.arange(0, NB), tl.histogram(key, NB))


@triton.jit
def _align_scatter_kernel(ids_ptr, start_ptr, cnt_ptr, order_ptr, off_ptr, n, n_chunks,
                          NUM_E: tl.constexpr, CH: tl.constexpr, NB: tl.constexpr, MAX_CHUNKS: tl.constexpr):
    """Writes each local route's index at its place in the expert-sorted order, and (CTA 0) the
    NUM_E + 1 bucket offsets."""
    pid = tl.program_id(0)
    bins = tl.arange(0, NB)
    chunks = tl.arange(0, MAX_CHUNKS)
    cnt = tl.load(cnt_ptr + chunks[:, None] * NB + bins[None, :], mask=chunks[:, None] < n_chunks, other=0)
    tot = tl.sum(cnt, 0)
    bstart = tl.cumsum(tot, 0) - tot
    prev = tl.sum(tl.where(chunks[:, None] < pid, cnt, 0), 0)
    base = bstart + prev
    if pid == 0:
        tl.store(off_ptr + bins, bstart, mask=bins <= NUM_E)
    offs = pid * CH + tl.arange(0, CH)
    m = offs < n
    ids = tl.load(ids_ptr + offs, mask=m, other=0)
    lid = (ids - tl.load(start_ptr) + 256) % 256
    key = tl.where(m & (lid < NUM_E), lid, NB - 1)
    onehot = (key[:, None] == bins[None, :]).to(tl.int32)
    rank = tl.sum(tl.cumsum(onehot, 0) * onehot, 1) - 1
    my_base = tl.sum(onehot * base[None, :], 1)
    tl.store(order_ptr + my_base + rank, offs, mask=key < NUM_E)


def _route_prep_triton(topk_ids, local_start, tb):
    """As _route_prep, from the raw top-8 ids and local_start, in two launches."""
    n = topk_ids.numel()
    n_chunks = triton.cdiv(n, ALIGN_CHUNK)
    dev = topk_ids.device
    cnt = torch.empty((n_chunks, ALIGN_BINS), dtype=torch.int32, device=dev)
    slot_ids = torch.empty(topk_ids.shape, dtype=torch.int32, device=dev)
    order = torch.empty((n,), dtype=torch.int32, device=dev)
    off = torch.empty((LOCAL_EXPERTS + 1,), dtype=torch.int32, device=dev)
    _align_count_kernel[(n_chunks,)](topk_ids, local_start, cnt, slot_ids, n, NUM_E=LOCAL_EXPERTS,
                                     CH=ALIGN_CHUNK, NB=ALIGN_BINS, num_warps=4)
    _align_scatter_kernel[(n_chunks,)](topk_ids, local_start, cnt, order, off, n, n_chunks, NUM_E=LOCAL_EXPERTS,
                                       CH=ALIGN_CHUNK, NB=ALIGN_BINS,
                                       MAX_CHUNKS=max(16, triton.next_power_of_2(n_chunks)), num_warps=8)
    return order, off, slot_ids


@triton.jit
def _marlin_pad_kernel(order_ptr, off_ptr, sorted_ptr, eids_ptr, npad_ptr, sentinel, NUM_E: tl.constexpr,
                       BS: tl.constexpr, CH: tl.constexpr):
    """Marlin's alignment for this GPU's routes only (no expert -1 blocks): expert e's routes,
    padded with `sentinel` to a multiple of BS, at its padded offset; one block id per BS rows."""
    e = tl.program_id(0)
    eidx = tl.arange(0, NUM_E)
    cnt = tl.load(off_ptr + eidx + 1) - tl.load(off_ptr + eidx)
    padded = (cnt + BS - 1) // BS * BS
    pstart = tl.cumsum(padded, 0) - padded
    my_p = tl.sum(tl.where(eidx == e, pstart, 0), 0)
    my_n = tl.sum(tl.where(eidx == e, padded, 0), 0)
    start = tl.load(off_ptr + e)
    n = tl.load(off_ptr + e + 1) - start
    for c in range(0, my_n, CH):
        i = c + tl.arange(0, CH)
        r = tl.load(order_ptr + start + i, mask=i < n, other=0)
        tl.store(sorted_ptr + my_p + i, tl.where(i < n, r, sentinel), mask=i < my_n)
    for c in range(0, my_n // BS, CH):
        j = c + tl.arange(0, CH)
        tl.store(eids_ptr + my_p // BS + j, e + j * 0, mask=j < my_n // BS)
    if e == 0:
        tl.store(npad_ptr, tl.sum(padded, 0))


MARLIN_LOCAL_BS = 48


def _experts_marlin_local(x, topk_weights, topk_ids, local_start, state, block_size=MARLIN_LOCAL_BS):
    """SGLang's Marlin expert path, fed an alignment of this GPU's routes only (H06)."""
    bank, tb = state["bank"], state["tbank"]
    num_tokens, size_k = x.shape
    size_n = bank["size_n"]
    gemm1_n = 2 * size_n
    order, off, slot_ids = _route_prep_triton(topk_ids, local_start, tb)
    topk_weights = topk_weights.to(torch.float32).contiguous()
    cap = num_tokens * TOP_K + LOCAL_EXPERTS * block_size
    sorted_ids = torch.empty((cap,), dtype=torch.int32, device=x.device)
    block_experts = torch.empty((cap // block_size,), dtype=torch.int32, device=x.device)
    n_padded = torch.empty((1,), dtype=torch.int32, device=x.device)
    _marlin_pad_kernel[(LOCAL_EXPERTS,)](order, off, sorted_ids, block_experts, n_padded, num_tokens * TOP_K,
                                         NUM_E=LOCAL_EXPERTS, BS=block_size, CH=1024, num_warps=4)
    cache2 = torch.empty((num_tokens * TOP_K, size_n), device=x.device, dtype=x.dtype)
    cache13 = torch.empty((num_tokens * TOP_K * max(gemm1_n, size_k),), device=x.device, dtype=x.dtype)
    cache1 = cache13[: num_tokens * TOP_K * gemm1_n].view(-1, gemm1_n)
    cache3 = cache13[: num_tokens * TOP_K * size_k].view(-1, size_k)
    common = dict(moe_block_size=block_size, mul_topk_weights=False, is_ep=True,
                  b_q_type=scalar_types.float4_e2m1f, is_k_full=True, use_atomic_add=False,
                  use_fp32_reduce=True, is_zp_float=False)
    ws = bank["workspace"]
    cache1 = moe_wna16_marlin_gemm(
        x, cache1, bank["w13"], None, bank["w13_s"], bank["w13_gs"], None, None, None, ws,
        sorted_ids, block_experts, n_padded, topk_weights, top_k=TOP_K,
        size_m=num_tokens, size_n=gemm1_n, size_k=size_k, **common)
    silu_and_mul(cache1.view(-1, gemm1_n), cache2, expert_ids=slot_ids.view(-1), expert_step=1)
    y = moe_wna16_marlin_gemm(
        cache2, cache3, bank["w2"], None, bank["w2_s"], bank["w2_gs"], None, None, None, ws,
        sorted_ids, block_experts, n_padded, topk_weights, top_k=1,
        size_m=num_tokens * TOP_K, size_n=size_k, size_k=size_n, **common).view(num_tokens, TOP_K, size_k)
    return fused_post_expert_norm_weighted_sum(
        y, topk_weights, norm_weight=state["post_expert_w"], eps=POST_NORM_EPS, weight_first=True,
        slot_expert_ids=slot_ids)


def _experts_triton(x, topk_weights, topk_ids, local_start, state, cfg1, cfg2, triton_prep=True):
    """topk_ids: the raw top-8 ids [T, 8] int32; this GPU's experts start at local_start."""
    tb = state["tbank"]
    num_tokens = x.shape[0]
    if triton_prep:
        order, off, slot_ids = _route_prep_triton(topk_ids, local_start, tb)
    else:
        order, off, slot_ids = _route_prep((topk_ids - local_start) % N_EXPERTS, tb)
    inter = torch.empty((num_tokens * TOP_K, D_EXPERT), dtype=torch.bfloat16, device=x.device)
    y = torch.empty((num_tokens * TOP_K, D_EXPERT), dtype=torch.bfloat16, device=x.device)
    _moe_gemm(x, tb, "w13", order, off, inter, cfg1)
    _moe_gemm(inter, tb, "w2", order, off, y, cfg2)
    return fused_post_expert_norm_weighted_sum(
        y.view(num_tokens, TOP_K, D_EXPERT), topk_weights.to(torch.float32).contiguous(),
        norm_weight=state["post_expert_w"], eps=POST_NORM_EPS, weight_first=True, slot_expert_ids=slot_ids)


# ---------------------------------------------------------------- CUDA W4A16 grouped GEMMs (CuPy/NVRTC)
#
# Taken from this repo's muse_moe_w4a16 submission (route, two swap-AB mma.sync grouped GEMMs with
# NVFP4 weights repacked losslessly into A-fragment order, finalize), with local_start read on the
# device and larger token chunks (8 * NT = 32-64 tokens per weight pass) for prefill sizes.

N_LOCAL = LOCAL_EXPERTS
SCALE_BIAS = 2.0 ** 22   # dequantized weights carry 2^-22; the accumulator gets it back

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
    const int l = (ids[i] - start) & 255;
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
template <int MODE, int NT, int R, int NW>
__device__ __forceinline__ void gemm_b(GEMM_PARAMS) {
  constexpr int TM = NT * 8;
  constexpr int TPC = NW * R;
  constexpr int NTH = NW * 32;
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
    for (int ci = tid; ci < nchunks; ci += NTH) {
      const int row = ci >> 6, c16 = ci & 63;
      cp_async16(sb + row * RS + c16 * 16, src + (size_t)rowoff[row] * 4096 + c16 * 8);
    }
    cp_commit();
    for (int ci = tid; ci < nchunks; ci += NTH) {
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
        for (int ci = tid; ci < nchunks; ci += NTH) {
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

// ---------------------------------------------------------------- family C: split-K CTA, continuous stream
// CTA item = (expert, chunk of 8*NT tokens, 4/KS consecutive tiles). Warp w works on tile w/KS and K
// slice w%KS (64/KS groups). Each warp streams its units back to back: during the last supergroup of
// a unit its weight ring (8 groups in registers), scale prefetch and lane-private x ring (cp.async, 8
// deep) already load the next unit, so the reduction/epilogue overlaps the next unit's loads.
template <int NT>
struct UnitC {
  int e, tile, col0, ce, ntl;
  const U4* wp;
  const U4* sp;
  const int* lst;
  const u16* xr[NT];
};

template <int MODE, int NT, int KS>
__device__ __forceinline__ void gemm_c(GEMM_PARAMS) {
  constexpr int TM = NT * 8;
  constexpr int TPC = 4 / KS;
  constexpr int NSG = 8 / KS;
  constexpr int GPU_ = 64 / KS;   // groups per unit
  constexpr int XD = 8;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int g = lane >> 2, t = lane & 3;
  const int wt = warp / KS;
  const int ks = warp % KS;
  char* xs = (char*)dsmem + warp * (XD * NT * 1024);
  float* red = (float*)((char*)dsmem + 4 * XD * NT * 1024);
  const u32 xsu = smem_u32(xs) + lane * 16;

  griddep_wait();
  griddep_launch();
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

  auto decode = [&](int item, UnitC<NT>& u) {
    const int e = __popc(__ballot_sync(FULL, pre <= item));
    const int base = __shfl_sync(FULL, pre - items, e);
    const int ne = __shfl_sync(FULL, nch, e);
    const int ce = __shfl_sync(FULL, c, e);
    const int local = item - base;
    const int tg = local / ne;
    u.e = e;
    u.ce = ce;
    u.col0 = (local - tg * ne) * TM;
    u.tile = tg * TPC + wt;
    u.ntl = min(NT, (ce - u.col0 + 7) >> 3);
    u.lst = list + (size_t)e * M;
    const size_t tix = (size_t)e * ntiles + u.tile;
    u.wp = wq + (tix * 64 + ks * GPU_) * 32 + lane;
    u.sp = wsf + (tix * 8 + ks * NSG) * 32 + lane;
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
      const int idx = min(u.col0 + nt * 8 + g, ce - 1);
      const int p = u.lst[idx];
      u.xr[nt] = src + (size_t)(MODE == 1 ? (p >> 3) : p) * 4096 + 16 * t + ks * GPU_ * 64;
    }
  };
  auto issue_x = [&](const UnitC<NT>& u, int grp, int slot) {
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
      if (nt < u.ntl) {
        const u32 so = xsu + (slot * NT + nt) * 1024;
        cp_async16(so, u.xr[nt] + grp * 64);
        cp_async16(so + 512, u.xr[nt] + grp * 64 + 8);
      }
    }
  };

  int item = blockIdx.x;
  if (item >= total) return;
  UnitC<NT> cur, nxt;
  decode(item, cur);
  bool nv = item + (int)gridDim.x < total;
  if (nv) decode(item + gridDim.x, nxt);

  float acc[NT][4];
#pragma unroll
  for (int nt = 0; nt < NT; ++nt) { acc[nt][0] = 0.f; acc[nt][1] = 0.f; acc[nt][2] = 0.f; acc[nt][3] = 0.f; }
  U4 wb[8];
#pragma unroll
  for (int d = 0; d < 8; ++d) wb[d] = ld_stream(cur.wp + d * 32);
  U4 sc = ld_nc(cur.sp);
#pragma unroll
  for (int d = 0; d < XD - 1; ++d) { issue_x(cur, d, d); cp_commit(); }
  int parity = 0;

  while (true) {
    if (nv) {
      prefetch_l2((const char*)(nxt.wp - lane) + lane * 128);
      if (lane < NSG * 4) prefetch_l2((const char*)(nxt.sp - lane) + lane * 128);
    }
#pragma unroll 1
    for (int sgl = 0; sgl < NSG; ++sgl) {
      const bool last = (sgl == NSG - 1);
      const bool nvalid = last ? nv : true;
      const U4* nwp = last ? nxt.wp : cur.wp + (sgl + 1) * 8 * 32;
      const U4* nsp = last ? nxt.sp : cur.sp + (sgl + 1) * 32;
      const int ngrp0 = last ? 0 : (sgl + 1) * 8;
      if (sgl + 2 < NSG) prefetch_l2((const char*)(cur.wp - lane) + (sgl + 2) * 4096 + lane * 128);
      U4 scn = sc;
      if (nvalid) scn = ld_nc(nsp);
#pragma unroll
      for (int d = 0; d < 8; ++d) {
        const U4 w = wb[d];
        if (nvalid) wb[d] = ld_stream(nwp + d * 32);
        if (d == 0) {
          issue_x(cur, sgl * 8 + 7, 7);
        } else if (nvalid) {
          if (last) issue_x(nxt, ngrp0 + d - 1, d - 1);
          else issue_x(cur, ngrp0 + d - 1, d - 1);
        }
        cp_commit();
        cp_wait<XD - 1>();
        U4 xc[NT][2];
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
          xc[nt][0] = U4{0u, 0u, 0u, 0u};
          xc[nt][1] = U4{0u, 0u, 0u, 0u};
          if (nt < cur.ntl) {
            const char* rp = xs + (d * NT + nt) * 1024 + lane * 16;
            xc[nt][0] = *(const U4*)rp;
            xc[nt][1] = *(const U4*)(rp + 512);
          }
        }
        u32 s_lo, s_hi;
        group_scales(sc, d, s_lo, s_hi);
        group_mma<NT>(acc, w, s_lo, s_hi, xc, cur.ntl);
      }
      sc = scn;
    }
    // unit done: reduce the K slices of each tile and run the epilogue
    if (KS > 1) {
      float* rb = red + (parity * 4 + warp) * (NT * 4 * 32);
      if (ks != 0) {
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
#pragma unroll
          for (int i = 0; i < 4; ++i) rb[(nt * 4 + i) * 32 + lane] = acc[nt][i];
        }
      }
      __syncthreads();
      if (ks == 0) {
#pragma unroll
        for (int j = 1; j < KS; ++j) {
          const float* ob = rb + j * (NT * 4 * 32);
#pragma unroll
          for (int nt = 0; nt < NT; ++nt) {
#pragma unroll
            for (int i = 0; i < 4; ++i) acc[nt][i] += ob[(nt * 4 + i) * 32 + lane];
          }
        }
      }
      parity ^= 1;
    }
    if (ks == 0)
      epilogue<MODE, NT>(acc, cur.ntl, cur.col0, cur.ce, cur.lst, cur.tile, gsc[cur.e], g, t, inter, yout, ss, nw1);
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) { acc[nt][0] = 0.f; acc[nt][1] = 0.f; acc[nt][2] = 0.f; acc[nt][3] = 0.f; }
    if (!nv) break;
    cur = nxt;
    item += gridDim.x;
    nv = item + (int)gridDim.x < total;
    if (nv) decode(item + gridDim.x, nxt);
  }
  cp_wait<0>();
}

#define DEF_A(MODE, NT, XM, AS) \
  extern "C" __global__ void __launch_bounds__(128) ga##MODE##_n##NT##_x##XM##_a##AS(GEMM_PARAMS) { \
    gemm_a<MODE, NT, XM, AS>(GEMM_PASS); }
#define DEF_B(MODE, NT, R, NW) \
  extern "C" __global__ void __launch_bounds__(NW * 32) gb##MODE##_n##NT##_r##R##_w##NW(GEMM_PARAMS) { \
    gemm_b<MODE, NT, R, NW>(GEMM_PASS); }
#define DEF_A_ALL(MODE) \
  DEF_A(MODE, 1, 0, 0) DEF_A(MODE, 1, 0, 1) DEF_A(MODE, 1, 1, 0) DEF_A(MODE, 1, 1, 1) \
  DEF_A(MODE, 2, 0, 0) DEF_A(MODE, 2, 0, 1) DEF_A(MODE, 2, 1, 0) DEF_A(MODE, 2, 1, 1)
#define DEF_B_ALL(MODE) \
  DEF_B(MODE, 4, 2, 4) DEF_B(MODE, 4, 1, 8) DEF_B(MODE, 4, 2, 8) DEF_B(MODE, 6, 1, 8) DEF_B(MODE, 8, 1, 8) \
  DEF_B(MODE, 8, 1, 16) DEF_B(MODE, 6, 2, 8)
DEF_B_ALL(1)
DEF_B_ALL(2)
#define DEF_C(MODE, NT, KS) \
  extern "C" __global__ void __launch_bounds__(128) gc##MODE##_n##NT##_k##KS(GEMM_PARAMS) { \
    gemm_c<MODE, NT, KS>(GEMM_PASS); }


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
    const int l = (ids[p] - start) & 255;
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

// ---------------------------------------------------------------- family W: wgmma (Hopper), one warpgroup per CTA
// Item = (expert, chunk of TM tokens, R M-blocks of 64 rows = 4R 16-row tiles). Warp w supplies rows
// 16w..16w+15 of each M-block (tile 4r + w of the group) as wgmma's register A operand, dequantized
// exactly as family B; the chunk's x rows are staged per 512-wide supergroup in shared memory in the
// 128-byte-swizzled K-major layout wgmma reads (8 atoms of TM rows x 128 B per stage). The K order
// is natural (each 16-wide k step is one NVFP4 block); A registers are double-buffered so the
// dequantization of step s+1 overlaps the asynchronous wgmma of step s.
__device__ __forceinline__ unsigned long long desc_sw128(u32 saddr) {
  return (unsigned long long)((saddr & 0x3FFFF) >> 4) | (1ull << 16) | ((unsigned long long)(1024 >> 4) << 32) | (1ull << 62);
}
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N>
__device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory"); }

// k-step scales: bytes (2j, 2j+1) of the group's 8 = rows g, g+8 at block 4*grp + j
__device__ __forceinline__ void step_scales(u32 w, int j, u32& s_lo, u32& s_hi) {
  s_lo = prmt0(w, (j & 1) ? 0x4242u : 0x4040u) * 16u + 0x70007000u;
  s_hi = prmt0(w, (j & 1) ? 0x4343u : 0x4141u) * 16u + 0x70007000u;
}
__device__ __forceinline__ void dq_step(u32 q, u32 s_lo, u32 s_hi, u32& a0, u32& a1, u32& a2, u32& a3) {
  a0 = bmul(q & 0x81C081C0u, s_lo);
  a1 = bmul((q << 3) & 0x81C081C0u, s_hi);
  a2 = bmul(((q << 6) & 0x01C001C0u) | ((q << 2) & 0x80008000u), s_lo);
  a3 = bmul(((q >> 3) & 0x01C001C0u) | ((q << 1) & 0x80008000u), s_hi);
}

template <int TM> __device__ __forceinline__ void wgmma_tm(float* acc, u32 a0, u32 a1, u32 a2, u32 a3, unsigned long long desc);
template <> __device__ __forceinline__ void wgmma_tm<32>(float* acc, u32 a0, u32 a1, u32 a2, u32 a3, unsigned long long desc) {
  const u32 one = 1u;
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %21, 0;\nwgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, {%16,%17,%18,%19}, %20, p, 1, 1, 0;\n}\n"
               : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]), "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7]), "+f"(acc[8]), "+f"(acc[9]), "+f"(acc[10]), "+f"(acc[11]), "+f"(acc[12]), "+f"(acc[13]), "+f"(acc[14]), "+f"(acc[15])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc), "r"(one) : "memory");
}
template <> __device__ __forceinline__ void wgmma_tm<48>(float* acc, u32 a0, u32 a1, u32 a2, u32 a3, unsigned long long desc) {
  const u32 one = 1u;
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %29, 0;\nwgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23}, {%24,%25,%26,%27}, %28, p, 1, 1, 0;\n}\n"
               : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]), "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7]), "+f"(acc[8]), "+f"(acc[9]), "+f"(acc[10]), "+f"(acc[11]), "+f"(acc[12]), "+f"(acc[13]), "+f"(acc[14]), "+f"(acc[15]), "+f"(acc[16]), "+f"(acc[17]), "+f"(acc[18]), "+f"(acc[19]), "+f"(acc[20]), "+f"(acc[21]), "+f"(acc[22]), "+f"(acc[23])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc), "r"(one) : "memory");
}
template <> __device__ __forceinline__ void wgmma_tm<64>(float* acc, u32 a0, u32 a1, u32 a2, u32 a3, unsigned long long desc) {
  const u32 one = 1u;
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\nwgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%32,%33,%34,%35}, %36, p, 1, 1, 0;\n}\n"
               : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]), "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7]), "+f"(acc[8]), "+f"(acc[9]), "+f"(acc[10]), "+f"(acc[11]), "+f"(acc[12]), "+f"(acc[13]), "+f"(acc[14]), "+f"(acc[15]), "+f"(acc[16]), "+f"(acc[17]), "+f"(acc[18]), "+f"(acc[19]), "+f"(acc[20]), "+f"(acc[21]), "+f"(acc[22]), "+f"(acc[23]), "+f"(acc[24]), "+f"(acc[25]), "+f"(acc[26]), "+f"(acc[27]), "+f"(acc[28]), "+f"(acc[29]), "+f"(acc[30]), "+f"(acc[31])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc), "r"(one) : "memory");
}
template <> __device__ __forceinline__ void wgmma_tm<96>(float* acc, u32 a0, u32 a1, u32 a2, u32 a3, unsigned long long desc) {
  const u32 one = 1u;
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %53, 0;\nwgmma.mma_async.sync.aligned.m64n96k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47}, {%48,%49,%50,%51}, %52, p, 1, 1, 0;\n}\n"
               : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]), "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7]), "+f"(acc[8]), "+f"(acc[9]), "+f"(acc[10]), "+f"(acc[11]), "+f"(acc[12]), "+f"(acc[13]), "+f"(acc[14]), "+f"(acc[15]), "+f"(acc[16]), "+f"(acc[17]), "+f"(acc[18]), "+f"(acc[19]), "+f"(acc[20]), "+f"(acc[21]), "+f"(acc[22]), "+f"(acc[23]), "+f"(acc[24]), "+f"(acc[25]), "+f"(acc[26]), "+f"(acc[27]), "+f"(acc[28]), "+f"(acc[29]), "+f"(acc[30]), "+f"(acc[31]), "+f"(acc[32]), "+f"(acc[33]), "+f"(acc[34]), "+f"(acc[35]), "+f"(acc[36]), "+f"(acc[37]), "+f"(acc[38]), "+f"(acc[39]), "+f"(acc[40]), "+f"(acc[41]), "+f"(acc[42]), "+f"(acc[43]), "+f"(acc[44]), "+f"(acc[45]), "+f"(acc[46]), "+f"(acc[47])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc), "r"(one) : "memory");
}


template <int MODE, int TM, int R, int ST>
__device__ __forceinline__ void gemm_w(GEMM_PARAMS) {
  constexpr int NT = TM / 8;
  constexpr int TPC = 4 * R;
  constexpr int ATOM = TM * 128;
  constexpr int STAGE = 8 * ATOM;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int g = lane >> 2, t = lane & 3;
  unsigned char* smem = (unsigned char*)dsmem;
  int* rowoff = (int*)(smem + ST * STAGE);
  const u32 sb = smem_u32(smem);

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
    const int* lst = list + (size_t)e * M;

    const U4* wp[R];
    const U4* sp[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
      const size_t tix = (size_t)e * ntiles + tgi * TPC + 4 * r + warp;
      wp[r] = wq + tix * (64 * 32) + lane;
      sp[r] = wsf + tix * (32 * 32) + lane;
    }
    if (tid < TM) {
      const int idx = min(col0 + tid, ce - 1);
      const int p = lst[idx];
      rowoff[tid] = (MODE == 1) ? (p >> 3) : p;
    }
    __syncthreads();
    // stage(s, sg): x rows' K range [512 sg, 512 sg + 512) -> stage s (8 swizzled atoms)
    auto stage_x = [&](int s, int sg) {
      for (int ci = tid; ci < TM * 64; ci += 128) {
        const int row = ci >> 6, c16 = ci & 63, atom = c16 >> 3, ch = c16 & 7;
        cp_async16(sb + s * STAGE + atom * ATOM + row * 128 + ((ch ^ (row & 7)) << 4),
                   src + (size_t)rowoff[row] * 4096 + sg * 512 + c16 * 8);
      }
    };
#pragma unroll
    for (int s = 0; s < ST - 1; ++s) { stage_x(s, s); cp_commit(); }

    float acc[R][TM / 2];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
      for (int i = 0; i < TM / 2; ++i) acc[r][i] = 0.f;
    u32 A[2][R][4];
    U4 w[R], wn[R], sc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) { w[r] = ld_stream(wp[r]); sc[r] = ld_nc(sp[r]); }

#pragma unroll 1
    for (int sg = 0; sg < 8; ++sg) {
      cp_wait<ST - 2>();
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      __syncthreads();
      if (sg + ST - 1 < 8) stage_x((sg + ST - 1) % ST, sg + ST - 1);
      cp_commit();
      const u32 sbase = sb + (sg % ST) * STAGE;
#pragma unroll
      for (int d = 0; d < 8; ++d) {
        const int grp = sg * 8 + d;
#pragma unroll
        for (int r = 0; r < R; ++r) {
          if (grp + 1 < 64) wn[r] = ld_stream(wp[r] + (grp + 1) * 32);
        }
        U4 scn[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
          scn[r] = sc[r];
          if ((grp & 1) && grp + 1 < 64) scn[r] = ld_nc(sp[r] + ((grp + 1) >> 1) * 32);
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const int buf = j & 1;
          wg_wait<1>();
#pragma unroll
          for (int r = 0; r < R; ++r) {
            const u32 q = (j == 0) ? w[r].x : (j == 1) ? w[r].y : (j == 2) ? w[r].z : w[r].w;
            const u32 sw = (grp & 1) ? ((j < 2) ? sc[r].z : sc[r].w) : ((j < 2) ? sc[r].x : sc[r].y);
            u32 s_lo, s_hi;
            step_scales(sw, j, s_lo, s_hi);
            dq_step(q, s_lo, s_hi, A[buf][r][0], A[buf][r][1], A[buf][r][2], A[buf][r][3]);
          }
          wg_fence();
          const unsigned long long desc = desc_sw128(sbase + d * ATOM + 32 * j);
#pragma unroll
          for (int r = 0; r < R; ++r) wgmma_tm<TM>(acc[r], A[buf][r][0], A[buf][r][1], A[buf][r][2], A[buf][r][3], desc);
          wg_commit();
        }
#pragma unroll
        for (int r = 0; r < R; ++r) { w[r] = wn[r]; sc[r] = scn[r]; }
      }
      wg_wait<0>();
      __syncthreads();
    }
    cp_wait<0>();
    __syncthreads();
    const float gs = gsc[e];
#pragma unroll
    for (int r = 0; r < R; ++r)
      epilogue<MODE, NT>(*reinterpret_cast<const float(*)[NT][4]>(acc[r]), ntl, col0, ce, lst, tgi * TPC + 4 * r + warp,
                         gs, g, t, inter, yout, ss, nw1);
  }
}
#define DEF_W(MODE, TM, R, ST) \
  extern "C" __global__ void __launch_bounds__(128) gw##MODE##_m##TM##_r##R##_s##ST(GEMM_PARAMS) { \
    gemm_w<MODE, TM, R, ST>(GEMM_PASS); }
#define DEF_W_ALL(MODE) DEF_W(MODE, 64, 1, 2) DEF_W(MODE, 64, 2, 2) DEF_W(MODE, 48, 2, 2) DEF_W(MODE, 32, 2, 3) \
  DEF_W(MODE, 96, 1, 2) DEF_W(MODE, 32, 1, 3)
DEF_W_ALL(1)
DEF_W_ALL(2)
"""

CB_SPECS = [(4, 2, 4), (4, 1, 8), (4, 2, 8), (6, 1, 8), (8, 1, 8), (8, 1, 16), (6, 2, 8)]   # (NT, R, warps)
CW_SPECS = [(64, 1, 2), (64, 2, 2), (48, 2, 2), (32, 2, 3), (96, 1, 2), (32, 1, 3)]   # (TM, R, stages)
CU_KERNEL_NAMES = (["route_kernel", "finalize_kernel"]
                   + [f"gb{m}_n{nt}_r{r}_w{w}" for m in (1, 2) for nt, r, w in CB_SPECS]
                   + [f"gw{m}_m{tm}_r{r}_s{st}" for m in (1, 2) for tm, r, st in CW_SPECS])

# --------------------------------------------------------------------------- weight packing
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




class _CuKernels:
    """The CUDA W4A16 kernels above, compiled in-process with CuPy's NVRTC."""

    def __init__(self):
        import cupy as cp
        self.cp = cp
        t0 = time.time()
        self.mod = cp.RawModule(code=CUDA_SRC, options=("--std=c++17",))
        self.fn = {name: self.mod.get_function(name) for name in CU_KERNEL_NAMES}
        for mode in (1, 2):
            for nt, r, w in CB_SPECS:
                n = _cu_smem(nt)
                if n > 48 * 1024:
                    self.fn[f"gb{mode}_n{nt}_r{r}_w{w}"].max_dynamic_shared_size_bytes = n
        self.compile_s = time.time() - t0

    def launch(self, name, grid, block, args, smem=0):
        with self.cp.cuda.ExternalStream(torch.cuda.current_stream().cuda_stream):
            self.fn[name]((grid,), (block,), args, shared_mem=smem)


def _cu_smem(nt):
    return 3 * (8 * nt) * 1040 + 8 * nt * 4


def _p(t):
    return np.uint64(t.data_ptr())


def _i(v):
    return np.int32(v)


def _cu_prepare(weights):
    """Compile the kernels and pack both banks (lossless permutation of codes and scales). None if
    CuPy is missing or a scale falls outside the kernels' fast path."""
    try:
        k = _CuKernels()
        b13 = _pack_bank(weights["w13"], weights["w13_sf"], weights["w13_gs"], rowmap13, 512, 0)
        b2 = _pack_bank(weights["w2"], weights["w2_sf"], weights["w2_gs"], rowmap2, 256, 0)
        if b13 is None or b2 is None:
            return None
        cu = {"k": k, "w13q": b13[0], "w13s": b13[1], "g13": b13[2], "w2q": b2[0], "w2s": b2[1], "g2": b2[2],
              "nw1": (1.0 + weights["post_expert_norm"].float()).contiguous(),
              "sms": torch.cuda.get_device_properties(weights["w13"].device).multi_processor_count}
        torch.cuda.synchronize()
        return cu
    except Exception as exc:  # noqa: BLE001
        print(f"OKC| CUDA MoE unavailable: {type(exc).__name__}: {str(exc)[:300]}", flush=True)
        return None


def _experts_cu(x, topk_weights, topk_ids, local_start, state, spec1, spec2):
    """Route, GEMM1 (+SiLU), GEMM2 (+(1 + w) and sum of squares), finalize. spec: (NT, R, warps, CTAs/SM)."""
    cu = state["cu"]
    m = x.shape[0]
    dev = x.device
    ids = topk_ids.to(torch.int32).contiguous()
    tw = topk_weights.to(torch.float32).contiguous()
    cnt = torch.empty(LOCAL_EXPERTS, dtype=torch.int32, device=dev)
    lst = torch.empty(LOCAL_EXPERTS * m, dtype=torch.int32, device=dev)
    ss = torch.empty(m * TOP_K, dtype=torch.float32, device=dev)
    inter = torch.empty((m * TOP_K, D_EXPERT), dtype=torch.bfloat16, device=dev)
    y = torch.empty((m * TOP_K, D_EXPERT), dtype=torch.float32, device=dev)
    out = torch.empty((m, D_EXPERT), dtype=torch.bfloat16, device=dev)
    k = cu["k"]
    k.launch("route_kernel", 1, 1024, (_p(ids), _i(m * TOP_K), _i(m), _p(local_start), _p(cnt), _p(lst), _p(ss)))
    for mode, spec, w, sf, gs, src, ntiles in ((1, spec1, cu["w13q"], cu["w13s"], cu["g13"], x, 512),
                                               (2, spec2, cu["w2q"], cu["w2s"], cu["g2"], inter, 256)):
        nt, r, nw, cps = spec
        k.launch(f"gb{mode}_n{nt}_r{r}_w{nw}", cu["sms"] * cps, 32 * nw,
                 (_p(w), _p(sf), _p(gs), _p(src), _p(cnt), _p(lst), _i(m), _i(ntiles), _p(inter), _p(y), _p(ss),
                  _p(cu["nw1"])), _cu_smem(nt))
    k.launch("finalize_kernel", m, 256, (_p(ids), _p(tw), _p(local_start), _p(y), _p(ss), _p(out)))
    return out


# ---------------------------------------------------------------- hybrid: DG for big experts, CUDA for the rest

HYBRID_TAU = 256   # experts with at least this many local routes go through DG


@triton.jit
def _hybrid_split_kernel(order_ptr, off_ptr, cnt_ptr, list_ptr, order_big_ptr, off_big_ptr, M,
                         TAU: tl.constexpr, NUM_E: tl.constexpr, CH: tl.constexpr):
    """Program e: expert e's routes (a segment of the expert-sorted order) go to the CUDA path's
    per-expert list (cnt[e], list[e * M ...]) if it has fewer than TAU routes, else to the DG
    path's compacted order at off_big[e]. Program 0 also writes off_big (NUM_E + 1)."""
    e = tl.program_id(0)
    eidx = tl.arange(0, NUM_E)
    cnts = tl.load(off_ptr + eidx + 1) - tl.load(off_ptr + eidx)
    big_cnts = tl.where(cnts >= TAU, cnts, 0)
    big_start = tl.cumsum(big_cnts, 0) - big_cnts
    if e == 0:
        tl.store(off_big_ptr + eidx, big_start)
        tl.store(off_big_ptr + NUM_E, tl.sum(big_cnts, 0))
    start = tl.load(off_ptr + e)
    n = tl.load(off_ptr + e + 1) - start
    if n >= TAU:
        tl.store(cnt_ptr + e, 0)
        dst = tl.sum(tl.where(eidx == e, big_start, 0), 0)
        for c in range(0, n, CH):
            i = c + tl.arange(0, CH)
            tl.store(order_big_ptr + dst + i, tl.load(order_ptr + start + i, mask=i < n), mask=i < n)
    else:
        tl.store(cnt_ptr + e, n)
        for c in range(0, n, CH):
            i = c + tl.arange(0, CH)
            tl.store(list_ptr + e * M + i, tl.load(order_ptr + start + i, mask=i < n), mask=i < n)


@triton.jit
def _hybrid_finalize_kernel(slot_ptr, tw_ptr, off_ptr, inv_ptr, ydg_ptr, gs2_ptr, ycu_ptr, ss_ptr, nw_ptr, out_ptr,
                            eps, H: tl.constexpr, TOPK: tl.constexpr, TAU: tl.constexpr):
    """out[t] = sum over t's local slots of weight * rmsnorm(slot output * (1 + w)): DG slots from
    the BF16 grouped-GEMM rows (times gs, rounded to BF16 as Marlin's output), CUDA slots from the
    FP32 rows already scaled by gs * (1 + w), with their sum of squares."""
    tok = tl.program_id(0)
    offs = tl.arange(0, H)
    nw = tl.load(nw_ptr + offs).to(tl.float32)
    acc = tl.zeros((H,), dtype=tl.float32)
    for k in tl.static_range(TOPK):
        p = tok * TOPK + k
        e = tl.load(slot_ptr + p)
        if e >= 0:
            w = tl.load(tw_ptr + p)
            n = tl.load(off_ptr + e + 1) - tl.load(off_ptr + e)
            if n >= TAU:
                row = tl.load(inv_ptr + p)
                y = (tl.load(ydg_ptr + row.to(tl.int64) * H + offs).to(tl.float32) * tl.load(gs2_ptr + e))
                y = y.to(tl.bfloat16).to(tl.float32) * nw
                acc += y * (w * tl.rsqrt(tl.sum(y * y, 0) / H + eps))
            else:
                z = tl.load(ycu_ptr + p.to(tl.int64) * H + offs)
                acc += z * (w * tl.rsqrt(tl.load(ss_ptr + p) / H + eps))
    tl.store(out_ptr + tok * H + offs, acc.to(tl.bfloat16))


def _experts_hybrid(x, topk_weights, topk_ids, local_start, state, spec, tau=HYBRID_TAU):
    tb, cu = state["tbank"], state["cu"]
    T = x.shape[0]
    cap = T * TOP_K
    dev = x.device
    ids = topk_ids.to(torch.int32).contiguous()
    tw = topk_weights.to(torch.float32).contiguous()
    order, off, slot_ids = _route_prep_triton(ids, local_start, tb)
    cnt = torch.empty(LOCAL_EXPERTS, dtype=torch.int32, device=dev)
    lst = torch.empty(LOCAL_EXPERTS * T, dtype=torch.int32, device=dev)
    order_big = torch.empty((cap,), dtype=torch.int32, device=dev)
    off_big = torch.empty((LOCAL_EXPERTS + 1,), dtype=torch.int32, device=dev)
    _hybrid_split_kernel[(LOCAL_EXPERTS,)](order, off, cnt, lst, order_big, off_big, T, TAU=tau, NUM_E=LOCAL_EXPERTS,
                                           CH=1024, num_warps=4)
    # DG half: experts with >= tau routes
    w13, w2 = _dequant_bank(state, off_big)
    a = torch.empty((cap, D_EXPERT), dtype=torch.bfloat16, device=dev)
    inv = torch.empty((cap,), dtype=torch.int32, device=dev)
    br, bc, nw = GATHER_TILE
    _gather_kernel[(triton.cdiv(cap, br), D_EXPERT // bc)](x, order_big, off_big, a, inv, K=D_EXPERT,
                                                          NUM_E=LOCAL_EXPERTS, TOPK=TOP_K, BR=br, BC=bc, num_warps=nw)
    ends = off_big[1:]
    h = torch._grouped_mm(a, w13.transpose(1, 2), offs=ends)
    inter_dg = torch.empty((cap, D_EXPERT), dtype=torch.bfloat16, device=dev)
    br, bc, nw = SILU_TILE
    _silu_kernel[(triton.cdiv(cap, br), D_EXPERT // bc)](h, tb["w13_gs"], off_big, inter_dg, N=D_EXPERT,
                                                        NUM_E=LOCAL_EXPERTS, BR=br, BC=bc, num_warps=nw)
    y_dg = torch._grouped_mm(inter_dg, w2.transpose(1, 2), offs=ends)
    # CUDA half: the other experts
    ss = torch.zeros((cap,), dtype=torch.float32, device=dev)
    inter = torch.empty((cap, D_EXPERT), dtype=torch.bfloat16, device=dev)
    y = torch.empty((cap, D_EXPERT), dtype=torch.float32, device=dev)
    k = cu["k"]
    for mode, sp, w, sf, gs, src, ntiles in ((1, spec, cu["w13q"], cu["w13s"], cu["g13"], x, 512),
                                             (2, spec, cu["w2q"], cu["w2s"], cu["g2"], inter, 256)):
        nt, r, nwp, cps = sp
        k.launch(f"gb{mode}_n{nt}_r{r}_w{nwp}", cu["sms"] * cps, 32 * nwp,
                 (_p(w), _p(sf), _p(gs), _p(src), _p(cnt), _p(lst), _i(T), _i(ntiles), _p(inter), _p(y), _p(ss),
                  _p(cu["nw1"])), _cu_smem(nt))
    out = torch.empty((T, D_EXPERT), dtype=torch.bfloat16, device=dev)
    _hybrid_finalize_kernel[(T,)](slot_ids, tw, off, inv, y_dg, tb["w2_gs"], y, ss, state["post_expert_w"], out,
                                  POST_NORM_EPS, H=D_EXPERT, TOPK=TOP_K, TAU=tau, num_warps=8)
    return out


# ---------------------------------------------------------------- dev-time harness (BENCH)

def _env_report():
    props = torch.cuda.get_device_properties(0)
    print(f"OKC| torch {torch.__version__} triton {triton.__version__} {props.name} sms {props.multi_processor_count}",
          flush=True)


def _bench_us(fn, flush, reps=15):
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


def _rel(a, b):
    return float((a.float() - b.float()).norm() / b.float().norm().clamp(min=1e-12))


def _ref_tokens(x, lid, tw, weights, post_w, toks):
    """FP32 reference of the local experts' weighted, post-normed sum for a few tokens."""
    from nvfp4 import dequantize
    xs, ids, ws = x[toks].float(), lid[toks].long(), tw[toks].float()
    out = torch.zeros((len(toks), D_EXPERT), dtype=torch.float32, device=x.device)
    for e in torch.unique(ids).tolist():
        if e >= LOCAL_EXPERTS:
            continue
        r, s = (ids == e).nonzero(as_tuple=True)
        h = xs[r] @ dequantize(weights["w13"][e], weights["w13_sf"][e], weights["w13_gs"][e]).T
        inter = F.silu(h[:, :D_EXPERT]) * h[:, D_EXPERT:]
        y = (inter @ dequantize(weights["w2"][e], weights["w2_sf"][e], weights["w2_gs"][e]).T) * post_w.float()
        y = y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + POST_NORM_EPS)
        out.index_add_(0, r, y * ws[r, s, None])
    return out


def _kinfo(k):
    try:
        return f"r{k.n_regs}s{k.n_spills}m{k.metadata.shared // 1024}K"
    except Exception:  # noqa: BLE001
        return "?"


# (swap, BM, BN, warps, stages, programs per SM, version, prefetch)
G1_CANDS = [(True, 64, 128, 4, 3, 1, 3, 1), (True, 64, 128, 4, 3, 1, 3, 0), (True, 32, 128, 4, 3, 1, 3, 1),
            (True, 128, 128, 8, 3, 1, 3, 1), (True, 64, 128, 8, 3, 1, 3, 1), (True, 128, 64, 4, 3, 1, 3, 1),
            (False, 64, 128, 4, 3, 1, 3, 1), (False, 128, 128, 8, 3, 1, 3, 1), (True, 64, 64, 4, 3, 2, 3, 1)]
G2_CANDS = [(True, 64, 128, 4, 3, 1, 3, 1), (True, 32, 128, 4, 3, 1, 3, 1), (True, 128, 128, 8, 3, 1, 3, 1),
            (True, 128, 128, 4, 3, 1, 3, 1), (True, 256, 128, 8, 3, 1, 3, 1), (False, 128, 128, 8, 3, 1, 3, 1),
            (False, 128, 256, 8, 3, 1, 3, 1), (True, 64, 128, 4, 3, 2, 3, 1)]
V1_REF = (True, 128, 128, 8, 3, 1, 1, 0)


def _grouped_mm_probe(counts, dev, flush):
    """Throughput ceiling of a BF16 grouped GEMM (torch._grouped_mm) at GEMM1's shape."""
    try:
        offs = torch.cumsum(counts.to(torch.int32), 0).to(torch.int32)
        R = int(offs[-1])
        a = (torch.randn((R, D_EXPERT), device=dev) * 0.1).to(torch.bfloat16)
        b = (torch.randn((LOCAL_EXPERTS, 2 * D_EXPERT, D_EXPERT), device=dev) * 0.02).to(torch.bfloat16)
        bt = b.transpose(1, 2)
        out = torch._grouped_mm(a, bt, offs=offs)
        e0 = int(counts[0])
        err = _rel(out[:e0], a[:e0].float() @ b[0].float().T) if e0 else -1.0
        us = _bench_us(lambda: torch._grouped_mm(a, bt, offs=offs), flush)
        print(f"OKC| grouped_mm R={R} [{R},{D_EXPERT}]x[32,{D_EXPERT},{2 * D_EXPERT}]: {us:.0f} us "
              f"{2.0 * R * D_EXPERT * 2 * D_EXPERT / us / 1e6:.0f} TF/s err {err:.1e}", flush=True)
        del a, b, bt, out
    except Exception as exc:  # noqa: BLE001
        print(f"OKC| grouped_mm probe failed: {type(exc).__name__}: {str(exc)[:200]}", flush=True)


def _moe_bench(state, weights):
    """Times each candidate GEMM config on synthetic skewed routing at the scored token counts,
    checks it against the v1 kernel, and fills MOE_PLAN with the fastest correct pair where the
    whole Triton path beats Marlin and matches an FP32 reference."""
    t0 = time.time()
    dev = weights["w13"].device
    tb = state["tbank"]
    flush = torch.empty(512 << 20, dtype=torch.uint8, device=dev)
    gen = torch.Generator(device=dev).manual_seed(7)
    pop = torch.randn((N_EXPERTS,), generator=gen, device=dev) * 0.8
    pop[:LOCAL_EXPERTS] += 0.7
    zero = torch.zeros((1,), dtype=torch.int32, device=dev)
    for T in (753, 3012, 16384):
        bucket = _t_bucket(T)
        logits = torch.randn((T, N_EXPERTS), generator=gen, device=dev) + pop
        lid = logits.topk(TOP_K, dim=-1).indices.to(torch.int32)
        tw = torch.rand((T, TOP_K), generator=gen, device=dev) + 0.1
        tw = tw / tw.sum(-1, keepdim=True)
        x = (torch.randn((T, D_EXPERT), generator=gen, device=dev)).to(torch.bfloat16)
        counts = torch.bincount(lid.view(-1).long(), minlength=N_EXPERTS)[:LOCAL_EXPERTS]
        R = int(counts.sum())
        marlin_us = _bench_us(lambda: _experts(x, tw, lid, state), flush)
        prep_torch_us = _bench_us(lambda: _route_prep(lid, tb), flush)
        prep_triton_us = _bench_us(lambda: _route_prep_triton(lid, zero, tb), flush)
        order, off, slot_ids = _route_prep(lid, tb)
        o2, f2, s2 = _route_prep_triton(lid, zero, tb)
        prep_ok = (torch.equal(off, f2) and torch.equal(slot_ids, s2)
                   and torch.equal(torch.sort(order[:R]).values, torch.sort(o2[:R]).values))
        sel = order[:R].long()
        ref_inter = torch.empty((T * TOP_K, D_EXPERT), dtype=torch.bfloat16, device=dev)
        ref_y = torch.empty((T * TOP_K, D_EXPERT), dtype=torch.bfloat16, device=dev)
        _moe_gemm(x, tb, "w13", order, off, ref_inter, V1_REF)
        _moe_gemm(ref_inter, tb, "w2", order, off, ref_y, V1_REF)
        ref_inter, ref_y = ref_inter[:R].clone(), ref_y[sel].clone()
        inter = torch.empty((T * TOP_K, D_EXPERT), dtype=torch.bfloat16, device=dev)
        inter[:R] = ref_inter
        y = torch.empty((T * TOP_K, D_EXPERT), dtype=torch.bfloat16, device=dev)
        flops1 = 2.0 * R * D_EXPERT * 2 * D_EXPERT
        print(f"OKC| T={T} R={R} max/e {int(counts.max())} marlin {marlin_us:.0f}us prep torch "
              f"{prep_torch_us:.1f} triton {prep_triton_us:.1f} ok {prep_ok}", flush=True)
        best = {}
        for which, cands in (("w13", G1_CANDS), ("w2", G2_CANDS)):
            lines = []
            for cfg in cands:
                if time.time() - t0 > 250:
                    lines.append("budget")
                    break
                a, out = (x, inter) if which == "w13" else (inter, y)
                try:
                    k = _moe_gemm(a, tb, which, order, off, out, cfg)
                    torch.cuda.synchronize()
                    got = out[:R] if which == "w13" else out[sel]
                    err = _rel(got, ref_inter if which == "w13" else ref_y)
                    us = _bench_us(lambda: _moe_gemm(a, tb, which, order, off, out, cfg), flush)
                    tf = (flops1 if which == "w13" else flops1 / 2) / us / 1e6
                    tag = "".join(str(int(v)) if isinstance(v, bool) else f"{v}," for v in cfg)
                    lines.append(f"{tag}={us:.0f}/{tf:.0f}/{err:.0e}/{_kinfo(k)}")
                    if err < 1e-2 and (which not in best or us < best[which][0]):
                        best[which] = (us, cfg)
                except Exception as exc:  # noqa: BLE001
                    msg = str(exc).strip().splitlines()
                    lines.append(f"{cfg} FAIL {type(exc).__name__}: {(msg[-1] if msg else '')[:120]}")
            if which == "w13":
                inter[:R] = ref_inter
            print(f"OKC|  {which}: " + " ".join(lines), flush=True)
        if "w13" in best and "w2" in best:
            c1, c2 = best["w13"][1], best["w2"][1]
            use_tp = bool(prep_ok)
            full_us = _bench_us(lambda: _experts_triton(x, tw, lid, zero, state, c1, c2, use_tp), flush)
            out_t = _experts_triton(x, tw, lid, zero, state, c1, c2, use_tp)
            out_m = _experts(x, tw, lid, state)
            toks = torch.arange(0, T, max(1, T // 12), device=dev)[:12]
            ref = _ref_tokens(x, lid, tw, weights, state["post_expert_w"], toks)
            err_t, err_m = _rel(out_t[toks], ref), _rel(out_m[toks], ref)
            ok = err_t < max(1.5 * err_m, 5e-3) and bool(torch.isfinite(out_t).all()) and use_tp
            use = ok and full_us < 0.97 * marlin_us
            if use:
                MOE_PLAN[bucket] = (c1, c2)
            print(f"OKC| T={T} triton {full_us:.0f}us vs marlin {marlin_us:.0f} | err {err_t:.2e} marlin {err_m:.2e}"
                  f" vs-marlin {_rel(out_t, out_m):.2e} | use {use} {c1} {c2}", flush=True)
        del inter, y, ref_inter, ref_y
        torch.cuda.synchronize()
        if T == 16384:
            _grouped_mm_probe(counts, dev, flush)
    print(f"OKC| PLAN {MOE_PLAN!r} ({time.time() - t0:.0f}s)", flush=True)



def kernel_fn(data, state):
    cfg = data["config"]
    batch, length, tokens = cfg["batch"], cfg["q_len"], cfg["tokens"]
    hq, hkv, d = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"]
    dense = state["dense"]
    route = state["moe_route"].get(_t_bucket(tokens))
    # Attention: MuseSpark1xAttention.forward.
    qkv = _gemm(data["attn_input"], dense["qkv_gate"])
    if cfg["rope_theta"]:
        q, k = state["qk_norm"](qkv, data["positions"], state["cos_sin"])
    else:
        q, k = state["qk_norm"](qkv)
    v = qkv[:, hq * d + hkv * d: hq * d + 2 * hkv * d]
    gate = qkv[:, hq * d + 2 * hkv * d:]
    k_cache, v_cache = data["k_cache"], data["v_cache"]
    scaled = cfg["kv_scale"] != 1.0
    k = k.reshape(tokens, hkv * d)
    if scaled:
        k, v = k / data["k_scale"], v / data["v_scale"]
    # The pool keeps FP8 rows as bytes; slot 0 is a live row here (SGLang reserves it for padding).
    store_cache(k.to(FP8).view(torch.uint8), v.to(FP8).view(torch.uint8),
                k_cache.view(-1, hkv * d).view(torch.uint8), v_cache.view(-1, hkv * d).view(torch.uint8),
                data["cache_loc"], reserved_skip_index=-1)
    window = cfg["window"]
    descale = {}
    if scaled:
        descale = dict(k_descale=data["k_scale"].reshape(1, 1).expand(batch, hkv),
                       v_descale=data["v_scale"].reshape(1, 1).expand(batch, hkv))
    out = flash_attn_with_kvcache(
        q=q.view(tokens, hq, d).to(FP8),
        k_cache=k_cache,
        v_cache=v_cache,
        page_table=data["page_table"],
        cache_seqlens=data["cache_seqlens"],
        cu_seqlens_q=data["cu_seqlens_q"],
        max_seqlen_q=length,
        softmax_scale=cfg["sm_scale"] * cfg["qk_scale_factor"],
        causal=True,
        window_size=(window - 1, 0) if window else (-1, -1),
        scheduler_metadata=data["scheduler_metadata"],
        **descale,
    )
    if isinstance(out, tuple):
        out = out[0]
    o = state["o_norm_gate"](out.reshape(tokens, hq * d).to(torch.bfloat16), gate)
    attn_output = _gemm(o, dense["o"])  # all-reduce: identity

    # Post-attention boundary, router and MoE block: MuseSpark1xMoE._forward_experts.
    split_router = tokens > ROUTER_FP32_MAX_TOKENS
    ffn_input, stream, router_input = state["attn_boundary"](
        data["stream"], attn_output, branch_dtype=torch.bfloat16, router_dtype=None if split_router else torch.float32)
    # The router and routing run on a side stream, overlapping the pooler on the main one.
    main_stream, side_stream = torch.cuda.current_stream(), state["side_stream"]
    side_stream.wait_stream(main_stream)
    expert_input = _gemm(ffn_input, dense["pooler"])
    with torch.cuda.stream(side_stream):
        if split_router:
            logits = torch.mm(ffn_input, state["router_hi_t"], out_dtype=torch.float32)
            logits += torch.mm(ffn_input, state["router_lo_t"], out_dtype=torch.float32)
        else:
            logits = F.linear(router_input, state["router"])
        topk_weights, topk_ids = state["routing"](None, logits, TOP_K, True)
    main_stream.wait_stream(side_stream)
    if not torch.cuda.is_current_stream_capturing():
        for tensor in (topk_weights, topk_ids):
            tensor.record_stream(main_stream)
    # This GPU's experts start at local_start: as SGLang's expert_map on that EP rank.
    local_ids = (topk_ids - data["local_start"]) % N_EXPERTS
    # all-reduce: identity
    if route is not None and route[0] == "dg":
        expert_output = _experts_dg(state["pre_expert_norm"](expert_input), topk_weights, topk_ids,
                                    data["local_start"], state)
    elif route is not None and route[0] == "hybrid":
        expert_output = _experts_hybrid(state["pre_expert_norm"](expert_input), topk_weights, topk_ids,
                                        data["local_start"], state, route[1], route[2])
    elif route is not None and route[0] == "cu":
        expert_output = _experts_cu(state["pre_expert_norm"](expert_input), topk_weights, topk_ids,
                                    data["local_start"], state, route[1], route[2])
    elif route is not None and route[0] == "marlin_local":
        expert_output = _experts_marlin_local(state["pre_expert_norm"](expert_input), topk_weights, topk_ids,
                                              data["local_start"], state)
    elif route is not None and route[0] == "fused":
        expert_output = _experts_triton(state["pre_expert_norm"](expert_input), topk_weights,
                                        topk_ids, data["local_start"], state, route[1], route[2])
    else:
        expert_output = _experts(state["pre_expert_norm"](expert_input), topk_weights, local_ids, state)
    if tokens <= SLICED_UNPOOL_MAX_TOKENS:
        unpooled = _gemm(expert_output, dense["unpooler"][:UNPOOL_SLICE])
        ffn_output = F.pad(unpooled, (0, HIDDEN - UNPOOL_SLICE))  # all-gather: identity
    else:
        ffn_output = _gemm(expert_output, dense["unpooler"])

    # Post-FFN boundary, with the next layer's pre-attention norm.
    next_attn_input, stream, _ = state["ffn_boundary"](stream, ffn_output, branch_dtype=torch.bfloat16)
    return next_attn_input, stream, topk_ids
