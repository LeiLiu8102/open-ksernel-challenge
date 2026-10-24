# okc: problem=muse_prefill_layer
"""Muse prefill layer: SGLang's layer (baseline.py) with the routed experts optionally run by a
Triton grouped GEMM that dequantizes NVFP4 in-kernel (wgmma on BF16), instead of Marlin.

B00: kernel_fn is SGLang's; prepare() prints the environment and benchmarks the Triton MoE
against Marlin on the judge GPU (untimed)."""

from typing import TypedDict

import statistics
import time
import types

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
MOE_ROUTE = {0: ("marlin_local",), 1: ("dg",),
             2: ("dg",)}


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


def _triton_bank(weights, versions=(1, 4)):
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
def _dequant_kernel(w_ptr, sf_ptr, out_ptr, K: tl.constexpr, BN: tl.constexpr, KB: tl.constexpr,
                    EMU: tl.constexpr):
    """Rows [pid0 * BN, + BN), K block pid1 of a v4 bank (rows of all experts flattened) -> BF16."""
    rows = (tl.program_id(0) * BN + tl.arange(0, BN)).to(tl.int64)
    kb = tl.program_id(1)
    q = tl.load(w_ptr + rows[:, None] * (K // 8) + kb * (KB // 8) + tl.arange(0, KB // 8)[None, :])
    w = _dq_tile(q, sf_ptr + rows * (K // 16) + kb * (KB // 16), BN, KB // 8, EMU)
    w = (w.to(tl.float32) * 128.0).to(tl.bfloat16)
    tl.store(out_ptr + rows[:, None] * K + kb * KB + tl.arange(0, KB)[None, :], w)


@triton.jit
def _gather_kernel(x_ptr, order_ptr, off_ptr, a_ptr, inv_ptr, K: tl.constexpr, NUM_E: tl.constexpr,
                   TOPK: tl.constexpr, BR: tl.constexpr, BC: tl.constexpr):
    """a[p] = x[order[p] // TOPK] and inv[order[p]] = p for the R = off[NUM_E] local routes."""
    rows = tl.program_id(0) * BR + tl.arange(0, BR)
    m = rows < tl.load(off_ptr + NUM_E)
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
    rows = tl.program_id(0) * BR + tl.arange(0, BR)
    m = rows < tl.load(off_ptr + NUM_E)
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


DQ_TILE = (16, 1024, 8)      # dequant (rows, K elements, warps) per program
SILU_TILE = (8, 512, 4)
GATHER_TILE = (16, 1024, 4)


def _dequant_bank(state):
    """Every local expert's w13 and w2 as exact BF16 (recomputed per call, never stored)."""
    tb = state["tbank"]
    dev = tb["w13_sf"].device
    out = []
    bn, kb, nw = DQ_TILE
    for src, rows in (("w13", 2 * D_EXPERT), ("w2", D_EXPERT)):
        dst = torch.empty((LOCAL_EXPERTS, rows, D_EXPERT), dtype=torch.bfloat16, device=dev)
        _dequant_kernel[(LOCAL_EXPERTS * rows // bn, D_EXPERT // kb)](
            tb[f"{src}_v4"].view(torch.int32), tb[f"{src}_sf"], dst, K=D_EXPERT, BN=bn, KB=kb, EMU=EMU, num_warps=nw)
        out.append(dst)
    return out


def _experts_dg(x, topk_weights, topk_ids, local_start, state, w13=None, w2=None):
    """Dequantize-then-grouped-GEMM path for large token counts. w13 / w2: BF16 banks from
    _dequant_bank (dequantized here if not given)."""
    tb = state["tbank"]
    T = x.shape[0]
    cap = T * TOP_K
    dev = x.device
    if w13 is None:
        w13, w2 = _dequant_bank(state)
    order, off, slot_ids = _route_prep_triton(topk_ids, local_start, tb)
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
    if route is not None and route[0] == "dg":
        # The experts' BF16 dequantization reads only the weights: start it on a side stream so it
        # overlaps the (compute-bound) attention and dense GEMMs below.
        main_stream, dq_stream = torch.cuda.current_stream(), state["dq_stream"]
        dq_stream.wait_stream(main_stream)
        with torch.cuda.stream(dq_stream):
            bf16_bank = _dequant_bank(state)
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
        main_stream.wait_stream(dq_stream)
        if not torch.cuda.is_current_stream_capturing():
            for tensor in bf16_bank:
                tensor.record_stream(main_stream)
        expert_output = _experts_dg(state["pre_expert_norm"](expert_input), topk_weights, topk_ids,
                                    data["local_start"], state, *bf16_bank)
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
