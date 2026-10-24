# okc: problem=muse_attention_decode
"""Gated attention decode in one fused Triton kernel.

One launch does the whole step that SGLang runs as ~7 kernels (FusedQKNorm, two FP8 casts,
store_cache, the query cast, FA3 and rms_norm_gate):

  grid (splits, kv head, request). Each program normalizes (and on sliding layers ropes) its
  kv head's 8 query heads for the block's L tokens, then runs an online-softmax over its share
  of the cached keys (paged FP8 gathers, FP16 tensor-core dots, FP32 accumulation). Split 0
  also normalizes/ropes the block's new keys, stores them and the new values to the FP8 cache,
  and attends them directly from registers (causal inside the block), so no program reads a
  cache row another program writes. The last program to finish for a (request, kv head),
  found with an atomic counter, merges the splits' partial softmax states, then applies
  the per-head RMSNorm and sigmoid(gate) and stores BF16.

Queries go to the tensor cores as FP16 (finer than the BF16 the reference rounds them to);
cached keys/values are converted exactly from E4M3 to FP16; P is rounded to FP16 for the PV dot.
"""

import math
import os
import statistics
import sys
import time
import traceback
from typing import TypedDict

import torch
import triton
import triton.language as tl


class Config(TypedDict):
    batch: int            # B
    q_len: int            # L: 1 for decode, 8 for a speculative verify block (causal inside it)
    num_q_heads: int      # Hq: 16 per GPU under TP8
    num_kv_heads: int     # Hkv: 2; each serves Hq / Hkv query heads
    head_dim: int         # 64
    page_size: int        # 1 in the scored cases (as SGLang serves Muse on H200), 64 in some tests
    window: int           # 2048 on sliding-window layers (a token and the 2,047 before it); 0 = all
    rope_theta: float     # 500000 on sliding-window layers; 0 = no RoPE
    qk_scale_factor: float
    sm_scale: float       # 1/8
    kv_scale: float       # the cache scales' value: 1 in the scored cases (SGLang leaves them unset)


class Inputs(TypedDict):
    qkv: torch.Tensor          # bfloat16 [B, L, (2*Hq + 2*Hkv)*64], 2304 under tp8: per token q (Hq*64),
                               # then the block's keys before norm and RoPE (Hkv*64), values
                               # (Hkv*64) and the output gate's logits (Hq*64)
    positions: torch.Tensor    # int64 [B*L], each new token's position (seq_lens[b] + i)
    cache_loc: torch.Tensor    # int64 [B*L], each new token's flat cache row (page * page_size + offset)
    cache_seqlens: torch.Tensor  # int32 [B], seq_lens + L: what each request attends over
    cu_seqlens_q: torch.Tensor   # int32 [B+1], 0, L, 2L, ...: the block's query offsets
    scheduler_metadata: torch.Tensor | None  # int32, FA3's tile schedule (get_scheduler_metadata) on
                                             # full-attention decode steps, else None
    k_cache: torch.Tensor     # float8_e4m3fn [pages, page_size, Hkv, 64], written in place
    v_cache: torch.Tensor     # float8_e4m3fn [pages, page_size, Hkv, 64], written in place
    k_scale: torch.Tensor     # float32 [], key = e4m3 * k_scale
    v_scale: torch.Tensor     # float32 [], value = e4m3 * v_scale
    page_table: torch.Tensor  # int32 [B, max_pages], physical page of each logical page (-1 unused)
    seq_lens: torch.Tensor    # int32 [B], cached tokens per request; the block starts at this position
    config: Config


LOG2E = 1.4426950408889634
RMS_EPS = 1e-5
DEV_HARNESS = False         # dev: self-check + sweep at import, print results (untimed)
HARNESS_BUDGET_S = 330.0
COUNTERS = 1 << 16

# Plans chosen by E02's on-GPU sweep (check a9c945269b974c47), hardcoded.
_STATE = {"fallback": False, "plans": {(1, 1, 16, 2, True, 1): ('v1', (32, 64, 8, 2)), (1, 1, 16, 2, False, 1): ('v2', (256, 128, 4, 4, False, 0)), (16, 1, 16, 2, True, 1): ('v1', (8, 128, 4, 2)), (16, 1, 16, 2, False, 1): ('v2', (16, 128, 4, 3, False, 0)), (32, 1, 16, 2, True, 1): ('v1', (4, 128, 4, 2)), (32, 1, 16, 2, False, 1): ('v2', (16, 128, 4, 3, False, 1)), (1, 8, 16, 2, True, 1): ('v2', (64, 32, 8, 2, False, 0)), (1, 8, 16, 2, False, 1): ('v2', (128, 64, 4, 3, False, 0)), (16, 8, 16, 2, True, 1): ('v1', (8, 64, 8, 2)), (16, 8, 16, 2, False, 1): ('v1', (12, 64, 4, 4)), (32, 8, 16, 2, True, 1): ('v1', (4, 64, 8, 2)), (32, 8, 16, 2, False, 1): ('v1', (6, 64, 4, 2))}, "freq": {}, "cnt": None}


# ---------------------------------------------------------------------------------- kernel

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


# ------------------------------------------------------------- v2: both kv heads per program

@triton.jit
def _prep_q(qkv_ptr, tok, head, d, row_ok, pos_f, freq_ptr, sgn, scale, qkv_stride,
            D: tl.constexpr, ROPE: tl.constexpr, QK_FP8: tl.constexpr, EPS: tl.constexpr):
    qrow = qkv_ptr + tok[:, None] * qkv_stride + head[:, None] * D
    q = tl.load(qrow + d[None, :], mask=row_ok[:, None], other=0.0).to(tl.float32)
    inv = tl.rsqrt(tl.sum(q * q, 1) / D + EPS)
    if ROPE:
        freq = tl.load(freq_ptr + d // 2)
        q_sw = tl.load(qrow + (d ^ 1)[None, :], mask=row_ok[:, None], other=0.0).to(tl.float32)
        c, sn = _cos_sin(pos_f[:, None] * freq[None, :])
        q = q * c + sgn[None, :] * q_sw * sn
    if QK_FP8:
        # As FA3: the normalized query rounded to E4M3; every scale is applied to the logits.
        res = (q * inv[:, None]).to(tl.float8e4nv)
    else:
        res = (q * (inv * scale)[:, None]).to(tl.float16)
    return res


@triton.jit
def _qk(q, k_u8, scale, QK_FP8: tl.constexpr):
    k8 = k_u8.to(tl.float8e4nv, bitcast=True)
    if QK_FP8:
        sc = tl.dot(q, tl.trans(k8)) * scale
    else:
        sc = tl.dot(q, tl.trans(k8.to(tl.float16)))
    return sc


@triton.jit
def _online(sc, vis, v16, m_i, l_i, acc):
    sc = tl.where(vis, sc, float("-inf"))
    m_new = tl.maximum(m_i, tl.max(sc, 1))
    p = tl.exp2(sc - m_new[:, None])
    alpha = tl.exp2(m_i - m_new)
    l_i = l_i * alpha + tl.sum(p, 1)
    acc = acc * alpha[:, None] + tl.dot(p.to(tl.float16), v16)
    return m_new, l_i, acc


@triton.jit
def _new_kv(qkv_ptr, kc_ptr, vc_ptr, loc_ptr, freq_ptr, b, h, seq, ks, vs, sgn, d, qkv_stride,
            HQ: tl.constexpr, HKV: tl.constexpr, D: tl.constexpr, L: tl.constexpr, L_PAD: tl.constexpr,
            ROPE: tl.constexpr, EPS: tl.constexpr):
    """Normalize (and rope) the block's new keys for kv head h, store keys and values to the
    FP8 cache; returns them as stored (uint8 bits of E4M3)."""
    jj = tl.arange(0, L_PAD)
    n_ok = jj < L
    ntok = (b * L + jj).to(tl.int64)
    krow = qkv_ptr + ntok[:, None] * qkv_stride + HQ * D + h * D
    kn = tl.load(krow + d[None, :], mask=n_ok[:, None], other=0.0).to(tl.float32)
    k_inv = tl.rsqrt(tl.sum(kn * kn, 1) / D + EPS)
    if ROPE:
        freq = tl.load(freq_ptr + d // 2)
        kn_sw = tl.load(krow + (d ^ 1)[None, :], mask=n_ok[:, None], other=0.0).to(tl.float32)
        ck, sk = _cos_sin((seq + jj).to(tl.float32)[:, None] * freq[None, :])
        kn = kn * ck + sgn[None, :] * kn_sw * sk
    k8 = (kn * k_inv[:, None] / ks).to(tl.float8e4nv).to(tl.uint8, bitcast=True)
    vn = tl.load(krow + HKV * D + d[None, :], mask=n_ok[:, None], other=0.0).to(tl.float32)
    v8 = (vn / vs).to(tl.float8e4nv).to(tl.uint8, bitcast=True)
    loc = tl.load(loc_ptr + b * L + jj, mask=n_ok, other=0).to(tl.int64)
    coff = loc[:, None] * (HKV * D) + h * D + d[None, :]
    tl.store(kc_ptr + coff, k8, mask=n_ok[:, None])
    tl.store(vc_ptr + coff, v8, mask=n_ok[:, None])
    return k8, v8


@triton.jit
def _finish(a, gt, out_ptr, tok, head, d, ok, HQ: tl.constexpr, D: tl.constexpr, EPS: tl.constexpr):
    r_inv = tl.rsqrt(tl.sum(a * a, 1) / D + EPS)
    y = a * r_inv[:, None] * tl.sigmoid(gt.to(tl.float32))
    tl.store(out_ptr + tok[:, None] * (HQ * D) + head[:, None] * D + d[None, :], y.to(tl.bfloat16),
             mask=ok[:, None])


@triton.jit
def _attn2_kernel(
    qkv_ptr, kc_ptr, vc_ptr, pt_ptr, seq_ptr, loc_ptr, freq_ptr, ks_ptr, vs_ptr,
    out_ptr, ws_o_ptr, ws_ml_ptr, cnt_ptr,
    pt_stride, qkv_stride, q_scale, n_splits,
    HQ: tl.constexpr, HKV: tl.constexpr, D: tl.constexpr, L: tl.constexpr,
    PAGE: tl.constexpr, WINDOW: tl.constexpr, ROPE: tl.constexpr,
    BLOCK_N: tl.constexpr, M_PAD: tl.constexpr, L_PAD: tl.constexpr,
    ONE_SPLIT: tl.constexpr, S_PAD: tl.constexpr, SC: tl.constexpr,
    N_MERGE: tl.constexpr, RG: tl.constexpr, QK_FP8: tl.constexpr, EPS: tl.constexpr,
    SPLIT_AXIS0: tl.constexpr = True,
):
    """grid (splits, kv head pairs, requests). Kv heads 2p and 2p+1 sit side by side in each
    cache row, so one program reads whole 128-byte rows. (SPLIT_AXIS0=False puts splits on
    axis 2 instead, for Triton's CPU interpreter, which runs axis 0 outermost.)"""
    G: tl.constexpr = HQ // HKV
    M: tl.constexpr = L * G
    TR: tl.constexpr = 2 * M          # real rows over both heads
    if SPLIT_AXIS0:
        s = tl.program_id(0)
        b = tl.program_id(2)
    else:
        s = tl.program_id(2)
        b = tl.program_id(0)
    hp = tl.program_id(1)
    h0 = 2 * hp

    seq = tl.load(seq_ptr + b)
    ks = tl.load(ks_ptr)
    vs = tl.load(vs_ptr)
    qs = q_scale * ks

    rows = tl.arange(0, M_PAD)
    row_ok = rows < M
    j = rows // G
    d = tl.arange(0, D)
    tok = (b * L + j).to(tl.int64)
    sgn = tl.where(d % 2 == 0, -1.0, 1.0)
    pos_j = seq + j
    pos_f = pos_j.to(tl.float32)
    head0 = h0 * G + rows % G
    head1 = head0 + G
    q0 = _prep_q(qkv_ptr, tok, head0, d, row_ok, pos_f, freq_ptr, sgn, qs, qkv_stride, D, ROPE, QK_FP8, EPS)
    q1 = _prep_q(qkv_ptr, tok, head1, d, row_ok, pos_f, freq_ptr, sgn, qs, qkv_stride, D, ROPE, QK_FP8, EPS)

    # Merge rows this program finishes (if it is one of the last N_MERGE splits); its gate
    # loads are issued now to hide their latency (fully masked for the other programs).
    first_merger = n_splits - N_MERGE
    is_m = s >= first_merger
    rg = tl.maximum(s - first_merger, 0)
    x = rg * RG + tl.arange(0, RG)
    hh = x // M
    r = x % M
    x_ok = x < TR
    tok_x = (b * L + r // G).to(tl.int64)
    head_x = (h0 + hh) * G + r % G
    if not ONE_SPLIT:
        gt_x = tl.load(qkv_ptr + tok_x[:, None] * qkv_stride + (HQ + 2 * HKV) * D + head_x[:, None] * D + d[None, :],
                       mask=x_ok[:, None] & is_m, other=0.0)

    m0 = tl.full([M_PAD], -1.0e30, tl.float32)
    l0 = tl.zeros([M_PAD], tl.float32)
    acc0 = tl.zeros([M_PAD, D], tl.float32)
    m1 = tl.full([M_PAD], -1.0e30, tl.float32)
    l1 = tl.zeros([M_PAD], tl.float32)
    acc1 = tl.zeros([M_PAD, D], tl.float32)

    if s == 0:
        jj = tl.arange(0, L_PAD)
        vis_new = (jj[None, :] <= j[:, None]) & (jj < L)[None, :]
        ka, va = _new_kv(qkv_ptr, kc_ptr, vc_ptr, loc_ptr, freq_ptr, b, h0, seq, ks, vs, sgn, d, qkv_stride,
                         HQ, HKV, D, L, L_PAD, ROPE, EPS)
        m0, l0, acc0 = _online(_qk(q0, ka, qs, QK_FP8), vis_new,
                               va.to(tl.float8e4nv, bitcast=True).to(tl.float16), m0, l0, acc0)
        kb_, vb_ = _new_kv(qkv_ptr, kc_ptr, vc_ptr, loc_ptr, freq_ptr, b, h0 + 1, seq, ks, vs, sgn, d, qkv_stride,
                           HQ, HKV, D, L, L_PAD, ROPE, EPS)
        m1, l1, acc1 = _online(_qk(q1, kb_, qs, QK_FP8), vis_new,
                               vb_.to(tl.float8e4nv, bitcast=True).to(tl.float16), m1, l1, acc1)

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
        off = row[:, None] * (HKV * D) + h0 * D + d[None, :]
        k0 = tl.load(kc_ptr + off, mask=t_ok[:, None], other=0)
        k1 = tl.load(kc_ptr + off + D, mask=t_ok[:, None], other=0)
        v0 = tl.load(vc_ptr + off, mask=t_ok[:, None], other=0)
        v1 = tl.load(vc_ptr + off + D, mask=t_ok[:, None], other=0)
        vis = t_ok[None, :]
        if WINDOW > 0:
            vis = vis & (t[None, :] > (pos_j - WINDOW)[:, None])
        m0, l0, acc0 = _online(_qk(q0, k0, qs, QK_FP8), vis,
                               v0.to(tl.float8e4nv, bitcast=True).to(tl.float16), m0, l0, acc0)
        m1, l1, acc1 = _online(_qk(q1, k1, qs, QK_FP8), vis,
                               v1.to(tl.float8e4nv, bitcast=True).to(tl.float16), m1, l1, acc1)

    if ONE_SPLIT:
        gp = qkv_ptr + tok[:, None] * qkv_stride + (HQ + 2 * HKV) * D + d[None, :]
        g0 = tl.load(gp + head0[:, None] * D, mask=row_ok[:, None], other=0.0)
        g1 = tl.load(gp + head1[:, None] * D, mask=row_ok[:, None], other=0.0)
        _finish(acc0 / l0[:, None] * vs, g0, out_ptr, tok, head0, d, row_ok, HQ, D, EPS)
        _finish(acc1 / l1[:, None] * vs, g1, out_ptr, tok, head1, d, row_ok, HQ, D, EPS)
    else:
        pair = b * (HKV // 2) + hp
        base = pair * n_splits
        idx = (base + s).to(tl.int64)
        wo = ws_o_ptr + idx * (2 * M_PAD * D) + rows[:, None] * D + d[None, :]
        tl.store(wo, acc0, mask=row_ok[:, None], cache_modifier=".cg")
        tl.store(wo + M_PAD * D, acc1, mask=row_ok[:, None], cache_modifier=".cg")
        wm = ws_ml_ptr + idx * (4 * M_PAD) + rows
        tl.store(wm, m0, mask=row_ok, cache_modifier=".cg")
        tl.store(wm + M_PAD, m1, mask=row_ok, cache_modifier=".cg")
        tl.store(wm + 2 * M_PAD, l0, mask=row_ok, cache_modifier=".cg")
        tl.store(wm + 3 * M_PAD, l1, mask=row_ok, cache_modifier=".cg")
        tl.debug_barrier()
        tl.atomic_add(cnt_ptr + 2 * pair, 1, sem="release", scope="gpu")
        if is_m:
            # The last N_MERGE splits each merge RG of the 2*M rows once every split has
            # arrived. They wait only on lower-numbered programs of their own pair, which the
            # GPU dispatched before them.
            seen = tl.atomic_add(cnt_ptr + 2 * pair, 0, sem="acquire", scope="gpu")
            while seen < n_splits:
                seen = tl.atomic_add(cnt_ptr + 2 * pair, 0, sem="acquire", scope="gpu")
            wsr = hh * M_PAD + r
            sp = tl.arange(0, S_PAD)
            sp_ok = sp < n_splits
            ml = ws_ml_ptr + (base + sp).to(tl.int64)[:, None] * (4 * M_PAD) + wsr[None, :]
            msk = sp_ok[:, None] & x_ok[None, :]
            ms = tl.load(ml, mask=msk, other=-1.0e30, cache_modifier=".cg")
            ls = tl.load(ml + 2 * M_PAD, mask=msk, other=0.0, cache_modifier=".cg")
            mg = tl.max(ms, 0)
            lg = tl.sum(tl.exp2(ms - mg[None, :]) * ls, 0)
            lg = tl.where(lg > 0, lg, 1.0)
            o = tl.zeros([RG, D], tl.float32)
            tile = (wsr[:, None] * D + d[None, :])[None, :, :]
            for c in range(0, n_splits, SC):
                spc = c + tl.arange(0, SC)
                okc = spc < n_splits
                gidx = (base + spc).to(tl.int64)
                mc = tl.load(ws_ml_ptr + gidx[:, None] * (4 * M_PAD) + wsr[None, :],
                             mask=okc[:, None] & x_ok[None, :], other=-1.0e30, cache_modifier=".cg")
                wc = tl.exp2(mc - mg[None, :])
                oc = tl.load(ws_o_ptr + (gidx * (2 * M_PAD * D))[:, None, None] + tile,
                             mask=okc[:, None, None] & x_ok[None, :, None], other=0.0, cache_modifier=".cg")
                o += tl.sum(oc * wc[:, :, None], 0)
            _finish(o / lg[:, None] * vs, gt_x, out_ptr, tok_x, head_x, d, x_ok, HQ, D, EPS)
            tl.debug_barrier()
            fin = tl.atomic_add(cnt_ptr + 2 * pair + 1, 1, sem="acq_rel", scope="gpu")
            if fin == N_MERGE - 1:
                tl.atomic_xchg(cnt_ptr + 2 * pair, 0)
                tl.atomic_xchg(cnt_ptr + 2 * pair + 1, 0)


# ---------------------------------------------------------------------------------- host side

def _counters(device):
    cnt = _STATE["cnt"]
    if cnt is None:
        cnt = _STATE["cnt"] = torch.zeros(COUNTERS, dtype=torch.int32, device=device)
    return cnt


def _inv_freq(theta, device):
    """inv_freq exactly as the reference builds it (fp32, on the GPU)."""
    key = (float(theta), str(device))
    f = _STATE["freq"].get(key)
    if f is None:
        f = 1.0 / (theta ** (torch.arange(0, 64, 2, device=device).float() / 64))
        _STATE["freq"][key] = f
    return f


def _plan_key(cfg):
    return (cfg["batch"], cfg["q_len"], cfg["num_q_heads"], cfg["num_kv_heads"], bool(cfg["window"]),
            cfg["page_size"])


def _default_plan(cfg, capacity):
    """(splits, BLOCK_N, num_warps, num_stages)."""
    pairs = cfg["batch"] * cfg["num_kv_heads"]
    if cfg["window"]:
        splits = max(1, min(16, 32 // pairs))
        bn = 64
        plan = [splits, bn, 4, 2]
    else:
        splits = max(1, min(64, 264 // pairs))
        bn = 128 if cfg["q_len"] == 1 else 64
        plan = [splits, bn, 4, 3]
    span = min(capacity, cfg["window"]) if cfg["window"] else capacity
    plan[0] = max(1, min(plan[0], triton.cdiv(span, plan[1])))
    return tuple(plan)


def _gated_attention(data, plan=None):
    cfg = data["config"]
    B, L = cfg["batch"], cfg["q_len"]
    hq, hkv, d, page = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"], cfg["page_size"]
    assert d == 64 and hq % hkv == 0
    qkv = data["qkv"].reshape(B * L, -1)
    if qkv.stride(1) != 1:
        qkv = qkv.contiguous()
    device = qkv.device
    page_table = data["page_table"]
    capacity = page_table.shape[1] * page
    if plan is None:
        plan = _STATE["plans"].get(_plan_key(cfg)) or _default_plan(cfg, capacity)
    splits, bn, warps, stages = plan
    g = hq // hkv
    m_pad = max(16, triton.next_power_of_2(L * g))
    l_pad = max(16, triton.next_power_of_2(L))
    s_pad = triton.next_power_of_2(splits)
    sc = max(1, min(s_pad, 8192 // (m_pad * d)))
    out = torch.empty((B, L, hq * d), dtype=torch.bfloat16, device=device)
    if splits > 1:
        ws_o = torch.empty(B * hkv * splits * m_pad * d, dtype=torch.float32, device=device)
        ws_ml = torch.empty(B * hkv * splits * 2 * m_pad, dtype=torch.float32, device=device)
    else:
        ws_o = ws_ml = out
    rope = bool(cfg["rope_theta"])
    freq = _inv_freq(cfg["rope_theta"], device) if rope else data["k_scale"]
    q_scale = cfg["qk_scale_factor"] * cfg["sm_scale"] * LOG2E
    grid = (splits, hkv, B)
    _gated_attn_kernel[grid](
        qkv, data["k_cache"].view(torch.uint8), data["v_cache"].view(torch.uint8), page_table,
        data["seq_lens"], data["cache_loc"], freq, data["k_scale"], data["v_scale"],
        out, ws_o, ws_ml, _counters(device),
        page_table.stride(0), qkv.stride(0), q_scale, splits,
        HQ=hq, HKV=hkv, D=d, L=L, PAGE=page, WINDOW=cfg["window"], ROPE=rope,
        BLOCK_N=bn, M_PAD=m_pad, L_PAD=l_pad, ONE_SPLIT=splits == 1, S_PAD=s_pad, SC=sc, EPS=RMS_EPS,
        num_warps=warps, num_stages=stages,
    )
    return out


# E01's best v1 plans on the scored shapes (key: batch, q_len, Hq, Hkv, sliding, page).
V1_PLANS = {(1, 1, 16, 2, True, 1): (32, 64, 8, 2), (1, 1, 16, 2, False, 1): (128, 128, 4, 4),
            (16, 1, 16, 2, True, 1): (8, 128, 4, 2), (16, 1, 16, 2, False, 1): (12, 128, 4, 4),
            (32, 1, 16, 2, True, 1): (4, 128, 4, 2), (32, 1, 16, 2, False, 1): (6, 128, 4, 4),
            (1, 8, 16, 2, True, 1): (16, 64, 8, 2), (1, 8, 16, 2, False, 1): (64, 128, 4, 3),
            (16, 8, 16, 2, True, 1): (8, 64, 8, 2), (16, 8, 16, 2, False, 1): (12, 64, 4, 4),
            (32, 8, 16, 2, True, 1): (4, 64, 8, 2), (32, 8, 16, 2, False, 1): (6, 64, 4, 2)}


def _default_plan2(cfg, capacity):
    """v2 plan: (splits, BLOCK_N, num_warps, num_stages, qk_fp8, n_merge (0 = auto))."""
    pairs = cfg["batch"] * cfg["num_kv_heads"] // 2
    L = cfg["q_len"]
    if cfg["window"]:
        splits = max(1, min(32, 64 // pairs))
        plan = [splits, 64 if L > 1 else 128, 8 if L > 1 else 4, 2]
    else:
        splits = max(1, min(128, 256 // pairs))
        plan = [splits, 64 if L > 1 else 128, 8 if L > 1 else 4, 3]
    span = min(capacity, cfg["window"]) if cfg["window"] else capacity
    plan[0] = max(1, min(plan[0], triton.cdiv(span, plan[1])))
    return tuple(plan) + (False, 0)


def _merge_split(tr, splits, n_merge):
    """(N_MERGE, RG): N_MERGE programs each merge RG of the tr rows; powers of two."""
    if n_merge <= 0:
        rg = 65536 // (splits * 256)  # ~64 KB of partials per merging program
        rg = max(2, min(tr, 1 << max(0, rg.bit_length() - 1)))
        n_merge = tr // rg
    n_merge = max(1, min(n_merge, tr // 2, 1 << (splits.bit_length() - 1)))
    n_merge = 1 << (n_merge.bit_length() - 1)
    return n_merge, tr // n_merge


def _gated_attention2(data, plan=None):
    cfg = data["config"]
    B, L = cfg["batch"], cfg["q_len"]
    hq, hkv, d, page = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"], cfg["page_size"]
    assert d == 64 and hq % hkv == 0 and hkv % 2 == 0
    qkv = data["qkv"].reshape(B * L, -1)
    if qkv.stride(1) != 1:
        qkv = qkv.contiguous()
    device = qkv.device
    page_table = data["page_table"]
    if plan is None:
        plan = _default_plan2(cfg, page_table.shape[1] * page)
    splits, bn, warps, stages, qk_fp8, n_merge = plan
    g = hq // hkv
    m_pad = max(16, triton.next_power_of_2(L * g))
    l_pad = max(16, triton.next_power_of_2(L))
    s_pad = triton.next_power_of_2(splits)
    n_merge, rg = _merge_split(2 * L * g, splits, n_merge)
    sc = max(1, min(s_pad, 8192 // (rg * d)))
    out = torch.empty((B, L, hq * d), dtype=torch.bfloat16, device=device)
    if splits > 1:
        ws_o = torch.empty(B * hkv * splits * m_pad * d, dtype=torch.float32, device=device)
        ws_ml = torch.empty(B * hkv * splits * 2 * m_pad, dtype=torch.float32, device=device)
    else:
        ws_o = ws_ml = out
    rope = bool(cfg["rope_theta"])
    freq = _inv_freq(cfg["rope_theta"], device) if rope else data["k_scale"]
    q_scale = cfg["qk_scale_factor"] * cfg["sm_scale"] * LOG2E
    split_axis0 = os.environ.get("TRITON_INTERPRET") != "1"
    grid = (splits, hkv // 2, B) if split_axis0 else (B, hkv // 2, splits)
    _attn2_kernel[grid](
        qkv, data["k_cache"].view(torch.uint8), data["v_cache"].view(torch.uint8), page_table,
        data["seq_lens"], data["cache_loc"], freq, data["k_scale"], data["v_scale"],
        out, ws_o, ws_ml, _counters(device),
        page_table.stride(0), qkv.stride(0), q_scale, splits,
        HQ=hq, HKV=hkv, D=d, L=L, PAGE=page, WINDOW=cfg["window"], ROPE=rope,
        BLOCK_N=bn, M_PAD=m_pad, L_PAD=l_pad, ONE_SPLIT=splits == 1, S_PAD=s_pad, SC=sc,
        N_MERGE=n_merge, RG=rg, QK_FP8=bool(qk_fp8), EPS=RMS_EPS, SPLIT_AXIS0=split_axis0,
        num_warps=warps, num_stages=stages,
    )
    return out


def _run(data, choice=None):
    """choice: ("v1", plan) or ("v2", plan); default: the tuned/hardcoded plan for this shape."""
    if choice is None:
        key = _plan_key(data["config"])
        if _STATE.get("v1_only"):
            choice = ("v1", V1_PLANS.get(key))
        else:
            choice = _STATE["plans"].get(key, ("v2", None))
    kind, plan = choice
    return _gated_attention(data, plan) if kind == "v1" else _gated_attention2(data, plan)


# ------------------------------------------------------------ SGLang's path (dev fallback / timing)

_SGL = {}


def _sglang_kernel_fn(data, fa3_only=False):
    """baseline.py's kernel_fn (SGLang's FA3 path), for timing comparisons and as a fallback."""
    if not _SGL:
        from sgl_kernel.flash_attn import flash_attn_with_kvcache
        from sglang.kernels.ops.kvcache.kvcache import store_cache
        from sglang.kernels.ops.muse_spark_v12.fused_qk_norm import FusedQKNorm
        from sglang.kernels.ops.muse_spark_v12.norm_gate import rms_norm_gate
        _SGL.update(fa=flash_attn_with_kvcache, store=store_cache, norm=FusedQKNorm, gate=rms_norm_gate,
                    norms={}, rope={})
    cfg = data["config"]
    batch, length = cfg["batch"], cfg["q_len"]
    hq, hkv, d = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"]
    tokens = batch * length
    qkv = data["qkv"].view(tokens, -1)
    device = qkv.device
    key = (hq, hkv, d)
    if key not in _SGL["norms"]:
        _SGL["norms"][key] = _SGL["norm"](head_dim=d, num_q_heads=hq, num_kv_heads=hkv, eps=RMS_EPS)
    norm = _SGL["norms"][key]
    window = cfg["window"]
    k_cache, v_cache = data["k_cache"], data["v_cache"]
    scaled = cfg["kv_scale"] != 1.0
    if fa3_only:
        q = data["_q_fp8"]
    else:
        if cfg["rope_theta"]:
            theta = cfg["rope_theta"]
            cache = _SGL["rope"].get(theta)
            if cache is None:
                inv_freq = 1.0 / (theta ** (torch.arange(0, d, 2, dtype=torch.float, device=device) / d))
                freqs = torch.einsum("i,j -> ij", torch.arange(1 << 21, dtype=torch.float, device=device), inv_freq)
                cache = _SGL["rope"][theta] = torch.cat((freqs.cos(), freqs.sin()), dim=-1)
            q, k = norm(qkv, data["positions"], cache)
        else:
            q, k = norm(qkv)
        v = qkv[:, (hq + hkv) * d:(hq + 2 * hkv) * d]
        k = k.reshape(tokens, hkv * d)
        if scaled:
            k, v = k / data["k_scale"], v / data["v_scale"]
        _SGL["store"](k.to(torch.float8_e4m3fn).view(torch.uint8), v.to(torch.float8_e4m3fn).view(torch.uint8),
                      k_cache.view(-1, hkv * d).view(torch.uint8), v_cache.view(-1, hkv * d).view(torch.uint8),
                      data["cache_loc"], reserved_skip_index=-1)
        q = q.view(tokens, hq, d).to(torch.float8_e4m3fn)
    descale = {}
    if scaled:
        descale = dict(k_descale=data["k_scale"].reshape(1, 1).expand(batch, hkv),
                       v_descale=data["v_scale"].reshape(1, 1).expand(batch, hkv))
    out = _SGL["fa"](
        q=q, k_cache=k_cache, v_cache=v_cache, page_table=data["page_table"],
        cache_seqlens=data["cache_seqlens"], cu_seqlens_q=data["cu_seqlens_q"], max_seqlen_q=length,
        softmax_scale=cfg["sm_scale"] * cfg["qk_scale_factor"], causal=True,
        window_size=(window - 1, 0) if window else (-1, -1),
        scheduler_metadata=data["scheduler_metadata"], **descale)
    if isinstance(out, tuple):
        out = out[0]
    if fa3_only:
        return out
    gate = qkv[:, (hq + 2 * hkv) * d:]
    o = _SGL["gate"](out.reshape(tokens, hq * d).to(torch.bfloat16), gate, None, head_dim=d, eps=RMS_EPS,
                     has_norm=True)
    return o.view(batch, length, hq * d)


# ---------------------------------------------------------------------------------- the interface

def kernel_fn(data: Inputs) -> torch.Tensor:
    """Normalize the queries and new keys (scaleless RMSNorm, queries also times
    qk_scale_factor), apply RoPE on sliding-window layers, write the block's keys and values
    into the FP8 cache at positions seq_lens[b] .. seq_lens[b] + L - 1, attend (each token sees
    the cache and the block's tokens up to itself), then return rmsnorm(attention) *
    sigmoid(gate) as bfloat16 [B, L, Hq*64]."""
    if _STATE["fallback"]:
        return _sglang_kernel_fn(data)
    return _run(data)


# ---------------------------------------------------------------- dev harness (runs at import)

HEADS = {"tp8": (16, 2), "dp": (128, 16)}
SOFT_C2 = {"sliding": (0.3, 0.75), "full": (0.5, 0.62)}


def _p(msg):
    print("OKC| " + msg, flush=True)


def _gen_inputs(batch, ctx, heads, layer, q_len=1, spread="fixed", dist="normal", page=64, kv_scale=1.0,
                seed=0, sched=False):
    dev = "cuda"
    gen = torch.Generator(device=dev).manual_seed(seed)
    hq, hkv = HEADS[heads]
    D = 64
    if spread == "fixed":
        seq, longest = torch.full((batch,), ctx, dtype=torch.int64, device=dev), ctx
    elif spread == "agentic":
        longest = math.ceil(ctx * 1.075)
        u = torch.rand((batch,), generator=gen, device=dev)
        seq = (ctx * (1 + 0.075 * (2 * u - 1))).long().clamp(1, longest)
    else:
        longest = 4 * ctx
        z = torch.randn((batch,), generator=gen, device=dev)
        seq = (ctx * torch.exp(z - 0.5)).clamp(16, 4 * ctx).long()
    pages_per = (seq + q_len + page - 1) // page
    max_pages = (longest + q_len + page - 1) // page
    total = batch * max_pages
    perm = torch.randperm(total, generator=gen, device=dev).to(torch.int32)
    page_table = torch.full((batch, max_pages), -1, dtype=torch.int32, device=dev)
    offsets = (torch.cumsum(pages_per, 0) - pages_per).tolist()
    for b, n in enumerate(pages_per.tolist()):
        page_table[b, :n] = perm[offsets[b]:offsets[b] + n]
    shape = (total, page, hkv, D)
    k_cache = torch.empty(shape, dtype=torch.float8_e4m3fn, device=dev)
    v_cache = torch.empty(shape, dtype=torch.float8_e4m3fn, device=dev)
    mix = None
    if dist == "soft":
        u = torch.randn((hkv, D), generator=gen, device=dev)
        u = u * torch.rsqrt(u.pow(2).mean(-1, keepdim=True))
        lo, hi = SOFT_C2[layer]
        c2 = lo + (hi - lo) * torch.rand((hkv, 1), generator=gen, device=dev)
        mix = (c2.sqrt() * u, (1 - c2).sqrt())
    for dst, keys in ((k_cache, True), (v_cache, False)):
        flat = dst.view(-1, hkv, D)
        chunk = max(1, (1 << 26) // (hkv * D))
        for at in range(0, flat.shape[0], chunk):
            n = min(chunk, flat.shape[0] - at)
            x = torch.randn((n, hkv, D), generator=gen, device=dev)
            if keys and mix is not None:
                x = mix[0] + mix[1] * x
            flat[at:at + n] = (x / kv_scale).to(torch.float8_e4m3fn)
    q = (2 * torch.randn((batch, q_len, hq, D), generator=gen, device=dev)).to(torch.bfloat16)
    k_new = (2 * torch.randn((batch, q_len, hkv, D), generator=gen, device=dev)).to(torch.bfloat16)
    v_new = torch.randn((batch, q_len, hkv, D), generator=gen, device=dev).to(torch.bfloat16)
    gate = torch.randn((batch, q_len, hq * D), generator=gen, device=dev).to(torch.bfloat16)
    qkv = torch.cat([q.flatten(2), k_new.flatten(2), v_new.flatten(2), gate], -1)
    positions = (seq[:, None] + torch.arange(q_len, device=dev)).reshape(-1)
    pos = positions.view(batch, q_len)
    cache_loc = (torch.gather(page_table.long(), 1, pos // page) * page + pos % page).reshape(-1)
    cache_seqlens = (seq + q_len).to(torch.int32)
    cu_seqlens_q = torch.arange(0, batch * q_len + 1, q_len, dtype=torch.int32, device=dev)
    window = 2048 if layer == "sliding" else 0
    sched_md = None
    if sched and layer == "full" and q_len == 1:
        try:
            from sgl_kernel.flash_attn import get_scheduler_metadata
            sched_md = get_scheduler_metadata(
                batch_size=batch, max_seqlen_q=1, max_seqlen_k=int(cache_seqlens.max()), num_heads=hq,
                num_heads_k=hkv, headdim=D, cache_seqlens=cache_seqlens, qkv_dtype=torch.float8_e4m3fn,
                cu_seqlens_q=cu_seqlens_q, page_size=page, causal=True, num_splits=0)
        except Exception as e:  # noqa
            _p(f"sched md failed: {type(e).__name__} {str(e)[:100]}")
    return {
        "qkv": qkv, "positions": positions, "cache_loc": cache_loc, "cache_seqlens": cache_seqlens,
        "cu_seqlens_q": cu_seqlens_q, "scheduler_metadata": sched_md, "k_cache": k_cache, "v_cache": v_cache,
        "k_scale": torch.tensor(kv_scale, dtype=torch.float32, device=dev),
        "v_scale": torch.tensor(kv_scale, dtype=torch.float32, device=dev),
        "page_table": page_table, "seq_lens": seq.to(torch.int32),
        "config": {"batch": batch, "q_len": q_len, "num_q_heads": hq, "num_kv_heads": hkv, "head_dim": D,
                   "page_size": page, "window": window, "rope_theta": 500000.0 if window else 0.0,
                   "qk_scale_factor": 5.4730064863875, "sm_scale": 0.125, "kv_scale": kv_scale},
    }


def _rms_t(x):
    x = x.float()
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + RMS_EPS)


def _rope_t(x, pos, theta):
    inv_freq = 1.0 / (theta ** (torch.arange(0, 64, 2, device=x.device).float() / 64))
    ang = pos.float()[..., None] * inv_freq
    cos, sin = ang.cos().unsqueeze(-2), ang.sin().unsqueeze(-2)
    even, odd = x[..., 0::2], x[..., 1::2]
    return torch.stack([even * cos - odd * sin, even * sin + odd * cos], -1).flatten(-2)


def _torch_ref(data, q_fp8=False):
    """The spec in plain PyTorch, attending the cache as it is after our kernel ran (its own
    new entries included). Returns (out fp32 [B, L, Hq*64], expected new k, v as FP8)."""
    cfg = data["config"]
    B, L, hq, hkv = cfg["batch"], cfg["q_len"], cfg["num_q_heads"], cfg["num_kv_heads"]
    D, page, W, g = 64, cfg["page_size"], cfg["window"], hq // hkv
    q_in, k_in, v_in, gate = data["qkv"].split([hq * D, hkv * D, hkv * D, hq * D], -1)
    q_in, k_in, v_in = q_in.reshape(B, L, hq, D), k_in.reshape(B, L, hkv, D), v_in.reshape(B, L, hkv, D)
    pos = data["seq_lens"].long()[:, None] + torch.arange(L, device=q_in.device)
    q, k = _rms_t(q_in) * cfg["qk_scale_factor"], _rms_t(k_in)
    if cfg["rope_theta"]:
        q, k = _rope_t(q, pos, cfg["rope_theta"]), _rope_t(k, pos, cfg["rope_theta"])
    if q_fp8:
        q = (q / cfg["qk_scale_factor"]).to(torch.float8_e4m3fn).float() * cfg["qk_scale_factor"]
    else:
        q = q.to(torch.bfloat16).float()
    ks, vs = data["k_scale"], data["v_scale"]
    k8, v8 = (k / ks).to(torch.float8_e4m3fn), (v_in.float() / vs).to(torch.float8_e4m3fn)
    kf, vf = data["k_cache"].view(-1, hkv, D), data["v_cache"].view(-1, hkv, D)
    out = torch.empty((B, L, hq, D), device=q.device)
    seqs = data["seq_lens"].tolist()
    for b in range(B):
        n = seqs[b] + L
        t = torch.arange(n, device=q.device)
        rows = data["page_table"][b].long()[t // page] * page + t % page
        keys, vals = kf[rows].float() * ks, vf[rows].float() * vs
        for jx in range(L):
            p = seqs[b] + jx
            st = max(0, p - W + 1) if W else 0
            att = torch.einsum("kgd,tkd->kgt", q[b, jx].view(hkv, g, D), keys[st:p + 1]) * cfg["sm_scale"]
            out[b, jx] = torch.einsum("kgt,tkd->kgd", att.softmax(-1), vals[st:p + 1]).reshape(hq, D)
    out = _rms_t(out) * torch.sigmoid(gate.float()).view(B, L, hq, D)
    return out.reshape(B, L, hq * D), k8, v8


def _errs(out, ref):
    out, ref = out.float(), ref.float()
    diff = out - ref
    err = float(diff.norm() / ref.norm().clamp(min=1e-12))
    rd = diff.reshape(-1, ref.shape[-1]).norm(dim=-1)
    rr = ref.reshape(-1, ref.shape[-1]).norm(dim=-1)
    worst = float((rd / torch.maximum(rr, 0.1 * rr.mean())).max())
    return err, worst, bool(torch.isfinite(out).all())


SELF_CHECKS = [
    dict(batch=1, ctx=10, heads="tp8", layer="sliding"),
    dict(batch=3, ctx=2047, heads="tp8", layer="sliding"),
    dict(batch=5, ctx=5000, heads="tp8", layer="sliding", q_len=8, spread="mixed", page=1),
    dict(batch=4, ctx=3000, heads="tp8", layer="full"),
    dict(batch=8, ctx=8192, heads="dp", layer="full", spread="mixed"),
    dict(batch=2, ctx=100000, heads="tp8", layer="full", q_len=8, page=1),
    dict(batch=3, ctx=4000, heads="tp8", layer="sliding", q_len=8, page=1, kv_scale=0.015625),
    dict(batch=2, ctx=9000, heads="tp8", layer="full", kv_scale=0.015625),
    dict(batch=2, ctx=20000, heads="dp", layer="full", q_len=8, dist="soft"),
    dict(batch=1, ctx=80000, heads="tp8", layer="sliding", page=1, dist="soft"),
    dict(batch=1, ctx=80000, heads="tp8", layer="full", q_len=8, page=1, dist="soft"),
    dict(batch=16, ctx=80000, heads="tp8", layer="sliding", q_len=8, page=1, spread="agentic", dist="soft"),
]


def _validate(data, choice):
    """Run choice twice on data, compare with the PyTorch spec using the judge's bound.
    Returns (ok, err, bound, worst_row, key_err, value_err)."""
    out = None
    for _ in range(2):  # twice: the split counters must reset between calls
        out = _run(data, choice)
    torch.cuda.synchronize()
    ref, k8, v8 = _torch_ref(data)
    ref8 = _torch_ref(data, q_fp8=True)[0]
    e8 = float((ref8 - ref).norm() / ref.norm())
    bound = min(0.15, max(0.03, 2.5 * e8 + 0.015))
    hkv = data["config"]["num_kv_heads"]
    slots = data["cache_loc"]
    got_k = data["k_cache"].view(-1, hkv, 64)[slots].float()
    got_v = data["v_cache"].view(-1, hkv, 64)[slots].float()
    ek = float((got_k - k8.reshape(-1, hkv, 64).float()).norm() / k8.float().norm())
    ev = float((got_v - v8.reshape(-1, hkv, 64).float()).norm() / v8.float().norm())
    err, worst, finite = _errs(out.to(torch.bfloat16), ref.to(torch.bfloat16))
    # Our own margin: half the judge's bound overall, and the per-row bound.
    ok = finite and err < 0.5 * bound and worst < 2.5 * bound and ek < 0.04 and ev < 0.04
    return ok, err, bound, worst, ek, ev


FP8_CHECKS = (2, 5, 8, 10, 11)


def _self_check():
    ok_all, ok_fp8 = True, True
    runs = [(i, ("v2", None)) for i in range(len(SELF_CHECKS))]
    for i in FP8_CHECKS:
        runs.append((i, ("v2fp8", None)))
    for i, choice in runs:
        case = SELF_CHECKS[i]
        data = _gen_inputs(seed=100 + i, **case)
        if choice[0] == "v2fp8":
            p = _default_plan2(data["config"], data["page_table"].shape[1] * data["config"]["page_size"])
            choice = ("v2", p[:4] + (True, 0))
        try:
            ok, err, bound, worst, ek, ev = _validate(data, choice)
        except Exception as e:  # noqa
            ok, err, bound, worst, ek, ev = False, -1, -1, -1, -1, -1
            _p(f"selfcheck {i} EXC {type(e).__name__}: {str(e)[:300]}")
        tag = "fp8" if choice[1] else "f16"
        if tag == "fp8":
            ok_fp8 &= ok
        else:
            ok_all &= ok
        _p(f"chk{i}{tag} {'ok' if ok else 'FAIL'} err {err:.2e}/{bound:.3f} row {worst:.2e} k {ek:.0e} v {ev:.0e}")
        del data
    torch.cuda.empty_cache()
    _STATE["no_fp8"] = not ok_fp8
    return ok_all


def _bench_us(fn, flush, reps=25):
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


SCORED = [(b, L, layer) for L in (1, 8) for b in (1, 16, 32) for layer in ("sliding", "full")]


def _split_opts2(cfg):
    pairs = cfg["batch"] * cfg["num_kv_heads"] // 2
    if cfg["window"]:
        targets, cap = (16, 32, 64, 128), 64
    else:
        targets, cap = (64, 128, 256, 384, 512), 256
    return sorted({max(1, min(cap, t // pairs)) for t in targets})


def _sweep(t0, flush):
    _p("shape: sgl | v1(E01 plan) | v2 splits sweep (S/bn) | v2 variants | chosen (harness us ~ judge + 4..8)")
    for (B, L, layer) in SCORED:
        if time.time() - t0 > HARNESS_BUDGET_S:
            _p("budget hit, stop sweep")
            break
        spread = "fixed" if B == 1 else "agentic"
        data = _gen_inputs(B, 80000, "tp8", layer, q_len=L, spread=spread, page=1, seed=7, sched=True, dist="soft")
        cfg = data["config"]
        cap = data["page_table"].shape[1]
        key = _plan_key(cfg)
        name = f"{'dec' if L == 1 else 'ver'}{B} {layer[:5]}"
        res = {}

        def bench(choice):
            if choice in res or time.time() - t0 > HARNESS_BUDGET_S:
                return
            try:
                res[choice] = _bench_us(lambda: _run(data, choice), flush)
            except Exception as e:  # noqa
                _p(f"{name} {choice} EXC {type(e).__name__}: {str(e)[:200]}")

        try:
            sgl = _bench_us(lambda: _sglang_kernel_fn(data), flush)
        except Exception as e:  # noqa
            sgl = -1.0
            _p(f"{name}: sglang timing EXC {type(e).__name__}: {str(e)[:200]}")
        v1 = ("v1", V1_PLANS[key])
        bench(v1)
        base = _default_plan2(cfg, cap)
        for sp in _split_opts2(cfg):
            bn = base[1]
            if layer == "sliding":
                bn = min(bn, max(16, 1 << ((2048 // sp).bit_length() - 1)))
            bench(("v2", (sp, bn) + base[2:]))
        v2s = [c for c in res if c[0] == "v2"]
        line1 = " ".join(f"{c[1][0]}/{c[1][1]}={res[c]:.1f}" for c in sorted(v2s, key=lambda c: c[1][0]))
        if v2s:
            sp, bn, nw, ns, f8, nm = min(v2s, key=res.get)[1]
            variants = [(sp, bn, nw, ns, True, nm), (sp, bn, 4 if nw == 8 else 8, ns, f8, nm),
                        (sp, bn, nw, ns + 1, f8, nm), (sp, 64 if bn == 128 else 128, nw, ns, f8, nm)]
            tr = 2 * L * 8
            n_auto = _merge_split(tr, sp, 0)[0]
            if sp > 1:
                variants.append((sp, bn, nw, ns, f8, max(1, n_auto // 4)))
                if n_auto * 4 <= min(tr // 2, sp):
                    variants.append((sp, bn, nw, ns, f8, n_auto * 4))
            for v in variants:
                if not (v[4] and _STATE.get("no_fp8")):
                    bench(("v2", v))
            line2 = " ".join(
                f"{'f8' if v[4] else ''}w{v[2]}s{v[3]}b{v[1]}m{_merge_split(tr, v[0], v[5])[0]}={res[('v2', v)]:.1f}"
                for v in variants if ('v2', v) in res)
        else:
            line2 = ""
        chosen, err, bound = None, -1.0, -1.0
        for c in sorted(res, key=res.get):
            try:
                ok, err, bound, worst, ek, ev = _validate(data, c)
            except Exception as e:  # noqa
                ok, err, bound = False, -1, -1
                _p(f"{name} validate EXC {type(e).__name__}: {str(e)[:200]}")
            if ok:
                chosen = c
                break
            _p(f"{name} {c} failed validation: err {err:.3e} bound {bound:.3f}")
        if chosen is not None:
            _STATE["plans"][key] = chosen
        v1t = res.get(v1, -1.0)
        _p(f"{name}: sgl {sgl:.1f} | v1 {v1t:.1f} | {line1} | {line2} | {chosen}={res.get(chosen, -1):.1f}"
           f" err {err:.2e}/{bound:.3f}")
        del data
        torch.cuda.empty_cache()


def _dev_harness():
    t0 = time.time()
    props = torch.cuda.get_device_properties(0)
    import importlib.util as iu
    libs = [m for m in ("flashinfer", "sgl_kernel", "flash_attn", "flash_attn_interface", "deep_gemm", "tilelang",
                        "cutlass", "cuda.bindings", "triton_kernels") if iu.find_spec(m.split(".")[0]) is not None]
    _p(f"pid {os.getpid()} torch {torch.__version__} triton {triton.__version__} cuda {torch.version.cuda} "
       f"{props.name} sms {props.multi_processor_count} libs {libs}")
    ok = _self_check()
    _p(f"selfcheck {'PASS' if ok else 'FAIL -> fallback to E01 v1 kernel'} at {time.time() - t0:.0f}s")
    if not ok:
        _STATE["v1_only"] = True
        return
    flush = torch.empty(512 << 20, dtype=torch.uint8, device="cuda")
    _sweep(t0, flush)
    del flush
    torch.cuda.empty_cache()
    _p(f"PLANS {_STATE['plans']}")
    _p(f"harness done in {time.time() - t0:.0f}s")


if torch.cuda.is_available():
    try:
        _counters("cuda")
        _inv_freq(500000.0, torch.device("cuda", torch.cuda.current_device()))
        if DEV_HARNESS:
            _dev_harness()
    except Exception as e:  # noqa
        _p(f"harness EXC {type(e).__name__}: {str(e)[:500]}")
        traceback.print_exc(limit=4, file=sys.stdout)
