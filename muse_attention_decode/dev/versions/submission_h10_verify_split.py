# okc: problem=muse_attention_decode
"""Gated attention decode in one fused Triton kernel.

One launch does the whole step that SGLang runs as ~7 kernels (FusedQKNorm, two FP8 casts,
store_cache, the query cast, FA3 and rms_norm_gate).

grid (splits, kv-head groups, requests); a group is HPC kv heads (1, or 2 adjacent heads, whose
64-byte halves make up one 128-byte cache row). Each program:
- RMS-normalizes (and on sliding layers ropes) the group's queries for the block's L tokens into
  one [rows, HPC*64] tile, each row nonzero only in its own head's 64 columns, so one dot against
  [keys, HPC*64] cache rows gives every row its own head's logits ("block-diagonal" queries);
- split 0 also normalizes/ropes the block's new keys, stores them and the new values to the FP8
  cache at cache_loc, and attends them straight from registers (causal inside the block), so no
  program reads a cache row another program writes;
- runs an online softmax over its share of the cached keys (page-table gathers, E4M3 -> FP16,
  tensor-core dots with FP32 accumulation, P rounded to FP16);
- with several splits, stores its partial (O, max, sum); the last N_MERGE splits of the group
  each wait for all splits to arrive (atomic counter), merge a slice of the rows, and apply the
  per-head RMSNorm and sigmoid(gate), storing BF16.
"""

import os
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
COUNTERS = 1 << 16

_STATE = {"freq": {}, "cnt": None}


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
def _qk(q, k_u8, scale, QK_FP8: tl.constexpr):
    k8 = k_u8.to(tl.float8e4nv, bitcast=True)
    if QK_FP8:
        sc = tl.dot(q, tl.trans(k8)) * scale
    else:
        sc = tl.dot(q, tl.trans(k8.to(tl.float16)))
    return sc


@triton.jit
def _exp2_h2(x):
    """2^x on FP16 pairs (ex2.approx.f16x2): half the MUFU work of FP32 exp2. P is rounded to FP16
    for the PV dot anyway, and the row sums add up the same rounded values."""
    return tl.inline_asm_elementwise("ex2.approx.f16x2 $0, $1;", "=r,r", [x.to(tl.float16)],
                                     dtype=tl.float16, is_pure=True, pack=2)


@triton.jit
def _online(sc, vis, v16, m_i, l_i, acc, EXP16: tl.constexpr = False):
    sc = tl.where(vis, sc, float("-inf"))
    m_new = tl.maximum(m_i, tl.max(sc, 1))
    alpha = tl.exp2(m_i - m_new)
    if EXP16:
        p16 = _exp2_h2(sc - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p16.to(tl.float32), 1)
    else:
        p = tl.exp2(sc - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        p16 = p.to(tl.float16)
    acc = acc * alpha[:, None] + tl.dot(p16, v16)
    return m_new, l_i, acc


@triton.jit
def _online_nomask(sc, v16, m_i, l_i, acc, LAZY: tl.constexpr):
    """Online-softmax step for a block with no masked keys. LAZY: keep the running max unless
    some row's max grew by more than 8 (log2 units), so most blocks skip the rescale of acc;
    P then stays below 2^8, well inside FP16."""
    m_blk = tl.max(sc, 1)
    if LAZY:
        m_new = tl.maximum(m_i, m_blk)
        if tl.max(m_new - m_i, 0) > 8.0:
            alpha = tl.exp2(m_i - m_new)
            l_i = l_i * alpha
            acc = acc * alpha[:, None]
            m_i = m_new
        p = tl.exp2(sc - m_i[:, None])
        l_i = l_i + tl.sum(p, 1)
        acc = acc + tl.dot(p.to(tl.float16), v16)
    else:
        m_new = tl.maximum(m_i, m_blk)
        alpha = tl.exp2(m_i - m_new)
        p = tl.exp2(sc - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.float16), v16)
        m_i = m_new
    return m_i, l_i, acc


@triton.jit
def _norm_rope(ptr, own, pos_f, freq_ptr, dc, sgn, D: tl.constexpr, ROPE: tl.constexpr, EPS: tl.constexpr):
    """Rows of ptr (masked to `own`), roped at pos_f; returns (x, 1/rms(x))."""
    x = tl.load(ptr + dc[None, :], mask=own, other=0.0).to(tl.float32)
    inv = tl.rsqrt(tl.sum(x * x, 1) / D + EPS)
    if ROPE:
        freq = tl.load(freq_ptr + dc // 2)
        x_sw = tl.load(ptr + (dc ^ 1)[None, :], mask=own, other=0.0).to(tl.float32)
        c, sn = _cos_sin(pos_f[:, None] * freq[None, :])
        x = x * c + sgn[None, :] * x_sw * sn
    return x, inv


@triton.jit
def _finish(a, gp, op, own, D: tl.constexpr, EPS: tl.constexpr):
    a = tl.where(own, a, 0.0)
    r_inv = tl.rsqrt(tl.sum(a * a, 1) / D + EPS)
    gt = tl.load(gp, mask=own, other=0.0).to(tl.float32)
    tl.store(op, (a * r_inv[:, None] * tl.sigmoid(gt)).to(tl.bfloat16), mask=own)


@triton.jit
def _attn_kernel(
    qkv_ptr, kc_ptr, vc_ptr, pt_ptr, seq_ptr, loc_ptr, freq_ptr, ks_ptr, vs_ptr,
    out_ptr, ws_o_ptr, ws_ml_ptr, cnt_ptr,
    pt_stride, qkv_stride, q_scale, n_splits,
    HQ: tl.constexpr, HKV: tl.constexpr, D: tl.constexpr, L: tl.constexpr,
    PAGE: tl.constexpr, WINDOW: tl.constexpr, ROPE: tl.constexpr, HPC: tl.constexpr,
    BLOCK_N: tl.constexpr, M_PAD: tl.constexpr, L_PAD: tl.constexpr,
    ONE_SPLIT: tl.constexpr, S_PAD: tl.constexpr, SC: tl.constexpr,
    N_MERGE: tl.constexpr, RG: tl.constexpr, QK_FP8: tl.constexpr, Q_PARTS: tl.constexpr, EPS: tl.constexpr,
    SPLIT_AXIS0: tl.constexpr, EXP16: tl.constexpr, LAZY: tl.constexpr,
):
    G: tl.constexpr = HQ // HKV
    M: tl.constexpr = L * G            # real rows per kv head
    TR_ALL: tl.constexpr = HPC * M     # real rows of the kv-head group
    TR: tl.constexpr = (TR_ALL + Q_PARTS - 1) // Q_PARTS  # rows owned by this query part
    KW: tl.constexpr = HPC * D         # width of the group's slice of a cache row
    if SPLIT_AXIS0:
        s = tl.program_id(0)
        b = tl.program_id(2)
    else:  # Triton's CPU interpreter runs axis 0 outermost; the merge needs splits innermost
        s = tl.program_id(2)
        b = tl.program_id(0)
    qg = tl.program_id(1)
    hg = qg // Q_PARTS
    qpart = qg % Q_PARTS
    h0 = hg * HPC

    seq = tl.load(seq_ptr + b)
    ks = tl.load(ks_ptr)
    vs = tl.load(vs_ptr)
    qs = q_scale * ks

    # Query rows: (kv head hh of the group, token j, query head g); columns: the group's KW.
    rows = tl.arange(0, M_PAD)
    all_rows = qpart * TR + rows
    row_ok = all_rows < TR_ALL
    hh = all_rows // M
    j = (all_rows % M) // G
    head = (h0 + hh) * G + (all_rows % M) % G
    tok = (b * L + j).to(tl.int64)
    c = tl.arange(0, KW)
    dc = c % D
    own = row_ok[:, None] & ((c // D)[None, :] == hh[:, None])
    sgn = tl.where(dc % 2 == 0, -1.0, 1.0)
    pos_j = seq + j
    q, q_inv = _norm_rope(qkv_ptr + tok[:, None] * qkv_stride + head[:, None] * D, own, pos_j.to(tl.float32),
                          freq_ptr, dc, sgn, D, ROPE, EPS)
    if QK_FP8:  # as FA3: the normalized query in E4M3; all scales applied to the logits
        qt = (q * q_inv[:, None]).to(tl.float8e4nv)
    else:       # every logit scale folded into an FP16 query
        qt = (q * (q_inv * qs)[:, None]).to(tl.float16)

    m_i = tl.full([M_PAD], -1.0e30, tl.float32)
    l_i = tl.zeros([M_PAD], tl.float32)
    acc = tl.zeros([M_PAD, KW], tl.float32)

    if s == 0:
        # The block's new keys/values: rows (kv head nh, token nj).
        n = tl.arange(0, L_PAD)
        nh = n // L
        nj = n % L
        n_ok = n < HPC * L
        ntok = (b * L + nj).to(tl.int64)
        nown = n_ok[:, None] & ((c // D)[None, :] == nh[:, None])
        nrow = qkv_ptr + ntok[:, None] * qkv_stride + (HQ + h0 + nh)[:, None] * D
        kn, k_inv = _norm_rope(nrow, nown, (seq + nj).to(tl.float32), freq_ptr, dc, sgn, D, ROPE, EPS)
        k8 = (kn * k_inv[:, None] / ks).to(tl.float8e4nv).to(tl.uint8, bitcast=True)
        vn = tl.load(nrow + HKV * D + dc[None, :], mask=nown, other=0.0).to(tl.float32)
        v8 = (vn / vs).to(tl.float8e4nv)
        loc = tl.load(loc_ptr + b * L + nj, mask=n_ok, other=0).to(tl.int64)
        coff = loc[:, None] * (HKV * D) + h0 * D + c[None, :]
        # Every query part needs the register-resident new K/V for causal attention, but only
        # part zero writes the identical cache rows.
        tl.store(kc_ptr + coff, k8, mask=nown & (qpart == 0))
        tl.store(vc_ptr + coff, v8.to(tl.uint8, bitcast=True), mask=nown & (qpart == 0))
        vis_new = (nh[None, :] == hh[:, None]) & (nj[None, :] <= j[:, None]) & n_ok[None, :]
        m_i, l_i, acc = _online(_qk(qt, k8, qs, QK_FP8), vis_new, v8.to(tl.float16), m_i, l_i, acc)

    # The cached keys this program covers: [lo, seq) in BLOCK_N blocks, shared out evenly.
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
    if WINDOW > 0:
        n_full = blk0  # sliding layers: every block masked (window edges)
    else:
        n_full = tl.minimum(tl.maximum((seq - lo) // BLOCK_N, blk0), blk1)  # blocks with no padding
    for blk in range(blk0, n_full):
        t = lo + blk * BLOCK_N + offs_n
        if PAGE == 1:
            row = tl.load(pt_row + t).to(tl.int64)
        else:
            row = tl.load(pt_row + t // PAGE).to(tl.int64) * PAGE + (t % PAGE)
        off = row[:, None] * (HKV * D) + h0 * D + c[None, :]
        kb = tl.load(kc_ptr + off)
        vb = tl.load(vc_ptr + off)
        m_i, l_i, acc = _online_nomask(_qk(qt, kb, qs, QK_FP8), vb.to(tl.float8e4nv, bitcast=True).to(tl.float16),
                                       m_i, l_i, acc, LAZY)
    for blk in range(n_full, blk1):
        t = lo + blk * BLOCK_N + offs_n
        t_ok = t < seq
        if PAGE == 1:
            row = tl.load(pt_row + t, mask=t_ok, other=0).to(tl.int64)
        else:
            pg = tl.load(pt_row + t // PAGE, mask=t_ok, other=0).to(tl.int64)
            row = pg * PAGE + (t % PAGE)
        off = row[:, None] * (HKV * D) + h0 * D + c[None, :]
        kb = tl.load(kc_ptr + off, mask=t_ok[:, None], other=0)
        vb = tl.load(vc_ptr + off, mask=t_ok[:, None], other=0)
        vis = t_ok[None, :]
        if WINDOW > 0:
            vis = vis & (t[None, :] > (pos_j - WINDOW)[:, None])
        m_i, l_i, acc = _online(_qk(qt, kb, qs, QK_FP8), vis,
                                vb.to(tl.float8e4nv, bitcast=True).to(tl.float16), m_i, l_i, acc, EXP16)

    gate_col = (HQ + 2 * HKV) * D
    if ONE_SPLIT:
        _finish(acc / l_i[:, None] * vs, qkv_ptr + tok[:, None] * qkv_stride + gate_col + head[:, None] * D + dc[None, :],
                out_ptr + tok[:, None] * (HQ * D) + head[:, None] * D + dc[None, :], own, D, EPS)
    else:
        grp = (b * (HKV // HPC) + hg) * Q_PARTS + qpart
        base = grp * n_splits
        idx = (base + s).to(tl.int64)
        # Partial O compacted to [M_PAD, D]: each row keeps its own head's columns.
        tl.store(ws_o_ptr + idx * (M_PAD * D) + rows[:, None] * D + dc[None, :], acc, mask=own,
                 cache_modifier=".cg")
        wm = ws_ml_ptr + idx * (2 * M_PAD) + rows
        tl.store(wm, m_i, mask=row_ok, cache_modifier=".cg")
        tl.store(wm + M_PAD, l_i, mask=row_ok, cache_modifier=".cg")
        tl.debug_barrier()
        tl.atomic_add(cnt_ptr + 2 * grp, 1, sem="release", scope="gpu")
        first = n_splits - N_MERGE
        if s >= first:
            # The last N_MERGE splits each merge RG rows once every split of the group has
            # arrived; they wait only on lower-numbered programs, which were dispatched first.
            x = (s - first) * RG + tl.arange(0, RG)
            x_ok = x < TR
            x_all = qpart * TR + x
            d = tl.arange(0, D)
            xj = (x_all % M) // G
            head_x = (h0 + x_all // M) * G + (x_all % M) % G
            tok_x = (b * L + xj).to(tl.int64)
            gp = qkv_ptr + tok_x[:, None] * qkv_stride + gate_col + head_x[:, None] * D + d[None, :]
            gt = tl.load(gp, mask=x_ok[:, None], other=0.0)  # issued before the wait
            seen = tl.atomic_add(cnt_ptr + 2 * grp, 0, sem="acquire", scope="gpu")
            while seen < n_splits:
                seen = tl.atomic_add(cnt_ptr + 2 * grp, 0, sem="acquire", scope="gpu")
            sp = tl.arange(0, S_PAD)
            sp_ok = sp < n_splits
            ml = ws_ml_ptr + (base + sp).to(tl.int64)[:, None] * (2 * M_PAD) + x[None, :]
            msk = sp_ok[:, None] & x_ok[None, :]
            ms = tl.load(ml, mask=msk, other=-1.0e30, cache_modifier=".cg")
            ls = tl.load(ml + M_PAD, mask=msk, other=0.0, cache_modifier=".cg")
            mg = tl.max(ms, 0)
            lg = tl.sum(tl.exp2(ms - mg[None, :]) * ls, 0)
            lg = tl.where(lg > 0, lg, 1.0)
            o = tl.zeros([RG, D], tl.float32)
            tile = (x[:, None] * D + d[None, :])[None, :, :]
            for c0 in range(0, n_splits, SC):
                spc = c0 + tl.arange(0, SC)
                okc = spc < n_splits
                gidx = (base + spc).to(tl.int64)
                mc = tl.load(ws_ml_ptr + gidx[:, None] * (2 * M_PAD) + x[None, :],
                             mask=okc[:, None] & x_ok[None, :], other=-1.0e30, cache_modifier=".cg")
                oc = tl.load(ws_o_ptr + (gidx * (M_PAD * D))[:, None, None] + tile,
                             mask=okc[:, None, None] & x_ok[None, :, None], other=0.0, cache_modifier=".cg")
                o += tl.sum(oc * tl.exp2(mc - mg[None, :])[:, :, None], 0)
            a = o / lg[:, None] * vs
            r_inv = tl.rsqrt(tl.sum(a * a, 1) / D + EPS)
            y = a * r_inv[:, None] * tl.sigmoid(gt.to(tl.float32))
            tl.store(out_ptr + tok_x[:, None] * (HQ * D) + head_x[:, None] * D + d[None, :], y.to(tl.bfloat16),
                     mask=x_ok[:, None])
            tl.debug_barrier()
            fin = tl.atomic_add(cnt_ptr + 2 * grp + 1, 1, sem="acq_rel", scope="gpu")
            if fin == N_MERGE - 1:
                tl.atomic_xchg(cnt_ptr + 2 * grp, 0)
                tl.atomic_xchg(cnt_ptr + 2 * grp + 1, 0)


@triton.jit
def _slide_kernel(
    qkv_ptr, kc_ptr, vc_ptr, pt_ptr, seq_ptr, loc_ptr, freq_ptr, ks_ptr, vs_ptr,
    out_ptr, ws_o_ptr, ws_ml_ptr, cnt_ptr,
    pt_stride, qkv_stride, q_scale,
    HQ: tl.constexpr, HKV: tl.constexpr, D: tl.constexpr, L: tl.constexpr,
    PAGE: tl.constexpr, WINDOW: tl.constexpr, SPLITS: tl.constexpr,
    BLOCK_N: tl.constexpr, M_PAD: tl.constexpr, L_PAD: tl.constexpr,
    S_PAD: tl.constexpr, SC: tl.constexpr, EPS: tl.constexpr,
):
    """Sliding-window layers: grid (SPLITS, Hkv, B), one BLOCK_N block of the window's cached
    keys per program, in straight-line code that issues every independent load before the first
    use (the step is a chain of dependent loads: seq_lens -> page table -> K/V rows). The last
    program to arrive for a (request, kv head) merges all partials in one pass."""
    G: tl.constexpr = HQ // HKV
    M: tl.constexpr = L * G
    s = tl.program_id(0)
    h = tl.program_id(1)
    b = tl.program_id(2)
    first = s == 0

    seq = tl.load(seq_ptr + b)
    lo = tl.maximum(seq - (WINDOW - 1), 0)
    t = lo + s * BLOCK_N + tl.arange(0, BLOCK_N)
    t_ok = t < seq
    pt_row = pt_ptr + b.to(tl.int64) * pt_stride
    if PAGE == 1:
        row = tl.load(pt_row + t, mask=t_ok, other=0).to(tl.int64)
    else:
        row = tl.load(pt_row + t // PAGE, mask=t_ok, other=0).to(tl.int64) * PAGE + (t % PAGE)

    # Independent loads: queries, gate, the block's new keys/values (split 0 only).
    rows = tl.arange(0, M_PAD)
    row_ok = rows < M
    j = rows // G
    head = h * G + rows % G
    tok = (b * L + j).to(tl.int64)
    d = tl.arange(0, D)
    qrow = qkv_ptr + tok[:, None] * qkv_stride + head[:, None] * D
    q = tl.load(qrow + d[None, :], mask=row_ok[:, None], other=0.0).to(tl.float32)
    q_sw = tl.load(qrow + (d ^ 1)[None, :], mask=row_ok[:, None], other=0.0).to(tl.float32)
    gt = tl.load(qrow + (HQ + 2 * HKV) * D + d[None, :], mask=row_ok[:, None], other=0.0)
    jj = tl.arange(0, L_PAD)
    n_ok = (jj < L) & first
    nrow = qkv_ptr + (b * L + jj).to(tl.int64)[:, None] * qkv_stride + (HQ + h) * D
    kn = tl.load(nrow + d[None, :], mask=n_ok[:, None], other=0.0).to(tl.float32)
    kn_sw = tl.load(nrow + (d ^ 1)[None, :], mask=n_ok[:, None], other=0.0).to(tl.float32)
    vn = tl.load(nrow + HKV * D + d[None, :], mask=n_ok[:, None], other=0.0).to(tl.float32)
    loc = tl.load(loc_ptr + b * L + jj, mask=n_ok, other=0).to(tl.int64)
    freq = tl.load(freq_ptr + d // 2)
    ks = tl.load(ks_ptr)
    vs = tl.load(vs_ptr)

    # The block's cached keys and values (depend on the page table).
    off = row[:, None] * (HKV * D) + h * D + d[None, :]
    kb = tl.load(kc_ptr + off, mask=t_ok[:, None], other=0).to(tl.float8e4nv, bitcast=True).to(tl.float16)
    vb = tl.load(vc_ptr + off, mask=t_ok[:, None], other=0).to(tl.float8e4nv, bitcast=True).to(tl.float16)

    sgn = tl.where(d % 2 == 0, -1.0, 1.0)
    pos_j = seq + j
    q_inv = tl.rsqrt(tl.sum(q * q, 1) / D + EPS)
    cq, sq = _cos_sin(pos_j.to(tl.float32)[:, None] * freq[None, :])
    q = q * cq + sgn[None, :] * q_sw * sq
    q16 = (q * (q_inv * (q_scale * ks))[:, None]).to(tl.float16)

    sc = tl.dot(q16, tl.trans(kb))
    vis = t_ok[None, :] & (t[None, :] > (pos_j - WINDOW)[:, None])
    sc = tl.where(vis, sc, float("-inf"))
    m_i = tl.maximum(tl.max(sc, 1), -1.0e30)
    p = tl.exp2(sc - m_i[:, None])
    l_i = tl.sum(p, 1)
    acc = tl.dot(p.to(tl.float16), vb)

    if first:
        k_inv = tl.rsqrt(tl.sum(kn * kn, 1) / D + EPS)
        ck, sk = _cos_sin((seq + jj).to(tl.float32)[:, None] * freq[None, :])
        kn = (kn * ck + sgn[None, :] * kn_sw * sk) * k_inv[:, None]
        k8 = (kn / ks).to(tl.float8e4nv)
        v8 = (vn / vs).to(tl.float8e4nv)
        coff = loc[:, None] * (HKV * D) + h * D + d[None, :]
        tl.store(kc_ptr + coff, k8.to(tl.uint8, bitcast=True), mask=n_ok[:, None])
        tl.store(vc_ptr + coff, v8.to(tl.uint8, bitcast=True), mask=n_ok[:, None])
        scn = tl.dot(q16, tl.trans(k8.to(tl.float16)))
        visn = (jj[None, :] <= j[:, None]) & n_ok[None, :]
        m_i, l_i, acc = _online(scn, visn, v8.to(tl.float16), m_i, l_i, acc)

    pair = b * HKV + h
    base = pair * SPLITS
    idx = (base + s).to(tl.int64)
    tl.store(ws_o_ptr + idx * (M_PAD * D) + rows[:, None] * D + d[None, :], acc, mask=row_ok[:, None],
             cache_modifier=".cg")
    tl.store(ws_ml_ptr + idx * (2 * M_PAD) + rows, m_i, mask=row_ok, cache_modifier=".cg")
    tl.store(ws_ml_ptr + idx * (2 * M_PAD) + M_PAD + rows, l_i, mask=row_ok, cache_modifier=".cg")
    tl.debug_barrier()
    done = tl.atomic_add(cnt_ptr + pair, 1, sem="acq_rel", scope="gpu")
    if done == SPLITS - 1:
        sp = tl.arange(0, S_PAD)
        ml = ws_ml_ptr + (base + sp).to(tl.int64)[:, None] * (2 * M_PAD) + rows[None, :]
        msk = (sp < SPLITS)[:, None] & row_ok[None, :]
        ms = tl.load(ml, mask=msk, other=-1.0e30, cache_modifier=".cg")
        ls = tl.load(ml + M_PAD, mask=msk, other=0.0, cache_modifier=".cg")
        mg = tl.max(ms, 0)
        lg = tl.sum(tl.exp2(ms - mg[None, :]) * ls, 0)
        lg = tl.where(lg > 0, lg, 1.0)
        o = tl.zeros([M_PAD, D], tl.float32)
        tile = (rows[:, None] * D + d[None, :])[None, :, :]
        for c0 in tl.static_range(0, SPLITS, SC):
            spc = c0 + tl.arange(0, SC)
            okc = spc < SPLITS
            gidx = (base + spc).to(tl.int64)
            mc = tl.load(ws_ml_ptr + gidx[:, None] * (2 * M_PAD) + rows[None, :],
                         mask=okc[:, None] & row_ok[None, :], other=-1.0e30, cache_modifier=".cg")
            oc = tl.load(ws_o_ptr + (gidx * (M_PAD * D))[:, None, None] + tile,
                         mask=okc[:, None, None] & row_ok[None, :, None], other=0.0, cache_modifier=".cg")
            o += tl.sum(oc * tl.exp2(mc - mg[None, :])[:, :, None], 0)
        tl.atomic_xchg(cnt_ptr + pair, 0)
        a = o / lg[:, None] * vs
        r_inv = tl.rsqrt(tl.sum(a * a, 1) / D + EPS)
        y = a * r_inv[:, None] * tl.sigmoid(gt.to(tl.float32))
        tl.store(out_ptr + tok[:, None] * (HQ * D) + head[:, None] * D + d[None, :], y.to(tl.bfloat16),
                 mask=row_ok[:, None])


# ---------------------------------------------------------------------------------- host side

def _counters(device):
    cnt = _STATE["cnt"]
    if cnt is None:
        cnt = _STATE["cnt"] = torch.zeros(COUNTERS, dtype=torch.int32, device=device)
    return cnt


def _inv_freq(theta, device):
    """inv_freq exactly as the reference builds it (fp32, on the device)."""
    key = (float(theta), str(device))
    f = _STATE["freq"].get(key)
    if f is None:
        f = 1.0 / (theta ** (torch.arange(0, 64, 2, device=device).float() / 64))
        _STATE["freq"][key] = f
    return f


def _plan_key(cfg):
    return (cfg["batch"], cfg["q_len"], cfg["num_q_heads"], cfg["num_kv_heads"], bool(cfg["window"]),
            cfg["page_size"])


# Tuned plans (hpc, splits, BLOCK_N, num_warps, num_stages, qk_fp8, n_merge (0 = auto)) for the
# scored shapes; key: (batch, q_len, Hq, Hkv, sliding, page_size).
# Measured on the H100 (H03, H04, H06, H07, H08).
PLANS = {
    (1, 1, 16, 2, True, 1): ("slide", (128, 8, 1)),
    (16, 1, 16, 2, True, 1): ("slide", (256, 8, 1)),
    (32, 1, 16, 2, True, 1): ("v3", (1, 8, 128, 4, 3, False, 0)),
    (1, 1, 16, 2, False, 1): ("v3", (2, 256, 32, 2, 6, False, 0)),
    (16, 1, 16, 2, False, 1): ("v3", (2, 32, 32, 2, 6, False, 8)),
    (32, 1, 16, 2, False, 1): ("v3", (2, 16, 32, 2, 6, False, 4)),
    (1, 8, 16, 2, True, 1): ("v3", (1, 64, 32, 8, 3, False, 0)),
    (16, 8, 16, 2, True, 1): ("v3", (1, 8, 64, 8, 3, False, 0)),
    (32, 8, 16, 2, True, 1): ("v3", (1, 4, 64, 8, 4, False, 0)),
    (1, 8, 16, 2, False, 1): ("v3", (1, 128, 64, 4, 3, False, 128)),
    (16, 8, 16, 2, False, 1): ("v3q", (1, 16, 32, 4, 6, False, 16)),
    (32, 8, 16, 2, False, 1): ("v3q", (1, 16, 64, 4, 5, False, 16)),
}


def _default_plan(cfg, capacity):
    L = cfg["q_len"]
    hpc = 2 if L == 1 else 1
    groups = cfg["batch"] * cfg["num_kv_heads"] // hpc
    if cfg["window"]:
        plan = [hpc, max(1, min(64, 64 // groups)), 64, 4 if L == 1 else 8, 2]
    else:
        plan = [hpc, max(1, min(128, 256 // groups)), 128 if L == 1 else 64, 4, 3]
    span = min(capacity, cfg["window"]) if cfg["window"] else capacity
    plan[1] = max(1, min(plan[1], triton.cdiv(span, plan[2])))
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


def _attention(data, plan=None, q_parts=1):
    cfg = data["config"]
    B, L = cfg["batch"], cfg["q_len"]
    hq, hkv, d, page = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"], cfg["page_size"]
    qkv = data["qkv"].reshape(B * L, -1)
    if qkv.stride(1) != 1:
        qkv = qkv.contiguous()
    device = qkv.device
    page_table = data["page_table"]
    if plan is None:
        plan = _default_plan(cfg, page_table.shape[1] * page)
    hpc, splits, bn, warps, stages, qk_fp8, n_merge = plan[:7]
    exp16 = bool(plan[7]) if len(plan) > 7 else False
    lazy = bool(plan[8]) if len(plan) > 8 else False
    if hkv % hpc:
        hpc = 1
    g = hq // hkv
    tr_all = hpc * L * g
    if q_parts < 1 or tr_all % q_parts:
        q_parts = 1
    tr = tr_all // q_parts
    m_pad = max(16, triton.next_power_of_2(tr))
    l_pad = max(16, triton.next_power_of_2(hpc * L))
    s_pad = triton.next_power_of_2(splits)
    n_merge, rg = _merge_split(tr, splits, n_merge)
    sc = max(1, min(s_pad, 8192 // (rg * d)))
    out = torch.empty((B, L, hq * d), dtype=torch.bfloat16, device=device)
    if splits > 1:
        groups = B * (hkv // hpc) * q_parts
        ws_o = torch.empty(groups * splits * m_pad * d, dtype=torch.float32, device=device)
        ws_ml = torch.empty(groups * splits * 2 * m_pad, dtype=torch.float32, device=device)
    else:
        ws_o = ws_ml = out
    rope = bool(cfg["rope_theta"])
    freq = _inv_freq(cfg["rope_theta"], device) if rope else data["k_scale"]
    q_scale = cfg["qk_scale_factor"] * cfg["sm_scale"] * LOG2E
    axis0 = os.environ.get("TRITON_INTERPRET") != "1"
    grid = (splits, (hkv // hpc) * q_parts, B) if axis0 else (B, (hkv // hpc) * q_parts, splits)
    _STATE["k"] = _attn_kernel[grid](
        qkv, data["k_cache"].view(torch.uint8), data["v_cache"].view(torch.uint8), page_table,
        data["seq_lens"], data["cache_loc"], freq, data["k_scale"], data["v_scale"],
        out, ws_o, ws_ml, _counters(device),
        page_table.stride(0), qkv.stride(0), q_scale, splits,
        HQ=hq, HKV=hkv, D=d, L=L, PAGE=page, WINDOW=cfg["window"], ROPE=rope, HPC=hpc,
        BLOCK_N=bn, M_PAD=m_pad, L_PAD=l_pad, ONE_SPLIT=splits == 1, S_PAD=s_pad, SC=sc,
        N_MERGE=n_merge, RG=rg, QK_FP8=bool(qk_fp8), Q_PARTS=q_parts, EPS=RMS_EPS,
        SPLIT_AXIS0=axis0, EXP16=exp16, LAZY=lazy,
        num_warps=warps, num_stages=stages,
    )
    return out


def _sliding(data, plan):
    """plan: (BLOCK_N, num_warps, num_stages); one BLOCK_N block of the window per program."""
    cfg = data["config"]
    B, L = cfg["batch"], cfg["q_len"]
    hq, hkv, d, page, window = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"], cfg["page_size"], cfg["window"]
    bn, warps, stages = plan
    qkv = data["qkv"].reshape(B * L, -1)
    if qkv.stride(1) != 1:
        qkv = qkv.contiguous()
    device = qkv.device
    page_table = data["page_table"]
    splits = triton.cdiv(window - 1, bn)
    m_pad = max(16, triton.next_power_of_2(L * (hq // hkv)))
    s_pad = triton.next_power_of_2(splits)
    sc = max(1, min(s_pad, 8192 // (m_pad * d)))
    out = torch.empty((B, L, hq * d), dtype=torch.bfloat16, device=device)
    ws_o = torch.empty(B * hkv * splits * m_pad * d, dtype=torch.float32, device=device)
    ws_ml = torch.empty(B * hkv * splits * 2 * m_pad, dtype=torch.float32, device=device)
    _STATE["k"] = _slide_kernel[(splits, hkv, B)](
        qkv, data["k_cache"].view(torch.uint8), data["v_cache"].view(torch.uint8), page_table,
        data["seq_lens"], data["cache_loc"], _inv_freq(cfg["rope_theta"], device), data["k_scale"], data["v_scale"],
        out, ws_o, ws_ml, _counters(device),
        page_table.stride(0), qkv.stride(0), cfg["qk_scale_factor"] * cfg["sm_scale"] * LOG2E,
        HQ=hq, HKV=hkv, D=d, L=L, PAGE=page, WINDOW=window, SPLITS=splits,
        BLOCK_N=bn, M_PAD=m_pad, L_PAD=max(16, triton.next_power_of_2(L)), S_PAD=s_pad, SC=sc, EPS=RMS_EPS,
        num_warps=warps, num_stages=stages,
    )
    return out


def _run(data, choice=None):
    """choice: ("slide", plan), ("v3", plan), or ("v3q", plan) for two query-row parts."""
    if choice is None:
        choice = PLANS.get(_plan_key(data["config"]), ("v3", None))
    if choice[0] == "slide" and data["config"]["window"] and data["config"]["rope_theta"]:
        return _sliding(data, choice[1])
    if choice[0] == "v3q":
        return _attention(data, choice[1], q_parts=2)
    return _attention(data, choice[1] if choice[0] == "v3" else None)


def kernel_fn(data: Inputs) -> torch.Tensor:
    """Normalize the queries and new keys (scaleless RMSNorm, queries also times
    qk_scale_factor), apply RoPE on sliding-window layers, write the block's keys and values
    into the FP8 cache at positions seq_lens[b] .. seq_lens[b] + L - 1, attend (each token sees
    the cache and the block's tokens up to itself), then return rmsnorm(attention) *
    sigmoid(gate) as bfloat16 [B, L, Hq*64]."""
    return _run(data)


if torch.cuda.is_available():
    # Persistent buffers are made at import, never inside a call that may be graph-captured.
    _counters("cuda")
    _inv_freq(500000.0, torch.device("cuda", torch.cuda.current_device()))
