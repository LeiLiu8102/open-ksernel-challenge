"""Fixed three-slot raw-KV pipeline and serial/alternating-GMMA partial cores.

This is a representative cached-attention core, not a submission. The matched
control differs only in the matrix/SFU release schedule. No geometry sweep.
The harness must prove every split nonempty before launch: the QK0 prologue
does not implement an empty-split drain. No device/compiler validation yet.
"""
import triton
from triton.experimental import gluon as g
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.nvidia.ampere import async_copy as cp
from triton.experimental.gluon.language.nvidia.hopper import (
    fence_async_shared, warpgroup_mma, warpgroup_mma_init, warpgroup_mma_wait)


@g.jit
def _prefetch(kc, vc, pt, seq, h, block, end, kr, vr, slot,
              PT_STRIDE: gl.constexpr):
    load_layout: gl.constexpr = gl.BlockedLayout([1, 16], [8, 4], [4, 1], [1, 0])
    n = block * 32 + gl.arange(0, 32, layout=gl.SliceLayout(1, load_layout))
    d = gl.arange(0, 64, layout=gl.SliceLayout(0, load_layout))
    valid = (n < seq) & (block < end)
    row = gl.load(pt + n, mask=valid, other=0).to(gl.int64)
    offset = row[:, None] * 128 + h * 64 + d[None, :]
    cp.async_load(kr.index(slot), kc + offset, mask=valid[:, None], cache_modifier=".cg")
    cp.commit_group()
    cp.async_load(vr.index(slot), vc + offset, mask=valid[:, None], cache_modifier=".cg")
    cp.commit_group()


@g.jit
def _qk(q, kr, slot, score_zero):
    # Immutable Q registers are reused; K shared slot remains owned until wait.
    return warpgroup_mma(q, kr.index(slot).permute((1, 0)),
        warpgroup_mma_init(score_zero), use_acc=False, is_async=True)


@g.jit
def partial_core(q_ptr, kc_u8, vc_u8, pt_ptr, seq_ptr, out_ptr, m_ptr, l_ptr,
                 PT_STRIDE: gl.constexpr, QS: gl.constexpr, OVERLAP: gl.constexpr):
    pid = gl.program_id(0)
    split = pid % 16
    h = (pid // 16) % 2
    b = pid // 32
    seq = gl.load(seq_ptr + b)
    nblocks = gl.cdiv(seq, 32)
    per = gl.cdiv(nblocks, 16)
    first = split * per
    end = gl.minimum(first + per, nblocks)
    count = end - first
    pt = pt_ptr + b * PT_STRIDE
    kc = kc_u8.to(gl.pointer_type(gl.float8e4nv))
    vc = vc_u8.to(gl.pointer_type(gl.float8e4nv))

    q_layout: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0],
        warps_per_cta=[4, 1], instr_shape=[16, 32, 32])
    o_layout: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0],
        warps_per_cta=[4, 1], instr_shape=[16, 64, 16])
    qa_layout: gl.constexpr = gl.DotOperandLayout(0, q_layout, 4)
    pa_layout: gl.constexpr = gl.DotOperandLayout(0, o_layout, 2)
    load_layout: gl.constexpr = gl.BlockedLayout([1, 16], [8, 4], [4, 1], [1, 0])
    raw_layout: gl.constexpr = gl.NVMMASharedLayout(swizzle_byte_width=64,
        element_bitwidth=8, rank=2)
    v_layout: gl.constexpr = gl.NVMMASharedLayout(swizzle_byte_width=128,
        element_bitwidth=16, rank=2)
    # Six cp.async groups (K,V for each of three tiles), matching the observed
    # production wait3 lookahead. Both policies use identical memory scheduling.
    kr = gl.allocate_shared_memory(gl.float8e4nv, [3, 32, 64], raw_layout)
    vr = gl.allocate_shared_memory(gl.float8e4nv, [3, 32, 64], raw_layout)
    vf = gl.allocate_shared_memory(gl.float16, [2, 32, 64], v_layout)
    qm = gl.arange(0, 64, layout=gl.SliceLayout(1, load_layout))
    qd = gl.arange(0, 64, layout=gl.SliceLayout(0, load_layout))
    q = gl.load(q_ptr + (b * 2 + h) * 4096 + qm[:, None] * 64 + qd[None, :])
    q = gl.convert_layout(q, qa_layout)
    score_zero = gl.full([64, 32], 0, gl.float32, q_layout)
    out_zero = gl.full([64, 64], 0, gl.float32, o_layout)
    out_token = warpgroup_mma_init(out_zero)
    m = gl.full([64], -1.e30, gl.float32, gl.SliceLayout(1, q_layout))
    l = gl.full([64], 0., gl.float32, gl.SliceLayout(1, q_layout))
    if OVERLAP:
        p_previous = gl.full([64, 32], 0., gl.float16, pa_layout)

    for stage in gl.static_range(3):
        _prefetch(kc, vc, pt, seq, h, first + stage, end, kr, vr, stage, PT_STRIDE)
    cp.wait_group(3)
    gl.barrier()
    score_token = _qk(q, kr, 0, score_zero)

    for i in range(count):
        # wait3 guarantees K(i),V(i),K(i+1); V(i+1) may still be pending.
        cp.wait_group(3)
        gl.barrier()
        if OVERLAP:
            if i == 0:
                score, q = warpgroup_mma_wait(0, deps=(score_token, q))
            else:
                score, q = warpgroup_mma_wait(1, deps=(score_token, q))
            # Group order at steady state: QK(i),PV(i-1),QK(i+1).
            # Waiting for one completes QK(i), leaving PV(i-1) independent.
            if i + 1 < count:
                next_score = _qk(q, kr, (i + 1) % 3, score_zero)
            else:
                next_score = score_token
        else:
            score, q = warpgroup_mma_wait(0, deps=(score_token, q))

        # The previous PV uses the other converted slot. Raw V(i) is dead after
        # this load/store and can be prefetched over at the end of the iteration.
        v = vr.index(i % 3).load(load_layout).to(gl.float16)
        vf.index(i % 2).store(v)
        fence_async_shared()
        cols = gl.arange(0, 32, layout=gl.SliceLayout(0, q_layout))
        visible = (first + i) * 32 + cols < seq
        score = gl.where(visible[None, :], score * QS, float("-inf"))
        m_new = gl.maximum(m, gl.max(score, 1))
        alpha = gl.exp2(m - m_new)
        p = gl.exp2(score - m_new[:, None])
        l = l * alpha + gl.sum(p, 1)
        m = m_new
        p_current = gl.convert_layout(p.to(gl.float16), pa_layout)
        alpha_o = gl.convert_layout(alpha, gl.SliceLayout(1, o_layout))
        if OVERLAP:
            if i + 1 < count:
                acc, p_previous = warpgroup_mma_wait(1, deps=(out_token, p_previous))
            else:
                acc, p_previous = warpgroup_mma_wait(0, deps=(out_token, p_previous))
        else:
            acc = warpgroup_mma_wait(0, deps=(out_token,))
        # Never touch the pending output accumulator until PV(i-1) is complete.
        acc = acc * alpha_o[:, None]
        out_token = warpgroup_mma(p_current, vf.index(i % 2),
            warpgroup_mma_init(acc), is_async=True)
        if OVERLAP:
            p_previous = p_current
        else:
            # Serial policy releases P immediately; do not artificially impose
            # the candidate's doubled P lifetime on the control.
            acc, p_current = warpgroup_mma_wait(0, deps=(out_token, p_current))
            out_token = warpgroup_mma_init(acc)
            if i + 1 < count:
                next_score = _qk(q, kr, (i + 1) % 3, score_zero)
            else:
                next_score = score_token
        score_token = next_score
        # K(i) has completed QK and V(i) was converted; overwrite only raw slot i.
        _prefetch(kc, vc, pt, seq, h, first + i + 3, end, kr, vr, i % 3, PT_STRIDE)

    if OVERLAP:
        acc, p_previous = warpgroup_mma_wait(0, deps=(out_token, p_previous))
    else:
        acc = warpgroup_mma_wait(0, deps=(out_token,))
    cp.wait_group(0)
    rows_o = gl.arange(0, 64, layout=gl.SliceLayout(1, o_layout))
    cols_o = gl.arange(0, 64, layout=gl.SliceLayout(0, o_layout))
    gl.store(out_ptr + pid * 4096 + rows_o[:, None] * 64 + cols_o[None, :], acc)
    rows_s = gl.arange(0, 64, layout=gl.SliceLayout(1, q_layout))
    gl.store(m_ptr + pid * 64 + rows_s, m)
    gl.store(l_ptr + pid * 64 + rows_s, l)
