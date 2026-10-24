"""H11: Triton packed-tile kernel reading 12-bit compressed weights, decoded with inline PTX."""
import torch, triton, triton.language as tl


def decode_asm(base):
    b4 = base * 0x01010101
    return f"""{{
    .reg .b32 c03, c47, h03, h47, t, p0, p1, p2, p3;
    and.b32 c03, $10, 0x0F0F0F0F;
    shr.b32 c47, $10, 4;
    and.b32 c47, c47, 0x0F0F0F0F;
    and.b32 t, c03, 0x07070707;
    add.u32 t, t, {b4};
    shl.b32 h03, c03, 4;
    and.b32 h03, h03, 0x80808080;
    or.b32 h03, h03, t;
    and.b32 t, c47, 0x07070707;
    add.u32 t, t, {b4};
    shl.b32 h47, c47, 4;
    and.b32 h47, h47, 0x80808080;
    or.b32 h47, h47, t;
    prmt.b32 p0, $8, h03, 0x5140;
    prmt.b32 p1, $8, h03, 0x7362;
    prmt.b32 p2, $9, h47, 0x5140;
    prmt.b32 p3, $9, h47, 0x7362;
    mov.b32 {{$0, $1}}, p0;
    mov.b32 {{$2, $3}}, p1;
    mov.b32 {{$4, $5}}, p2;
    mov.b32 {{$6, $7}}, p3;
    }}"""


@triton.jit
def _decode(a, b, c, ASM: tl.constexpr):
    o = tl.inline_asm_elementwise(ASM, "=h,=h,=h,=h,=h,=h,=h,=h,r,r,r", [a, b, c],
                                  dtype=(tl.bfloat16,) * 8, is_pure=True, pack=1)
    # element order 0..7 along the last axis after the joins + reshape (checked on the GPU)
    w = tl.join(tl.join(tl.join(o[0], o[4]), tl.join(o[2], o[6])), tl.join(tl.join(o[1], o[5]), tl.join(o[3], o[7])))
    return w


@triton.jit(do_not_specialize=["M"])
def comp_kernel(x_ptr, wa_ptr, wb_ptr, wc_ptr, out_ptr, M, K, N, stride_xm, stride_om,
                BLOCK_N: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_K: tl.constexpr, ASM: tl.constexpr):
    pid_n = tl.program_id(1)
    offs_m = tl.arange(0, BLOCK_M)
    offs_k = tl.arange(0, BLOCK_K)
    KQ: tl.constexpr = BLOCK_K // 8
    tile = BLOCK_N * KQ
    base = pid_n * (K // BLOCK_K) * tile
    rq = tl.arange(0, BLOCK_N)[:, None] * KQ + tl.arange(0, KQ)[None, :]
    x_ptrs = x_ptr + offs_m[None, :] * stride_xm + offs_k[:, None]
    m_mask = offs_m[None, :] < M
    acc = tl.zeros((BLOCK_N, BLOCK_M), dtype=tl.float32)
    for s in range(0, K // BLOCK_K):
        off = base + s * tile + rq
        a = tl.load(wa_ptr + off, eviction_policy="evict_first")
        b = tl.load(wb_ptr + off, eviction_policy="evict_first")
        c = tl.load(wc_ptr + off, eviction_policy="evict_first")
        w = tl.reshape(_decode(a, b, c, ASM), (BLOCK_N, BLOCK_K))
        xt = tl.load(x_ptrs, mask=m_mask, other=0.0)
        acc = tl.dot(w, xt, acc)
        x_ptrs += BLOCK_K
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    tl.store(out_ptr + offs_m[None, :] * stride_om + offs_n[:, None], acc.to(tl.bfloat16), mask=m_mask)


def compress_tiles(w, bn, bk):
    """[n, K] bf16 -> three int32 planes, tile-contiguous (tile (i, s) = rows i*bn.., cols s*bk..):
    A = low bytes of elements 8j..8j+3, B = of 8j+4..8j+7, C = 8 codes (byte q: code[8j+q] | code[8j+4+q] << 4)."""
    n, K = w.shape
    bits = w.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    top7, sign, low = (bits >> 8) & 0x7F, bits >> 15, bits & 0xFF
    counts = torch.bincount(top7.flatten(), minlength=128)
    base = int(torch.stack([counts[b:b + 8].sum() for b in range(121)]).argmax())
    off = top7 - base
    inwin = (off >= 0) & (off <= 7)
    code = (sign << 3) | torch.where(inwin, off, torch.zeros_like(off))
    low8 = low.view(n, K // 8, 8)
    code8 = code.view(n, K // 8, 8)
    A = low8[..., 0] | (low8[..., 1] << 8) | (low8[..., 2] << 16) | (low8[..., 3] << 24)
    B = low8[..., 4] | (low8[..., 5] << 8) | (low8[..., 6] << 16) | (low8[..., 7] << 24)
    cb = code8[..., 0:4] | (code8[..., 4:8] << 4)
    C = cb[..., 0] | (cb[..., 1] << 8) | (cb[..., 2] << 16) | (cb[..., 3] << 24)
    def tiles(P):  # [n, K/8] -> tile-contiguous
        return P.view(n // bn, bn, K // bk, bk // 8).permute(0, 2, 1, 3).contiguous().view(-1).to(torch.int32)
    return tiles(A), tiles(B), tiles(C), base, int((~inwin).sum())


def run(x, planes, out, bn, bk, warps, stages, asm):
    m, K = x.shape
    n = out.shape[1]
    comp_kernel[(1, n // bn)](x, planes[0], planes[1], planes[2], out, m, K, n, x.stride(0), out.stride(0),
                              BLOCK_N=bn, BLOCK_M=max(16, triton.next_power_of_2(m)), BLOCK_K=bk, ASM=asm,
                              num_warps=warps, num_stages=stages)
    return out
