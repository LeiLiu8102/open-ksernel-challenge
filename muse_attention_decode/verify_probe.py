"""Dev probe (H100): what bounds the verify full-attention shape (64 query rows per kv head)?

    tools/h100/run.sh flock /tmp/okc_gpu.lock python muse_attention_decode/verify_probe.py

Same gathers as the attention kernel (B=16 requests x 80,000 keys x 2 kv heads, one head per
program, 16 programs per (request, head), BLOCK_N 64), with progressively more of the loop body:
0 loads only, 1 + E4M3->FP16 converts, 2 + QK dot, 3 + PV dot (no softmax), 4 + online softmax.
"""

import statistics

import torch
import triton
import triton.language as tl


@triton.jit
def _vprobe(kc, vc, pt, out, n_tok, pt_stride, n_splits, LEVEL: tl.constexpr, BN: tl.constexpr, M: tl.constexpr):
    s = tl.program_id(0)
    b = tl.program_id(1)
    h = tl.program_id(2)
    nblk = tl.cdiv(n_tok, BN)
    per = tl.cdiv(nblk, n_splits)
    b0 = s * per
    b1 = tl.minimum(b0 + per, nblk)
    d = tl.arange(0, 64)
    offs = tl.arange(0, BN)
    q = (tl.arange(0, M)[:, None] * 0.01 + d[None, :] * 0.001).to(tl.float16)
    acc = tl.zeros([M, 64], tl.float32)
    m_i = tl.full([M], -1.0e30, tl.float32)
    l_i = tl.zeros([M], tl.float32)
    accu = tl.zeros([BN, 64], tl.int32)
    for blk in range(b0, b1):
        t = blk * BN + offs
        ok = t < n_tok
        r = tl.load(pt + b.to(tl.int64) * pt_stride + t, mask=ok, other=0).to(tl.int64)
        off = r[:, None] * 128 + h * 64 + d[None, :]
        k = tl.load(kc + off, mask=ok[:, None], other=0)
        v = tl.load(vc + off, mask=ok[:, None], other=0)
        if LEVEL == 0:
            accu += k.to(tl.int32) + v.to(tl.int32)
        else:
            k16 = k.to(tl.float8e4nv, bitcast=True).to(tl.float16)
            v16 = v.to(tl.float8e4nv, bitcast=True).to(tl.float16)
            if LEVEL == 1:
                accu += (k16 + v16).to(tl.int32)
            else:
                sc = tl.dot(q, tl.trans(k16))
                if LEVEL == 2:
                    acc += tl.sum(sc, 1)[:, None]
                    accu += v16.to(tl.int32)
                elif LEVEL == 3:
                    acc += tl.dot(sc.to(tl.float16), v16)
                else:
                    sc = tl.where(ok[None, :], sc, float("-inf"))
                    m_new = tl.maximum(m_i, tl.max(sc, 1))
                    p = tl.exp2(sc - m_new[:, None])
                    alpha = tl.exp2(m_i - m_new)
                    l_i = l_i * alpha + tl.sum(p, 1)
                    acc = acc * alpha[:, None] + tl.dot(p.to(tl.float16), v16)
                    m_i = m_new
    o = out + ((b * 2 + h) * n_splits + s) * M * 64 + tl.arange(0, M)[:, None] * 64 + d[None, :]
    tl.store(o, acc / tl.maximum(l_i, 1.0)[:, None] + tl.sum(accu, 0)[None, :].to(tl.float32))


def bench(fn, flush, fo, reps=15):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        fn()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    ts = []
    for _ in range(reps):
        torch.sum(flush, 0, out=fo)
        a, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        g.replay()
        e.record()
        torch.cuda.synchronize()
        ts.append(a.elapsed_time(e) * 1000)
    return statistics.median(ts) - 3.2


def main():
    dev = "cuda"
    B, N, S = 16, 80000, 16
    rows = B * 86016
    kc = torch.randint(0, 100, (rows, 128), dtype=torch.uint8, device=dev)
    vc = torch.randint(0, 100, (rows, 128), dtype=torch.uint8, device=dev)
    pt = torch.randperm(rows, device=dev).to(torch.int32).view(B, 86016)
    l2 = torch.cuda.get_device_properties(0).L2_cache_size
    flush = torch.ones(max(4 * l2, 256 << 20) // 4, dtype=torch.int32, device=dev)
    fo = torch.empty((), dtype=torch.int64, device=dev)
    nbytes = B * N * 2 * 128
    for M in (64, 16):
        for warps, stages in ((4, 3), (8, 3), (4, 4)):
            line = []
            for level in range(5):
                out = torch.empty(B * 2 * S * M * 64, dtype=torch.float32, device=dev)
                fn = lambda: _vprobe[(S, B, 2)](kc, vc, pt, out, N, pt.stride(0), S, LEVEL=level, BN=64, M=M,
                                                num_warps=warps, num_stages=stages)
                t = bench(fn, flush, fo)
                line.append(f"L{level} {t:.0f}us {nbytes / t / 1e3:.0f}GB/s")
            print(f"M{M} w{warps} st{stages}: " + " | ".join(line), flush=True)


if __name__ == "__main__":
    main()
