"""Dev probe (H100): how fast can Triton gather page-size-1 FP8 KV rows?

    tools/h100/run.sh flock /tmp/okc_gpu.lock python muse_attention_decode/gather_probe.py

Reads K and V rows (both kv heads: 128 B each) for B requests x N tokens through a page table,
sums them (so nothing is dead code) and reports GB/s, for a random page table (as scored) and an
identity one (contiguous rows), over BLOCK_N / warps / stages / programs-per-request.
"""

import statistics
import sys

import torch
import triton
import triton.language as tl


@triton.jit
def _gather(kc, vc, pt, out, n_tok, pt_stride, n_splits, ROW: tl.constexpr, BN: tl.constexpr,
            HALF: tl.constexpr, DOT: tl.constexpr):
    s = tl.program_id(0)
    b = tl.program_id(1)
    nblk = tl.cdiv(n_tok, BN)
    per = tl.cdiv(nblk, n_splits)
    b0 = s * per
    b1 = tl.minimum(b0 + per, nblk)
    d = tl.arange(0, ROW)
    offs = tl.arange(0, BN)
    acc = tl.zeros([BN, ROW], tl.float32)
    q = tl.full([16, ROW], 1.0, tl.float16)
    accd = tl.zeros([16, ROW], tl.float32)
    for blk in range(b0, b1):
        t = blk * BN + offs
        ok = t < n_tok
        r = tl.load(pt + b.to(tl.int64) * pt_stride + t, mask=ok, other=0).to(tl.int64)
        off = r[:, None] * (2 * ROW if HALF else ROW) + d[None, :]
        k = tl.load(kc + off, mask=ok[:, None], other=0).to(tl.float8e4nv, bitcast=True).to(tl.float16)
        v = tl.load(vc + off, mask=ok[:, None], other=0).to(tl.float8e4nv, bitcast=True).to(tl.float16)
        if DOT:
            sc = tl.dot(q, tl.trans(k))
            accd += tl.dot(sc.to(tl.float16), v)
        else:
            acc += k.to(tl.float32) + v.to(tl.float32)
    if DOT:
        tl.store(out + (b * n_splits + s) * 16 * ROW + tl.arange(0, 16)[:, None] * ROW + d[None, :], accd)
    else:
        tl.store(out + (b * n_splits + s) * ROW + d, tl.sum(acc, 0))


def bench(fn, flush, fo, reps=20):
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
    return statistics.median(ts) - 4.0


def main():
    dev = "cuda"
    B, N = 32, 80000
    rows = B * 86016
    kc = torch.randint(0, 120, (rows, 128), dtype=torch.uint8, device=dev)
    vc = torch.randint(0, 120, (rows, 128), dtype=torch.uint8, device=dev)
    perm = torch.randperm(rows, device=dev).to(torch.int32)
    pt_rand = perm[: B * 86016].view(B, 86016).contiguous()
    pt_id = torch.arange(B * 86016, device=dev, dtype=torch.int32).view(B, 86016)
    l2 = torch.cuda.get_device_properties(0).L2_cache_size
    flush = torch.ones(max(4 * l2, 256 << 20) // 4, dtype=torch.int32, device=dev)
    fo = torch.empty((), dtype=torch.int64, device=dev)
    nbytes_full = B * N * 2 * 128
    print(f"{torch.cuda.get_device_name()} bytes {nbytes_full / 1e6:.0f} MB", flush=True)
    configs = []
    for row, half in ((128, False), (64, True)):
        for bn in (64, 128, 256):
            for warps in (4, 8):
                for stages in (2, 3, 4):
                    for splits in (6, 12, 24):
                        configs.append((row, half, bn, warps, stages, splits))
    mode = sys.argv[1] if len(sys.argv) > 1 else "quick"
    if mode == "quick":
        configs = [c for c in configs if c[3] == 4 and c[5] in (6, 12)]
    for dot in (False, True):
        for name, pt in (("rand", pt_rand), ("ident", pt_id)):
            res = []
            for row, half, bn, warps, stages, splits in configs:
                out = torch.empty(B * splits * 16 * row, dtype=torch.float32, device=dev)
                def fn():
                    _gather[(splits, B)](kc, vc, pt, out, N, pt.stride(0), splits, ROW=row, BN=bn, HALF=half,
                                         DOT=dot, num_warps=warps, num_stages=stages)
                try:
                    t = bench(fn, flush, fo)
                except Exception as e:  # noqa
                    print("EXC", row, bn, warps, stages, splits, str(e)[:100])
                    continue
                nb = nbytes_full * (row / 128)
                res.append((nb / t / 1e3, row, bn, warps, stages, splits, t))
            res.sort(reverse=True)
            for r in res[:6]:
                print(f"dot={int(dot)} {name}: {r[0]:7.0f} GB/s row{r[1]} bn{r[2]} w{r[3]} st{r[4]} S{r[5]} {r[6]:.1f}us",
                      flush=True)
            for row in (128, 64):
                sub = [r for r in res if r[1] == row]
                if sub:
                    print(f"   best row{row}: {sub[0][0]:.0f} GB/s; worst {sub[-1][0]:.0f}", flush=True)


if __name__ == "__main__":
    main()
