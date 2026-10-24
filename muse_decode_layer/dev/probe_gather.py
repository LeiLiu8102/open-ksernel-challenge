"""Ceiling of page-size-1 KV gathers on this GPU: read every cached row's K and V (128 B each, whole
rows through the page table) for B sequences x ctx tokens, minimal compute. CUDA graph, cold L2.
    tools/h100/run.sh flock /tmp/okc_gpu.lock python muse_decode_layer/dev/probe_gather.py"""
import statistics

import torch
import triton
import triton.language as tl


@triton.jit
def gather_kernel(pt_ptr, kc_ptr, vc_ptr, out_ptr, seq, n_splits, pt_stride, BN: tl.constexpr, W: tl.constexpr):
    s = tl.program_id(0)
    b = tl.program_id(1)
    nblk = tl.cdiv(seq, BN)
    per = tl.cdiv(nblk, n_splits)
    c = tl.arange(0, W)
    acc = tl.zeros([BN, W], tl.int32)
    for blk in range(s * per, tl.minimum(s * per + per, nblk)):
        t = blk * BN + tl.arange(0, BN)
        ok = t < seq
        row = tl.load(pt_ptr + b * pt_stride + t, mask=ok, other=0).to(tl.int64)
        off = row[:, None] * 32 + c[None, :]  # 128-byte rows = 32 int32
        k = tl.load(kc_ptr + off, mask=ok[:, None], other=0)
        v = tl.load(vc_ptr + off, mask=ok[:, None], other=0)
        acc += k + v
    tl.store(out_ptr + b * n_splits + s, tl.sum(tl.sum(acc, 1), 0))


flush = torch.ones(64 << 20, dtype=torch.int32, device="cuda")
fo = torch.empty((), dtype=torch.int64, device="cuda")


def bench(fn, reps=30):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        fn(); fn()
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    ts = []
    for _ in range(reps):
        torch.sum(flush, 0, out=fo)
        a, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record(); g.replay(); e.record()
        torch.cuda.synchronize()
        ts.append(1000 * a.elapsed_time(e))
    return statistics.median(ts)


empty = bench(lambda: flush[:1].add_(0))
for B, ctx in ((16, 80000), (32, 80000)):
    total = B * (ctx + 8)
    perm = torch.randperm(total, device="cuda", dtype=torch.int64).to(torch.int32)
    pt = perm.view(B, ctx + 8)
    for name, kc in (("random", None),):
        kc = torch.randint(0, 255, (total, 32), dtype=torch.int32, device="cuda")  # 128 B rows as int32 x 32
        vc = torch.randint(0, 255, (total, 32), dtype=torch.int32, device="cuda")
        nbytes = 2 * B * ctx * 128
        res = []
        for bn, w, splits, warps, stages in ((64, 32, 8, 4, 3), (64, 32, 16, 4, 3), (128, 32, 8, 4, 3), (128, 32, 16, 8, 3),
                                             (64, 32, 32, 4, 4), (256, 32, 8, 8, 2), (32, 32, 32, 4, 4), (64, 32, 64, 4, 4)):
            out = torch.empty(B * splits, dtype=torch.int32, device="cuda")
            fn = lambda: gather_kernel[(splits, B)](pt, kc, vc, out, ctx, splits, pt.stride(0), BN=bn, W=w,  # noqa: E731
                                                    num_warps=warps, num_stages=stages)
            us = bench(fn) - empty
            res.append(f"bn{bn} w{w} s{splits} nw{warps} st{stages}: {us:.1f} us {nbytes / us / 1e6:.2f} TB/s")
        print(f"B{B} ctx{ctx} ({nbytes / 1e6:.0f} MB, page 1, random pages):\n  " + "\n  ".join(res), flush=True)
        # sequential pages for reference
        pt_seq = torch.arange(total, device="cuda", dtype=torch.int32).view(B, ctx + 8)
        out = torch.empty(B * 16, dtype=torch.int32, device="cuda")
        us = bench(lambda: gather_kernel[(16, B)](pt_seq, kc, vc, out, ctx, 16, pt_seq.stride(0), BN=64, W=32,
                                                  num_warps=4, num_stages=3)) - empty
        print(f"  sequential pages bn64 s16: {us:.1f} us {nbytes / us / 1e6:.2f} TB/s", flush=True)
        del kc, vc
