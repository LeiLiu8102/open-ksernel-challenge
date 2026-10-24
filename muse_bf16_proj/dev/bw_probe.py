"""Read-bandwidth floor under the judge's timing method: how fast can N bytes of weights be streamed?"""
import sys, torch, triton, triton.language as tl
sys.path.insert(0, "tools/h100")
from bench import Timer

@triton.jit
def read_kernel(p, out, n_per_prog, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    base = p + pid * n_per_prog
    acc = tl.zeros((BLOCK,), tl.int32)
    for off in range(0, n_per_prog, BLOCK):
        acc += tl.load(base + off + tl.arange(0, BLOCK), eviction_policy="evict_first")
    tl.store(out + pid, tl.sum(acc))

t = Timer(30)
for mb in (8, 16, 32, 64):
    n = mb * (1 << 20) // 4
    buf = torch.ones(n, dtype=torch.int32, device="cuda")
    best = None
    for progs in (128, 256, 512, 1024, 2048):
        for block, warps, stages in ((1024, 4, 4), (2048, 8, 4), (4096, 8, 3)):
            per = n // progs
            if per % block:
                continue
            out = torch.empty(progs, dtype=torch.int32, device="cuda")
            fn = lambda: read_kernel[(progs,)](buf, out, per, BLOCK=block, num_warps=warps, num_stages=stages)
            us, _, _ = t.paired(fn, fn)
            gbs = progs * per * 4 / us / 1e3
            if best is None or us < best[0]:
                best = (us, progs, block, warps, stages, gbs)
    us, progs, block, warps, stages, gbs = best
    print(f"{mb * 1.048576:5.1f} MB: best {us:6.2f} us ({gbs:6.0f} GB/s effective) progs {progs} block {block} warps {warps} stages {stages}", flush=True)
