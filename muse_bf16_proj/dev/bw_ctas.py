"""H07: read floor vs CTA count: is an 8 MB read from 128-256 CTAs much slower than from 2048?"""
import sys, fcntl, torch, triton, triton.language as tl
sys.path.insert(0, "tools/h100")
from bench import Timer, LOCK_PATH

@triton.jit
def read_kernel(p, out, n_per_prog, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    base = p + pid * n_per_prog
    acc = tl.zeros((BLOCK,), tl.int32)
    for off in range(0, n_per_prog, BLOCK):
        acc += tl.load(base + off + tl.arange(0, BLOCK), eviction_policy="evict_first")
    tl.store(out + pid, tl.sum(acc))

from gpu_lock import gpu_lock
_GPU_LOCK_CONTEXT = gpu_lock("bf16 " + __file__)
_GPU_LOCK_CONTEXT.__enter__()  # strong global reference holds the lock until exit
t = Timer(30)
for mb in (8, 32, 64):
    n = mb * (1 << 20) // 4
    buf = torch.ones(n, dtype=torch.int32, device="cuda")
    row = []
    for progs in (64, 128, 256, 512, 1024, 2048):
        best = None
        for block, warps, stages in ((1024, 4, 4), (2048, 8, 4), (4096, 8, 3), (1024, 4, 8)):
            per = n // progs
            if per % block:
                continue
            out = torch.empty(progs, dtype=torch.int32, device="cuda")
            fn = lambda: read_kernel[(progs,)](buf, out, per, BLOCK=block, num_warps=warps, num_stages=stages)
            us, _, _ = t.paired(fn, fn)
            best = us if best is None else min(best, us)
        row.append(f"{progs}:{best:.2f}" if best is not None else f"{progs}:-")
    print(f"{mb * 1.048576:5.1f} MB  " + "  ".join(row), flush=True)
