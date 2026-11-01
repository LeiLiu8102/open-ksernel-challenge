"""D18 (H72): broad config sweep of the whole-M split-K TMA + tl.dot projection (_bp_proj_tma_kernel, kinds
u/t, REDUCE=1 atomics) vs cuBLAS at T=128/256 for qkv, pooler, unpooler (and o), cold L2, CUDA graph.
    OKC_WS=decode-d18 tools/h100/run.sh --lock python muse_decode_layer/dev/d18_sweep.py [layer ...]"""
import importlib.util
import itertools
import sys
import time

import torch

spec = importlib.util.spec_from_file_location("submission", "muse_decode_layer/submission.py")
sub = importlib.util.module_from_spec(spec)
sys.modules["submission"] = sub
spec.loader.exec_module(sub)

dev = "cuda"
g = torch.Generator(device=dev).manual_seed(72)
SHAPES = {"qkv_gate": (2304, 8192), "o": (8192, 1024), "pooler": (4096, 8192), "unpooler": (8192, 4096)}
weights = {name: (torch.randn(s, generator=g, device=dev) * 0.02).to(torch.bfloat16) for name, s in SHAPES.items()}
weights["router"] = torch.randn((256, 8192), generator=g, device=dev) * 0.02
bp = sub._bp_state(weights)
flush = torch.empty(512 << 20, dtype=torch.uint8, device=dev)
layers = sys.argv[1:] or ["qkv_gate", "pooler", "unpooler"]
BNS = (64, 128)


def cands(m, n, k):
    out = []
    for kind, bn, bk, nw, ns in itertools.product(("u", "t"), BNS, (64, 128), (4, 8), (3, 4, 5)):
        if n % bn or bm_regs(m, bn, nw) > 128 or (m * bk + bn * bk) * 2 * ns > 220 * 1024:
            continue
        tiles = n // bn
        for sk in (1, 2, 3, 4, 6, 8, 12, 16):
            if k % (sk * bk) or k // sk < 2 * bk or not 64 <= tiles * sk <= 600:
                continue
            for red in ((0, 1) if sk > 1 else (0,)):
                out.append((kind, bn, m, bk, sk, nw, ns, red))
    return out


def bm_regs(m, bn, nw):
    return m * bn // (nw * 32)


for layer in layers:
    n, k = SHAPES[layer]
    for m in (128, 256):
        x = torch.randn((m, k), generator=g, device=dev).to(torch.bfloat16)
        w = weights[layer]
        ref = sub._gemm(x, w)
        cub = sub._bench_us(lambda: sub._gemm(x, w), flush, reps=20)
        res, bad, t0 = [], 0, time.time()
        for plan in cands(m, n, k):
            try:
                out = torch.empty((m, n), dtype=torch.bfloat16, device=dev)
                sub._bp_launch(x, w, out, plan, bp, False)
                torch.cuda.synchronize()
                if sub._rel(out, ref) > 2e-2:
                    bad += 1
                    continue
                res.append((sub._bench_us(lambda: sub._bp_launch(x, w, out, plan, bp, False), flush, reps=15), plan))
            except Exception as exc:  # noqa: BLE001
                bad += 1
                torch.cuda.synchronize()
        res.sort()
        print(f"{layer} T{m} cublas {cub:.1f} | n{len(res)} bad{bad} {time.time() - t0:.0f}s | "
              + " ".join(f"{u:.1f}:{p[0]}{p[1]}/{p[3]}/{p[4]}/{p[5]}w{p[6]}s{'r' if p[7] else ''}" for u, p in res[:8]), flush=True)
