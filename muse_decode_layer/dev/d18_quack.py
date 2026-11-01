"""D18 (H72): quack (CuTe DSL) SM90 GEMM configs vs cuBLAS at T=128/256 for the dense projections, cold L2,
CUDA graph; prints compile time per config.
    OKC_WS=decode-d18 tools/h100/run.sh --lock python muse_decode_layer/dev/d18_quack.py [layer ...]"""
import importlib.util
import itertools
import sys
import time

import torch
from quack.gemm_config import GemmConfig, SplitKMode
from quack.gemm_interface import gemm_tuned

spec = importlib.util.spec_from_file_location("submission", "muse_decode_layer/submission.py")
sub = importlib.util.module_from_spec(spec)
sys.modules["submission"] = sub
spec.loader.exec_module(sub)

dev = "cuda"
g = torch.Generator(device=dev).manual_seed(72)
SHAPES = {"qkv_gate": (2304, 8192), "o": (8192, 1024), "pooler": (4096, 8192), "unpooler": (8192, 4096)}
flush = torch.empty(512 << 20, dtype=torch.uint8, device=dev)
layers = [a for a in sys.argv[1:] if not a.startswith("-")] or ["qkv_gate", "pooler", "unpooler"]
quick = "--quick" in sys.argv


def run(x, w, out, cfg, sk, mode):
    gemm_tuned.fn(x, w.T, out, config=cfg, split_k=sk, split_k_mode=mode)
    return out


def configs_big(m):
    tiles = [(256, 128, False), (256, 192, False), (128, 256, False)] if m == 256 else \
        [(128, 192, True), (128, 256, False), (128, 128, True)]
    for (tm, tn, pp), (cm, cn), sk in itertools.product(tiles, ((1, 1), (1, 2), (2, 1)), (4, 6, 8, 12)):
        yield GemmConfig(tile_m=tm, tile_n=tn, pingpong=pp, cluster_m=cm, cluster_n=cn, swap_ab=False, device_capacity=9,
                         is_dynamic_persistent=False, use_tma_gather=False), sk


def configs(m):
    if "--big" in sys.argv:
        yield from configs_big(m)
        return
    tiles = [(128, 64, True), (128, 128, True), (128, 192, True), (128, 256, False), (256, 128, False), (256, 192, False)]
    if quick:
        tiles = tiles[1:3]
    for (tm, tn, pp), (cm, cn), swap, sk in itertools.product(tiles, ((1, 1), (2, 1), (1, 2)), (False, True), (1, 2, 4)):
        if tm > m and not swap:
            continue
        yield GemmConfig(tile_m=tm, tile_n=tn, pingpong=pp, cluster_m=cm, cluster_n=cn, swap_ab=swap, device_capacity=9,
                         is_dynamic_persistent=False, use_tma_gather=False), sk


for layer in layers:
    n, k = SHAPES[layer]
    w = (torch.randn((n, k), generator=g, device=dev) * 0.02).to(torch.bfloat16)
    for m in (128, 256):
        x = torch.randn((m, k), generator=g, device=dev).to(torch.bfloat16)
        ref = sub._gemm(x, w)
        cub = sub._bench_us(lambda: sub._gemm(x, w), flush, reps=20)
        res, bad, t0, tc = [], [], time.time(), []
        for cfg, sk in configs(m):
            label = f"{cfg.tile_m}x{cfg.tile_n}{'p' if cfg.pingpong else 'c'}c{cfg.cluster_m}{cfg.cluster_n}{'s' if cfg.swap_ab else ''}k{sk}"
            try:
                out = torch.empty((m, n), dtype=torch.bfloat16, device=dev)
                tt = time.time()
                run(x, w, out, cfg, sk, SplitKMode.PARALLEL)
                torch.cuda.synchronize()
                tc.append(time.time() - tt)
                if sub._rel(out, ref) > 2e-2:
                    bad.append(label + ":err")
                    continue
                res.append((sub._bench_us(lambda: run(x, w, out, cfg, sk, SplitKMode.PARALLEL), flush, reps=15), label))
            except Exception as exc:  # noqa: BLE001
                bad.append(f"{label}:{type(exc).__name__}")
                torch.cuda.synchronize()
        res.sort()
        print(f"{layer} T{m} cublas {cub:.1f} | n{len(res)} bad{len(bad)} {time.time() - t0:.0f}s "
              f"(compile max {max(tc) if tc else 0:.1f}s) | " + " ".join(f"{u:.1f}:{lab}" for u, lab in res[:8]), flush=True)
        if bad:
            print("  bad:", " ".join(bad[:12]), flush=True)
