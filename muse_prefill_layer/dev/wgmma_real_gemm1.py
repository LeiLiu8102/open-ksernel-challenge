#!/usr/bin/env python3
"""H22: fixed WGMMA GEMM1-only gate on current/E04's real 753-token routing.

The submission is not modified.  This harness reuses its route kernel and current
gb1_n6_r2_w8 baseline, independently packs W13 in natural K order, and compares only the fused
GEMM1 + SiLU intermediate against a fixed MODE1/TM64/R1/STAGES2 WGMMA kernel.
"""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import statistics
import sys
import time

import cupy as cp
import numpy as np
import torch


PROBLEM = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROBLEM)


def load(path: str, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


reference = load(os.path.join(PROBLEM, "reference.py"), "h22_reference")
sub = load(os.path.join(PROBLEM, "submission.py"), "h22_submission")
smoke = load(os.path.join(PROBLEM, "dev", "wgmma_nvfp4_smoke.py"), "h22_smoke")

T = 753
TOP_K = 8
K = 4096
OUT = 4096
W_ROWS = 8192
WG_TILES = W_ROWS // 64
SMEM_BYTES = 2 * 8 * 64 * 128
REPS = 15


REAL_KERNEL = r"""
__device__ __forceinline__ u16 real_f2bf(float x) {
  u16 out;
  asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(out) : "f"(x));
  return out;
}

__device__ __forceinline__ void stage_real_x(
    const u16* __restrict__ src, const int* __restrict__ list, int M, int e,
    int col0, int ce, u32 sb, int tid, int stage, int sg) {
  // Two threads per token row; each caches that row's route in a register and issues 32 copies.
  const int row = tid & 63;
  const int parity = tid >> 6;
  const int idx = min(col0 + row, ce - 1);
  const int p = list[(size_t)e * M + idx];
  const int xrow = p >> 3;
  for (int c16 = parity; c16 < 64; c16 += 2) {
    const int atom = c16 >> 3;
    const int ch = c16 & 7;
    const u32 dst = sb + stage * STAGE + atom * ATOM + row * 128 + ((ch ^ (row & 7)) << 4);
    cp_async16(dst, src + (size_t)xrow * KDIM + sg * 512 + c16 * 8);
  }
}

extern "C" __global__ void __launch_bounds__(128) real_gemm1_wgmma(
    const u32* __restrict__ wq, const unsigned char* __restrict__ sf,
    const float* __restrict__ gsc, const u16* __restrict__ src,
    const int* __restrict__ cnt, const int* __restrict__ list, int M,
    u16* __restrict__ inter) {
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int g = lane >> 2, t = lane & 3;
  const u32 sb = smem_u32(smem);

  const int c = cnt[lane];
  const int nch = (c + 63) >> 6;
  const int items = nch * 128;
  int pre = items;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const int v = __shfl_up_sync(0xffffffffu, pre, o);
    if (lane >= o) pre += v;
  }
  const int total = __shfl_sync(0xffffffffu, pre, 31);

  for (int item = blockIdx.x; item < total; item += gridDim.x) {
    const int e = __popc(__ballot_sync(0xffffffffu, pre <= item));
    const int base = __shfl_sync(0xffffffffu, pre - items, e);
    const int ne = __shfl_sync(0xffffffffu, nch, e);
    const int ce = __shfl_sync(0xffffffffu, c, e);
    const int local = item - base;
    const int tile_group = local / ne;
    const int chunk = local - tile_group * ne;
    const int col0 = chunk * 64;
    const int tile = e * 128 + tile_group;

    float acc[32];
#pragma unroll
    for (int i = 0; i < 32; ++i) acc[i] = 0.f;

    stage_real_x(src, list, M, e, col0, ce, sb, tid, 0, 0);
    cp_commit();
#pragma unroll 1
    for (int sg = 0; sg < 8; ++sg) {
      cp_wait<0>();
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      __syncthreads();
      if (sg + 1 < 8) {
        stage_real_x(src, list, M, e, col0, ce, sb, tid, (sg + 1) & 1, sg + 1);
        cp_commit();
      }
#pragma unroll
      for (int d = 0; d < 8; ++d) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const int step = sg * 32 + d * 4 + j;
          const u32 q = wq[((size_t)tile * NSTEPS + step) * 128 + tid];
          u32 s_lo, s_hi, a0, a1, a2, a3;
          scales_for(sf, tile, warp, g, step, s_lo, s_hi);
          dq(q, s_lo, s_hi, a0, a1, a2, a3);
          wg_wait<1>();
          wg_fence();
          const u64 desc = desc_sw128(sb + (sg & 1) * STAGE + d * ATOM + 32 * j);
          wgmma64(acc, a0, a1, a2, a3, desc);
          wg_commit();
        }
      }
      wg_wait<0>();
      __syncthreads();
    }

    const float scale = gsc[e];
    const int out_col = tile_group * 32 + warp * 8 + g;
#pragma unroll
    for (int n = 0; n < 8; ++n) {
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int idx = col0 + n * 8 + 2 * t + h;
        if (idx < ce) {
          const int p = list[(size_t)e * M + idx];
          const float gate = acc[4 * n + h] * scale;
          const float up = acc[4 * n + 2 + h] * scale;
          const float v = gate / (1.f + __expf(-gate)) * up;
          inter[(size_t)p * 4096 + out_col] = real_f2bf(v);
        }
      }
    }
  }
}
"""


def w13_row_map(device: torch.device) -> torch.Tensor:
    """[128 WGMMA tiles, 64 WGMMA rows] -> original gate-then-up W13 row."""
    tile = torch.arange(WG_TILES, dtype=torch.long, device=device).view(WG_TILES, 1)
    row = torch.arange(64, dtype=torch.long, device=device).view(1, 64)
    warp, r = row >> 4, row & 15
    legacy_tile = 4 * tile + warp
    return (r >> 3) * OUT + 8 * legacy_tile + (r & 7)


def unpack_codes(packed: torch.Tensor) -> torch.Tensor:
    codes = torch.empty((W_ROWS, K), dtype=torch.uint8, device=packed.device)
    codes[:, 0::2] = packed & 15
    codes[:, 1::2] = packed >> 4
    return codes


def pack_w13_natural(weights: dict) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Independent natural-K W13 pack; does not reuse current family-B packed buffers."""
    dev = weights["w13"].device
    rows = w13_row_map(dev)
    q = torch.empty((32, WG_TILES, smoke.STEPS, smoke.THREADS), dtype=torch.int32, device=dev)
    sf = torch.empty((32, WG_TILES, 64, smoke.STEPS), dtype=torch.uint8, device=dev)
    t0 = time.time()
    for e in range(32):
        codes = unpack_codes(weights["w13"][e])
        mapped = codes[rows]
        q[e] = smoke.pack_codes_natural(mapped)
        sf[e] = weights["w13_sf"][e].view(torch.uint8)[rows]
        del codes, mapped
        if e % 8 == 7:
            print(f"OKC| natural W13 packed {e + 1}/32 experts", flush=True)
    gsc = (weights["w13_gs"].float() * smoke.SCALE_BIAS).contiguous()
    torch.cuda.synchronize()
    q_bytes = q.numel() * q.element_size()
    sf_bytes = sf.numel() * sf.element_size()
    print(f"OKC| natural W13 pack {time.time() - t0:.1f}s q={q_bytes / 2**20:.0f}MiB "
          f"sf={sf_bytes / 2**20:.0f}MiB", flush=True)
    return q, sf, gsc


class WgmmaGemm1:
    def __init__(self) -> None:
        src = smoke.CUDA_SRC.replace("WGMMA", smoke.wgmma_asm()) + REAL_KERNEL
        self.mod = cp.RawModule(code=src, options=("--std=c++17", "-arch=sm_90a"))
        self.fn = self.mod.get_function("real_gemm1_wgmma")
        self.fn.max_dynamic_shared_size_bytes = SMEM_BYTES

    @property
    def attrs(self) -> dict[str, int]:
        a = self.fn.attributes
        return {
            "num_regs": int(a.get("num_regs", self.fn.num_regs)),
            "local_size_bytes": int(a.get("local_size_bytes", -1)),
            "shared_size_bytes": int(a.get("shared_size_bytes", -1)),
            "max_dynamic_shared_size_bytes": int(a.get("max_dynamic_shared_size_bytes", -1)),
        }

    def launch(self, q: torch.Tensor, sf: torch.Tensor, gsc: torch.Tensor, x: torch.Tensor,
               cnt: torch.Tensor, routes: torch.Tensor, inter: torch.Tensor, sms: int) -> None:
        args = (
            np.uint64(q.data_ptr()), np.uint64(sf.data_ptr()), np.uint64(gsc.data_ptr()),
            np.uint64(x.data_ptr()), np.uint64(cnt.data_ptr()), np.uint64(routes.data_ptr()),
            np.int32(x.shape[0]), np.uint64(inter.data_ptr()),
        )
        with cp.cuda.ExternalStream(torch.cuda.current_stream().cuda_stream):
            self.fn((sms,), (128,), args, shared_mem=SMEM_BYTES)


def graph(fn):
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        fn()
        fn()
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    out = torch.cuda.CUDAGraph()
    with torch.cuda.graph(out):
        fn()
    torch.cuda.synchronize()
    return out


def replay_us(g: torch.cuda.CUDAGraph, flush: torch.Tensor, flush_out: torch.Tensor) -> float:
    begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    torch.sum(flush, 0, out=flush_out)
    begin.record()
    g.replay()
    end.record()
    end.synchronize()
    return 1000.0 * begin.elapsed_time(end)


def graph_overhead(flush: torch.Tensor, flush_out: torch.Tensor) -> float:
    tiny = torch.zeros(1, device="cuda")
    one = graph(lambda: tiny.add_(1))
    two = graph(lambda: (tiny.add_(1), tiny.add_(1)))
    t1 = statistics.median(replay_us(one, flush, flush_out) for _ in range(40))
    t2 = statistics.median(replay_us(two, flush, flush_out) for _ in range(40))
    return 2 * t1 - t2


def main() -> None:
    weights = reference.generate_weights(reference.WEIGHTS_SEED, device="cuda")
    state = sub.prepare(weights)
    if state["cu"] is None:
        raise SystemExit("current CUDA bank unavailable")
    cu = state["cu"]

    case = dict(batch=1, ctx=80000, layer="sliding", q_len=T, page=1, dist="soft")
    case.update(reference.case_fields({**case, "seed": 1}, weights))
    data = reference.generate_input(**case, seed=1)
    front = reference.ref_front(data, weights)
    ids = front["biased"].topk(TOP_K, dim=-1).indices.to(torch.int32).contiguous()
    start = data["local_start"]
    # Use the real layer's pooled, pre-expert-normalized activation, not a synthetic matrix.
    expert_input = sub._gemm(front["h"].to(torch.bfloat16), state["dense"]["pooler"])
    x = state["pre_expert_norm"](expert_input).contiguous()
    del data, front
    torch.cuda.empty_cache()
    cnt = torch.empty(32, dtype=torch.int32, device="cuda")
    routes = torch.empty(32 * T, dtype=torch.int32, device="cuda")
    ss = torch.empty(T * TOP_K, dtype=torch.float32, device="cuda")
    inter_base = torch.empty((T * TOP_K, OUT), dtype=torch.bfloat16, device="cuda")
    inter_wg = torch.empty_like(inter_base)
    unused_y = torch.empty(1, dtype=torch.float32, device="cuda")
    k = cu["k"]
    k.launch("route_kernel", 1, 1024,
             (sub._p(ids), sub._i(T * TOP_K), sub._i(T), sub._p(start), sub._p(cnt),
              sub._p(routes), sub._p(ss)))
    torch.cuda.synchronize()
    counts = cnt.cpu().tolist()
    routed = sum(counts)
    print(f"OKC| real route local_start={int(start.item())} R={routed} "
          f"counts={sorted(counts, reverse=True)}", flush=True)

    q, sf, gsc = pack_w13_natural(weights)
    wg = WgmmaGemm1()
    baseline_fn = k.fn["gb1_n6_r2_w8"]
    base_attrs = {
        "num_regs": int(baseline_fn.num_regs),
        "local_size_bytes": int(baseline_fn.local_size_bytes),
        "max_dynamic_shared_size_bytes": int(baseline_fn.max_dynamic_shared_size_bytes),
    }
    print(f"OKC| attrs wgmma={wg.attrs} baseline={base_attrs}", flush=True)

    def run_base():
        k.launch("gb1_n6_r2_w8", cu["sms"], 256,
                 (sub._p(cu["w13q"]), sub._p(cu["w13s"]), sub._p(cu["g13"]), sub._p(x),
                  sub._p(cnt), sub._p(routes), sub._i(T), sub._i(512), sub._p(inter_base),
                  sub._p(unused_y), sub._p(ss), sub._p(cu["nw1"])), sub._cu_smem(6))

    def run_wg():
        wg.launch(q, sf, gsc, x, cnt, routes, inter_wg, cu["sms"])

    run_base()
    run_wg()
    torch.cuda.synchronize()
    local = (((ids - start) & 255) < 32).flatten()
    active = local.nonzero().flatten()
    got, ref = inter_wg[active], inter_base[active]
    rel = float((got.float() - ref.float()).norm() / ref.float().norm().clamp(min=1e-12))
    max_abs = float((got.float() - ref.float()).abs().max())
    print(f"OKC| correctness active_rows={active.numel()} rel_l2={rel:.3e} max_abs={max_abs:.3e}", flush=True)

    flush = torch.ones(256 << 20, dtype=torch.int32, device="cuda")
    flush_out = torch.empty((), dtype=torch.int64, device="cuda")
    overhead = graph_overhead(flush, flush_out)
    gb, gw = graph(run_base), graph(run_wg)
    samples_b, samples_w, ratios = [], [], []
    for rep in range(REPS):
        if rep % 2 == 0:
            w = replay_us(gw, flush, flush_out) - overhead
            b = replay_us(gb, flush, flush_out) - overhead
        else:
            b = replay_us(gb, flush, flush_out) - overhead
            w = replay_us(gw, flush, flush_out) - overhead
        samples_w.append(w)
        samples_b.append(b)
        ratios.append(b / max(w, 1e-6))
    med_w = statistics.median(samples_w)
    med_b = statistics.median(samples_b)
    speedup = statistics.median(ratios)
    print(f"OKC| timing overhead={overhead:.2f}us wgmma={med_w:.2f}us "
          f"baseline={med_b:.2f}us speedup={speedup:.4f}x", flush=True)
    print(f"OKC| wgmma_samples={[round(v, 2) for v in samples_w]}", flush=True)
    print(f"OKC| baseline_samples={[round(v, 2) for v in samples_b]}", flush=True)

    result = {
        "experiment": "H22",
        "route_count": routed,
        "counts_desc": sorted(counts, reverse=True),
        "rel_l2": rel,
        "max_abs": max_abs,
        "wgmma_attrs": wg.attrs,
        "baseline_attrs": base_attrs,
        "overhead_us": overhead,
        "wgmma_us": med_w,
        "baseline_us": med_b,
        "speedup": speedup,
        "wgmma_samples_us": samples_w,
        "baseline_samples_us": samples_b,
    }
    out_path = Path("h100_out/h22_wgmma_real_gemm1.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2) + "\n")
    correct = rel <= 3e-3 and wg.attrs["local_size_bytes"] == 0
    fast = speedup >= 1.10
    print(f"OKC| H22 {'PASSED' if correct and fast else 'FAILED'} correct={correct} fast={fast}", flush=True)
    if not correct or not fast:
        raise SystemExit(3)


if __name__ == "__main__":
    main()
