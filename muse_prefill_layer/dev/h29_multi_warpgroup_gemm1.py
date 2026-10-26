#!/usr/bin/env python3
"""H29: fixed four-warpgroup/shared-X WGMMA GEMM1 gate.

This does not modify the submission.  It reuses H22's exact current/E04 route,
independent natural-K W13 pack and timing utilities, but groups four adjacent
64-raw-row WGMMA tiles in one 512-thread CTA.  The four aligned warpgroups share
one two-stage X ring and together cover the same 256 raw rows as the current
gb1_n6_r2_w8 baseline.
"""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import statistics
import sys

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


h22 = load(os.path.join(PROBLEM, "dev", "wgmma_real_gemm1.py"), "h29_h22")
reference = h22.reference
sub = h22.sub
smoke = h22.smoke

T = h22.T
TOP_K = h22.TOP_K
OUT = h22.OUT
SMEM_BYTES = h22.SMEM_BYTES
REPS = 15
GRID = 132
THREADS = 512


MULTI_REAL_KERNEL = r"""
__device__ __forceinline__ u16 multi_f2bf(float x) {
  u16 out;
  asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(out) : "f"(x));
  return out;
}

__device__ __forceinline__ void stage_multi_x(
    const u16* __restrict__ src, const int* __restrict__ list, int M, int e,
    int col0, int ce, u32 sb, int tid, int stage, int sg) {
  // Eight threads cooperate on each token row.  Together the 512 threads issue
  // exactly one 64x512-BF16 stage, shared by all four consumer warpgroups.
  const int row = tid & 63;
  const int shard = tid >> 6;
  const int idx = min(col0 + row, ce - 1);
  const int p = list[(size_t)e * M + idx];
  const int xrow = p >> 3;
  for (int c16 = shard; c16 < 64; c16 += 8) {
    const int atom = c16 >> 3;
    const int ch = c16 & 7;
    const u32 dst = sb + stage * STAGE + atom * ATOM + row * 128 + ((ch ^ (row & 7)) << 4);
    cp_async16(dst, src + (size_t)xrow * KDIM + sg * 512 + c16 * 8);
  }
}

extern "C" __global__ void __launch_bounds__(512, 1) multi_gemm1_wgmma(
    const u32* __restrict__ wq, const unsigned char* __restrict__ sf,
    const float* __restrict__ gsc, const u16* __restrict__ src,
    const int* __restrict__ cnt, const int* __restrict__ list, int M,
    u16* __restrict__ inter) {
  const int tid = threadIdx.x;
  const int wg = tid >> 7;
  const int wg_tid = tid & 127;
  const int lane = tid & 31;
  const int wg_warp = wg_tid >> 5;
  const int g = lane >> 2;
  const int t = lane & 3;
  const u32 sb = smem_u32(smem);

  // Every warp constructs the same expert prefix.  One CTA item is one token
  // chunk x four adjacent 64-row WGMMA tiles.
  const int c = cnt[lane];
  const int nch = (c + 63) >> 6;
  const int items = nch * 32;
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
    const int wg_tile = tile_group * 4 + wg;
    const int tile = e * 128 + wg_tile;

    float acc[32];
#pragma unroll
    for (int i = 0; i < 32; ++i) acc[i] = 0.f;

    stage_multi_x(src, list, M, e, col0, ce, sb, tid, 0, 0);
    cp_commit();
#pragma unroll 1
    for (int sg = 0; sg < 8; ++sg) {
      cp_wait<0>();
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      __syncthreads();
      if (sg + 1 < 8) {
        stage_multi_x(src, list, M, e, col0, ce, sb, tid, (sg + 1) & 1, sg + 1);
        cp_commit();
      }
#pragma unroll
      for (int d = 0; d < 8; ++d) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const int step = sg * 32 + d * 4 + j;
          const u32 q = wq[((size_t)tile * NSTEPS + step) * 128 + wg_tid];
          u32 s_lo, s_hi, a0, a1, a2, a3;
          scales_for(sf, tile, wg_warp, g, step, s_lo, s_hi);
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
    const int out_col = wg_tile * 32 + wg_warp * 8 + g;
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
          inter[(size_t)p * 4096 + out_col] = multi_f2bf(v);
        }
      }
    }
  }
}
"""


class MultiWgmmaGemm1:
    def __init__(self) -> None:
        src = smoke.CUDA_SRC.replace("WGMMA", smoke.wgmma_asm()) + MULTI_REAL_KERNEL
        self.mod = cp.RawModule(code=src, options=("--std=c++17", "-arch=sm_90a"))
        self.fn = self.mod.get_function("multi_gemm1_wgmma")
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

    def launch(
        self,
        q: torch.Tensor,
        sf: torch.Tensor,
        gsc: torch.Tensor,
        x: torch.Tensor,
        cnt: torch.Tensor,
        routes: torch.Tensor,
        inter: torch.Tensor,
    ) -> None:
        args = (
            np.uint64(q.data_ptr()),
            np.uint64(sf.data_ptr()),
            np.uint64(gsc.data_ptr()),
            np.uint64(x.data_ptr()),
            np.uint64(cnt.data_ptr()),
            np.uint64(routes.data_ptr()),
            np.int32(x.shape[0]),
            np.uint64(inter.data_ptr()),
        )
        with cp.cuda.ExternalStream(torch.cuda.current_stream().cuda_stream):
            self.fn((GRID,), (THREADS,), args, shared_mem=SMEM_BYTES)


def main() -> None:
    props = torch.cuda.get_device_properties(0)
    if props.multi_processor_count != GRID:
        raise SystemExit(f"H29 requires fixed {GRID}-SM H100, got {props.multi_processor_count} SMs")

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
    expert_input = sub._gemm(front["h"].to(torch.bfloat16), state["dense"]["pooler"])
    x = state["pre_expert_norm"](expert_input).contiguous()
    del data, front
    torch.cuda.empty_cache()

    cnt = torch.empty(32, dtype=torch.int32, device="cuda")
    routes = torch.empty(32 * T, dtype=torch.int32, device="cuda")
    ss = torch.empty(T * TOP_K, dtype=torch.float32, device="cuda")
    inter_base = torch.full((T * TOP_K, OUT), torch.nan, dtype=torch.bfloat16, device="cuda")
    inter_multi_a = torch.full_like(inter_base, torch.nan)
    inter_multi_b = torch.full_like(inter_base, torch.nan)
    unused_y = torch.empty(1, dtype=torch.float32, device="cuda")
    k = cu["k"]
    k.launch(
        "route_kernel",
        1,
        1024,
        (
            sub._p(ids),
            sub._i(T * TOP_K),
            sub._i(T),
            sub._p(start),
            sub._p(cnt),
            sub._p(routes),
            sub._p(ss),
        ),
    )
    torch.cuda.synchronize()
    counts = cnt.cpu().tolist()
    routed = sum(counts)
    print(
        f"OKC| real route local_start={int(start.item())} R={routed} "
        f"counts={sorted(counts, reverse=True)}",
        flush=True,
    )

    q, sf, gsc = h22.pack_w13_natural(weights)
    multi = MultiWgmmaGemm1()
    baseline_fn = k.fn["gb1_n6_r2_w8"]
    base_attrs = {
        "num_regs": int(baseline_fn.num_regs),
        "local_size_bytes": int(baseline_fn.local_size_bytes),
        "max_dynamic_shared_size_bytes": int(baseline_fn.max_dynamic_shared_size_bytes),
    }
    print(f"OKC| attrs multi={multi.attrs} baseline={base_attrs}", flush=True)

    def run_base() -> None:
        k.launch(
            "gb1_n6_r2_w8",
            cu["sms"],
            256,
            (
                sub._p(cu["w13q"]),
                sub._p(cu["w13s"]),
                sub._p(cu["g13"]),
                sub._p(x),
                sub._p(cnt),
                sub._p(routes),
                sub._i(T),
                sub._i(512),
                sub._p(inter_base),
                sub._p(unused_y),
                sub._p(ss),
                sub._p(cu["nw1"]),
            ),
            sub._cu_smem(6),
        )

    def run_multi_a() -> None:
        multi.launch(q, sf, gsc, x, cnt, routes, inter_multi_a)

    def run_multi_b() -> None:
        multi.launch(q, sf, gsc, x, cnt, routes, inter_multi_b)

    run_base()
    run_multi_a()
    run_multi_b()
    torch.cuda.synchronize()
    local = (((ids - start) & 255) < 32).flatten()
    active = local.nonzero().flatten()
    got = inter_multi_a[active]
    ref = inter_base[active]
    got_repeat = inter_multi_b[active]
    finite = bool(torch.isfinite(got.float()).all() and torch.isfinite(ref.float()).all())
    repeat = bool(torch.equal(got, got_repeat))
    rel = float((got.float() - ref.float()).norm() / ref.float().norm().clamp(min=1e-12))
    max_abs = float((got.float() - ref.float()).abs().max())
    print(
        f"OKC| correctness active_rows={active.numel()} finite={finite} repeat={repeat} "
        f"rel_l2={rel:.3e} max_abs={max_abs:.3e}",
        flush=True,
    )

    flush = torch.ones(256 << 20, dtype=torch.int32, device="cuda")
    flush_out = torch.empty((), dtype=torch.int64, device="cuda")
    overhead = h22.graph_overhead(flush, flush_out)
    gb = h22.graph(run_base)
    gm = h22.graph(run_multi_a)
    samples_b: list[float] = []
    samples_m: list[float] = []
    ratios: list[float] = []
    for rep in range(REPS):
        if rep % 2 == 0:
            m = h22.replay_us(gm, flush, flush_out) - overhead
            b = h22.replay_us(gb, flush, flush_out) - overhead
        else:
            b = h22.replay_us(gb, flush, flush_out) - overhead
            m = h22.replay_us(gm, flush, flush_out) - overhead
        samples_m.append(m)
        samples_b.append(b)
        ratios.append(b / max(m, 1e-6))
    med_m = statistics.median(samples_m)
    med_b = statistics.median(samples_b)
    speedup = statistics.median(ratios)
    print(
        f"OKC| timing overhead={overhead:.2f}us multi={med_m:.2f}us "
        f"baseline={med_b:.2f}us speedup={speedup:.4f}x",
        flush=True,
    )
    print(f"OKC| multi_samples={[round(v, 2) for v in samples_m]}", flush=True)
    print(f"OKC| baseline_samples={[round(v, 2) for v in samples_b]}", flush=True)

    result = {
        "experiment": "H29",
        "topology": {
            "grid": GRID,
            "threads": THREADS,
            "warpgroups": 4,
            "tm": 64,
            "stages": 2,
            "shared_x_bytes": SMEM_BYTES,
        },
        "route_count": routed,
        "counts_desc": sorted(counts, reverse=True),
        "finite": finite,
        "bitwise_repeat": repeat,
        "rel_l2": rel,
        "max_abs": max_abs,
        "multi_attrs": multi.attrs,
        "baseline_attrs": base_attrs,
        "overhead_us": overhead,
        "multi_us": med_m,
        "baseline_us": med_b,
        "speedup": speedup,
        "multi_samples_us": samples_m,
        "baseline_samples_us": samples_b,
    }
    out_path = Path("h100_out/h29_multi_warpgroup_gemm1.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2) + "\n")

    correct = finite and repeat and rel <= 3e-3
    resources = multi.attrs["local_size_bytes"] == 0
    fast = med_m <= 285.0 and speedup >= 1.22
    passed = correct and resources and fast
    print(
        f"OKC| H29 {'PASSED' if passed else 'FAILED'} correct={correct} "
        f"resources={resources} fast={fast}",
        flush=True,
    )
    if not passed:
        raise SystemExit(3)


if __name__ == "__main__":
    main()
