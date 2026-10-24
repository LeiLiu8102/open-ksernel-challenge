"""H21: static 128-CTA stream-K load balancing for qkv_gate M=8.

The incumbent has 144 row-block CTAs, each with eight K-slice warps.  This structural probe
flattens those 1,152 warp tasks and assigns nine consecutive tasks to each of 128 CTAs.  Fixed
per-task partial slots and a last-contributor counter preserve deterministic K-order reduction.
Weights are deliberately uncompressed for the first matched mapping gate.
"""
import json
import os
import sys

import cupy as cp
import numpy as np
import torch

sys.path.insert(0, "tools/h100")
sys.path.insert(0, "muse_bf16_proj")
sys.path.insert(0, "muse_bf16_proj/dev")
from bench import Timer
import mma_gemv as mg
import reference


M = 8
N = 2304
K = 8192
ROW_BLOCKS = N // 16
K_SLICES = 8
WORK_UNITS = ROW_BLOCKS * K_SLICES
CTAS = 128
UNITS_PER_CTA = 9
assert WORK_UNITS == CTAS * UNITS_PER_CTA


SRC = r"""
typedef unsigned short u16;
typedef unsigned int u32;
struct alignas(16) U4 { u32 x, y, z, w; };

__device__ __forceinline__ U4 ldg128(const U4* p) {
  U4 r;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
  return r;
}

__device__ __forceinline__ void mma16816(float* c, const U4& a, u32 b0, u32 b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void store_bf16(void* out, size_t idx, float v) {
  u16 h;
  asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(h) : "f"(v));
  ((u16*)out)[idx] = h;
}

// One work unit is one 16-row output block and one eighth of K.  Its register mapping and
// four-pair rolling prefetch are the uncompressed H14 incumbent's inner loop.
__device__ __forceinline__ void compute_unit(
    int unit, int lane, const U4* __restrict__ W, const u16* __restrict__ X,
    float* __restrict__ partial, int K) {
  const int rb = unit >> 3;
  const int ks = unit & 7;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int k_per_slice = K >> 3;
  const int kstart = ks * k_per_slice;
  const int KB = K / 16;
  const size_t f0 = ((size_t)rb * KB + kstart / 16) * 32 + lane;
  const u16* xq = X + (size_t)g * K + kstart + 8 * t;
  const int npair = k_per_slice / 32;

  float acc[4] = {0.f, 0.f, 0.f, 0.f};
  U4 wb[4][2];
  U4 xb[4];
#pragma unroll
  for (int u = 0; u < 4; ++u) {
    wb[u][0] = ldg128(W + f0 + (size_t)(2 * u) * 32);
    wb[u][1] = ldg128(W + f0 + (size_t)(2 * u + 1) * 32);
    xb[u] = ldg128((const U4*)(xq + 32 * u));
  }

  for (int i = 0; i < npair; i += 4) {
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const U4 a0 = wb[u][0];
      const U4 a1 = wb[u][1];
      const U4 q = xb[u];
      const int nx = i + 4 + u;
      if (nx < npair) {
        wb[u][0] = ldg128(W + f0 + (size_t)(2 * nx) * 32);
        wb[u][1] = ldg128(W + f0 + (size_t)(2 * nx + 1) * 32);
        xb[u] = ldg128((const U4*)(xq + 32 * nx));
      }
      mma16816(acc, a0, q.x, q.y);
      mma16816(acc, a1, q.z, q.w);
    }
  }

  // Fixed slot [unit][16 rows][8 tokens], row-major within the tile.
  float* p = partial + ((size_t)unit * 16 + g) * 8 + 2 * t;
  p[0] = acc[0];
  p[1] = acc[1];
  p[8 * 8] = acc[2];
  p[8 * 8 + 1] = acc[3];
}

__device__ __forceinline__ int contributors(int rb) {
  const int first = (8 * rb) / 9;
  const int last = (8 * rb + 7) / 9;
  return last - first + 1;
}

__device__ __forceinline__ void reduce_row(
    int rb, int tid, const float* __restrict__ partial, void* __restrict__ out, int n) {
  if (tid >= 128) return;
  const int row = tid >> 3;
  const int token = tid & 7;
  float v = partial[((size_t)rb * 8) * 128 + tid];
#pragma unroll
  for (int ks = 1; ks < 8; ++ks)
    v += partial[((size_t)(rb * 8 + ks)) * 128 + tid];
  store_bf16(out, (size_t)token * n + rb * 16 + row, v);
}

extern "C" __global__ void __launch_bounds__(256)
streamk_qkv(const U4* __restrict__ W, const u16* __restrict__ X,
            void* __restrict__ out, float* __restrict__ partial,
            int* __restrict__ counters, int n, int K) {
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int base = blockIdx.x * 9;

  compute_unit(base + warp, lane, W, X, partial, K);
  if (warp == 0) compute_unit(base + 8, lane, W, X, partial, K);

  // Every writer publishes its fixed partial slot before this CTA contributes to either row.
  __syncthreads();
  __threadfence();
  __syncthreads();

  __shared__ int ready0;
  __shared__ int ready1;
  const int rb0 = base / 8;
  const int rb1 = (base + 8) / 8;
  if (tid == 0) {
    ready0 = atomicAdd(counters + rb0, 1) == contributors(rb0) - 1;
    ready1 = atomicAdd(counters + rb1, 1) == contributors(rb1) - 1;
  }
  __syncthreads();

  if (ready0) {
    reduce_row(rb0, tid, partial, out, n);
    __syncthreads();
    if (tid == 0) counters[rb0] = 0;
  }
  __syncthreads();
  if (ready1) {
    reduce_row(rb1, tid, partial, out, n);
    __syncthreads();
    if (tid == 0) counters[rb1] = 0;
  }
}
"""


module = cp.RawModule(code=SRC, options=("--std=c++17", "-arch=sm_90a"))
streamk_kernel = module.get_function("streamk_qkv")

generator = torch.Generator(device="cuda").manual_seed(2101)
w = (torch.randn((N, K), generator=generator, device="cuda") / (K**0.5)).to(torch.bfloat16)
data = reference.generate_input(M, "qkv_gate", seed=2101)
x = data["x"]
raw_packed = mg.Packed(w, comp=False, kperm=True)
compressed_packed = mg.Packed(w, comp=True, kperm=True)

out_candidate = torch.empty((M, N), dtype=torch.bfloat16, device="cuda")
out_raw = torch.empty_like(out_candidate)
out_compressed = torch.empty_like(out_candidate)
partial = torch.empty((WORK_UNITS, 16, M), dtype=torch.float32, device="cuda")
counters = torch.zeros(ROW_BLOCKS, dtype=torch.int32, device="cuda")
raw_ws = torch.zeros(N * M, dtype=torch.float32, device="cuda")
raw_cnt = torch.zeros(ROW_BLOCKS, dtype=torch.int32, device="cuda")
compressed_ws = torch.zeros_like(raw_ws)
compressed_cnt = torch.zeros_like(raw_cnt)
CONTROL_CFG = (8, 1, 1, 8, 4, 1)


def candidate_fn():
    stream = cp.cuda.ExternalStream(torch.cuda.current_stream().cuda_stream)
    streamk_kernel((CTAS,), (256,),
                   (np.uint64(raw_packed.a.data_ptr()), np.uint64(x.data_ptr()),
                    np.uint64(out_candidate.data_ptr()), np.uint64(partial.data_ptr()),
                    np.uint64(counters.data_ptr()), np.int32(N), np.int32(K)),
                   stream=stream)
    return out_candidate


def raw_fn():
    return mg.launch(x, raw_packed, out_raw, raw_ws, raw_cnt, CONTROL_CFG)


def compressed_fn():
    return mg.launch(x, compressed_packed, out_compressed, compressed_ws,
                     compressed_cnt, CONTROL_CFG)


first = candidate_fn().clone()
second = candidate_fn().clone()
raw = raw_fn().clone()
compressed = compressed_fn().clone()
torch.cuda.synchronize()
candidate_ok, candidate_msg = reference.check_implementation(data, second, {"qkv_gate": w})
raw_ok, raw_msg = reference.check_implementation(data, raw, {"qkv_gate": w})
compressed_ok, compressed_msg = reference.check_implementation(data, compressed, {"qkv_gate": w})
repeat_exact = bool(torch.equal(first, second))
attrs = {
    name: getattr(streamk_kernel, name, None)
    for name in ("num_regs", "local_size_bytes", "shared_size_bytes", "max_dynamic_shared_size_bytes")
}
no_spill = attrs["local_size_bytes"] == 0
correctness_gate = bool(candidate_ok and raw_ok and compressed_ok and repeat_exact and no_spill)

result = {
    "shape": {"m": M, "n": N, "k": K},
    "mapping": {
        "row_blocks": ROW_BLOCKS,
        "k_slices_per_row": K_SLICES,
        "work_units": WORK_UNITS,
        "ctas": CTAS,
        "warps_per_cta": 8,
        "units_per_cta": UNITS_PER_CTA,
    },
    "control_cfg": list(CONTROL_CFG),
    "official_checks": {
        "candidate_ok": bool(candidate_ok),
        "candidate": candidate_msg,
        "raw_ok": bool(raw_ok),
        "raw": raw_msg,
        "compressed_ok": bool(compressed_ok),
        "compressed": compressed_msg,
    },
    "repeat_exact": repeat_exact,
    "kernel_attributes": attrs,
    "no_spill": no_spill,
    "correctness_gate": correctness_gate,
    "partial_workspace_bytes": partial.numel() * partial.element_size(),
}

os.makedirs("h100_out", exist_ok=True)
if not correctness_gate:
    print(json.dumps(result, indent=2, sort_keys=True), flush=True)
    with open("h100_out/bf16_h21_streamk.json", "w") as f:
        json.dump(result, f, indent=2, sort_keys=True)
    raise SystemExit("H21 correctness/repeat/spill gate failed")

timer = Timer(64)
candidate_raw_us, raw_us, raw_speedup = timer.paired(candidate_fn, raw_fn)
candidate_compressed_us, compressed_us, compressed_speedup = timer.paired(
    candidate_fn, compressed_fn)
raw_margin_pct = 100.0 * (raw_us - candidate_raw_us) / raw_us
raw_delta_us = raw_us - candidate_raw_us
result["timing"] = {
    "method": "bench.Timer(64), paired alternating order, cold L2",
    "candidate_vs_raw_us": candidate_raw_us,
    "raw_us": raw_us,
    "raw_pair_speedup": raw_speedup,
    "raw_margin_pct": raw_margin_pct,
    "raw_delta_us": raw_delta_us,
    "candidate_vs_compressed_us": candidate_compressed_us,
    "compressed_us": compressed_us,
    "compressed_pair_speedup": compressed_speedup,
    "compression_hurdle_us": candidate_compressed_us - compressed_us,
}
result["performance_gates"] = {
    "raw_margin_ge_5pct": raw_margin_pct >= 5.0,
    "raw_delta_ge_0_5us": raw_delta_us >= 0.5,
}
result["performance_gate"] = all(result["performance_gates"].values())

print(json.dumps(result, indent=2, sort_keys=True), flush=True)
with open("h100_out/bf16_h21_streamk.json", "w") as f:
    json.dump(result, f, indent=2, sort_keys=True)
