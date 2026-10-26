"""H28 Stage A: resident projection-boundary handoff/materialization floor.

Run only after the immutable script hash has been preregistered in
``muse_decode_layer/EXPERIMENTS.md`` and the coordinator authorizes H100 use::

    OKC_H100_IDENTITY=/Users/cokeice/.ssh/nebius_personal \
      OKC_WS=decode-codex tools/h100/run.sh --lock \
      python muse_decode_layer/dev/h28_resident_boundary_floor.py

This is deliberately not a projection-core benchmark.  The paired control and
candidate both source the same BF16-rounded producer result.  The control only
materializes the two projection epilogues; the candidate executes the exact
planned resident boundary topology, including the sliced-unpooler ownership
handoff, two row norms per boundary, and final FP32/BF16 stores.  A pass only
authorizes a production-core Stage B.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import statistics
import sys

import numpy as np
import torch


HERE = Path(__file__).resolve().parent
PROBLEM = HERE.parent
ROOT = PROBLEM.parent
sys.path.insert(0, str(ROOT / "tools" / "h100"))
from bench import Timer  # noqa: E402


EXPERIMENT = "H28"
BASE = PROBLEM / "dev" / "versions" / "submission_h23_attn_h08.py"
BASE_SHA256 = "ee0bb762bd227ab8367276d6410becb83d99b5402cf3bbd85be727114e38e741"
OUTPUT = ROOT / "h100_out" / "decode_h28_resident_boundary_floor.json"

TOKENS = (1, 8, 16, 32)
HIDDEN = 8192
SLICED = 1024
GRID = 128
BLOCK = 128
SMS = 132
REPS = 48
SEED = 2801

# H27 complete-work ceiling minus 1.0 us reserved for the two real projection
# cores and their scheduling/register-pressure integration.
DELTA_CEILING_US = {1: 3.21, 8: 3.45, 16: 2.59, 32: 2.69}
STREAM_REL_L2 = 3.0e-4
BF16_REL_L2 = 3.0e-3


CUDA_SRC = r"""
#include <cooperative_groups.h>
#include <cuda_bf16.h>

namespace cg = cooperative_groups;
using bf16 = __nv_bfloat16;

constexpr int H = 8192;
constexpr int HS = 1024;
constexpr int GRID_CTAS = 128;

template <int TOK>
__device__ __forceinline__ float reduce64(float value) {
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  __shared__ float warp_sums[4];
#pragma unroll
  for (int offset = 16; offset; offset >>= 1)
    value += __shfl_down_sync(0xffffffffu, value, offset);
  if (lane == 0) warp_sums[warp] = value;
  __syncthreads();
  float total = 0.0f;
  if (threadIdx.x == 0)
    total = warp_sums[0] + warp_sums[1] + warp_sums[2] + warp_sums[3];
  __syncthreads();
  return total;
}

template <int TOK, bool IS_SLICED>
__device__ __forceinline__ void control_body(
    const bf16* __restrict__ projected,
    bf16* __restrict__ materialized) {
  const int cols_per_cta = IS_SLICED ? 8 : 64;
  const int col = blockIdx.x * cols_per_cta + threadIdx.x;
  const int width = IS_SLICED ? HS : H;
  if (threadIdx.x < cols_per_cta) {
#pragma unroll
    for (int t = 0; t < TOK; ++t)
      materialized[(size_t)t * width + col] = projected[(size_t)t * width + col];
  }
}

template <int TOK, bool IS_SLICED>
__device__ __forceinline__ void fused_body(
    const bf16* __restrict__ projected,
    bf16* __restrict__ remap,
    const float* __restrict__ stream,
    const bf16* __restrict__ post_gain,
    const float* __restrict__ alpha,
    const float* __restrict__ beta,
    const bf16* __restrict__ next_gain,
    float* __restrict__ partial1,
    float* __restrict__ partial2,
    float* __restrict__ inv1,
    float* __restrict__ inv2,
    float* __restrict__ out_stream,
    bf16* __restrict__ out_hidden) {
  cg::grid_group grid = cg::this_grid();
  const int bid = blockIdx.x;
  const int tid = threadIdx.x;

  // The future sliced producer has 128 producer CTAs, each owning eight of the
  // 1024 projected columns.  The boundary owns 64 final columns per CTA.  This
  // write + cooperative handoff + reload is the ownership remap; it is not
  // treated as a free layout change.
  if constexpr (IS_SLICED) {
    if (tid < 8) {
      const int producer_col = bid * 8 + tid;
#pragma unroll
      for (int t = 0; t < TOK; ++t)
        remap[(size_t)t * HS + producer_col] = projected[(size_t)t * HS + producer_col];
    }
    grid.sync();
  }

  const bool active = tid < 64;
  const int col = bid * 64 + tid;
  const float pg = active ? __bfloat162float(post_gain[col]) : 0.0f;
  const float av = active ? alpha[col] : 0.0f;
  const float bv = active ? beta[col] : 0.0f;
  const float ng = active ? __bfloat162float(next_gain[col]) : 0.0f;
  float value[TOK];

#pragma unroll
  for (int t = 0; t < TOK; ++t) {
    float p = 0.0f;
    if (active) {
      if constexpr (IS_SLICED) {
        if (col < HS) p = __bfloat162float(remap[(size_t)t * HS + col]);
      } else {
        p = __bfloat162float(projected[(size_t)t * H + col]);
      }
    }
    value[t] = p * pg;
    const float square_sum = reduce64<TOK>(value[t] * value[t]);
    if (tid == 0) partial1[(size_t)t * GRID_CTAS + bid] = square_sum;
  }
  grid.sync();

  if (bid == 0 && tid < TOK) {
    float total = 0.0f;
#pragma unroll
    for (int b = 0; b < GRID_CTAS; ++b)
      total += partial1[(size_t)tid * GRID_CTAS + b];
    inv1[tid] = rsqrtf(total * (1.0f / H) + 1.0e-8f);
  }
  grid.sync();

#pragma unroll
  for (int t = 0; t < TOK; ++t) {
    const float s = active
        ? av * stream[(size_t)t * H + col] + bv * value[t] * inv1[t]
        : 0.0f;
    value[t] = s;
    const float square_sum = reduce64<TOK>(s * s);
    if (tid == 0) partial2[(size_t)t * GRID_CTAS + bid] = square_sum;
  }
  grid.sync();

  if (bid == 0 && tid < TOK) {
    float total = 0.0f;
#pragma unroll
    for (int b = 0; b < GRID_CTAS; ++b)
      total += partial2[(size_t)tid * GRID_CTAS + b];
    inv2[tid] = rsqrtf(total * (1.0f / H) + 1.0e-5f);
  }
  grid.sync();

  if (active) {
#pragma unroll
    for (int t = 0; t < TOK; ++t) {
      const size_t offset = (size_t)t * H + col;
      out_stream[offset] = value[t];
      out_hidden[offset] = __float2bfloat16_rn(value[t] * inv2[t] * ng);
    }
  }
}

#define DECLARE_TOKENS(TOK) \
extern "C" __global__ __launch_bounds__(128) \
void control_full_t##TOK(const bf16* p, bf16* m) { control_body<TOK, false>(p, m); } \
extern "C" __global__ __launch_bounds__(128) \
void control_slice_t##TOK(const bf16* p, bf16* m) { control_body<TOK, true>(p, m); } \
extern "C" __global__ __launch_bounds__(128) \
void fused_full_t##TOK(const bf16* p, bf16* r, const float* s, const bf16* pg, \
                       const float* a, const float* b, const bf16* ng, \
                       float* p1, float* p2, float* i1, float* i2, \
                       float* os, bf16* oh) { \
  fused_body<TOK, false>(p, r, s, pg, a, b, ng, p1, p2, i1, i2, os, oh); \
} \
extern "C" __global__ __launch_bounds__(128) \
void fused_slice_t##TOK(const bf16* p, bf16* r, const float* s, const bf16* pg, \
                        const float* a, const float* b, const bf16* ng, \
                        float* p1, float* p2, float* i1, float* i2, \
                        float* os, bf16* oh) { \
  fused_body<TOK, true>(p, r, s, pg, a, b, ng, p1, p2, i1, i2, os, oh); \
}

DECLARE_TOKENS(1)
DECLARE_TOKENS(8)
DECLARE_TOKENS(16)
DECLARE_TOKENS(32)
"""


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _fptr(fn) -> int:
    for obj in (fn, getattr(fn, "kernel", None)):
        ptr = getattr(obj, "ptr", None)
        if ptr is not None:
            return int(ptr)
    raise AttributeError("no CUfunction pointer")


def _ptr(tensor: torch.Tensor) -> np.uint64:
    return np.uint64(tensor.data_ptr())


def _launch(cp, fn, args) -> None:
    stream = cp.cuda.ExternalStream(torch.cuda.current_stream().cuda_stream)
    fn((GRID,), (BLOCK,), args, stream=stream)


def _rel_l2(actual: torch.Tensor, expected: torch.Tensor) -> float:
    actual = actual.float()
    expected = expected.float()
    return float(torch.linalg.vector_norm(actual - expected) /
                 torch.linalg.vector_norm(expected).clamp_min(1.0e-12))


def _reference(projected, stream, post_gain, alpha, beta, next_gain, sliced):
    branch = projected.float()
    if sliced:
        branch = torch.nn.functional.pad(branch, (0, HIDDEN - SLICED))
    branch = branch * post_gain.float()
    inv1 = torch.rsqrt(torch.mean(branch.square(), dim=1, keepdim=True) + 1.0e-8)
    out_stream = alpha * stream + beta * branch * inv1
    inv2 = torch.rsqrt(torch.mean(out_stream.square(), dim=1, keepdim=True) + 1.0e-5)
    out_hidden = (out_stream * inv2 * next_gain.float()).to(torch.bfloat16)
    return out_stream, out_hidden


def _paired_delta(timer: Timer, candidate, control):
    candidate_graph = timer._graph(candidate)
    control_graph = timer._graph(control)
    candidate_us, control_us = [], []
    for rep in range(timer.reps):
        order = ((candidate_graph, candidate_us), (control_graph, control_us))
        if rep & 1:
            order = tuple(reversed(order))
        for graph, samples in order:
            samples.append(timer._replays(graph, 1)[0] - timer.overhead)
    deltas = [candidate_time - control_time
              for candidate_time, control_time in zip(candidate_us, control_us)]
    return {
        "candidate_median_us": statistics.median(candidate_us),
        "control_median_us": statistics.median(control_us),
        "paired_delta_median_us": statistics.median(deltas),
        "paired_delta_min_us": min(deltas),
        "paired_delta_max_us": max(deltas),
        "paired_delta_samples_us": deltas,
    }


def _traffic(tokens: int, second_sliced: bool) -> dict:
    def one(sliced: bool) -> dict:
        projected_cols = SLICED if sliced else HIDDEN
        return {
            "projected_source_read": 2 * tokens * projected_cols,
            "sliced_remap_write": 2 * tokens * SLICED if sliced else 0,
            "sliced_remap_read": 2 * tokens * SLICED if sliced else 0,
            "stream_read": 4 * tokens * HIDDEN,
            "gain_coefficient_read": 12 * HIDDEN,
            "partial_write_read": 2 * 2 * tokens * GRID * 4,
            "inverse_norm_write": 2 * tokens * 4,
            "inverse_norm_logical_read": 2 * tokens * HIDDEN * 4,
            "stream_write": 4 * tokens * HIDDEN,
            "hidden_write": 2 * tokens * HIDDEN,
            "cooperative_grid_handoffs": 5 if sliced else 4,
        }

    return {"o_full": one(False), "unpooler": one(second_sliced)}


def main() -> None:
    import cupy as cp

    script_hash = _sha256(Path(__file__))
    base_hash = _sha256(BASE)
    if base_hash != BASE_SHA256:
        raise RuntimeError(f"frozen H23 hash mismatch: {base_hash}")
    props = torch.cuda.get_device_properties(0)
    if props.multi_processor_count != SMS:
        raise RuntimeError(f"H28 is calibrated for 132 SMs, got {props.multi_processor_count}")

    module = cp.RawModule(
        code=CUDA_SRC,
        options=("--std=c++17", "-arch=sm_90a", "--use_fast_math"),
        enable_cooperative_groups=True,
    )
    functions = {}
    for tokens in TOKENS:
        for kind in ("control_full", "control_slice", "fused_full", "fused_slice"):
            functions[(tokens, kind)] = module.get_function(f"{kind}_t{tokens}")

    generator = torch.Generator(device="cuda").manual_seed(SEED)
    result = {
        "experiment": EXPERIMENT,
        "script_sha256": script_hash,
        "base": {"path": str(BASE.relative_to(ROOT)), "sha256": base_hash},
        "device": {"name": props.name, "sms": props.multi_processor_count},
        "method": f"Timer({REPS}) graphs, alternating paired cold-L2; median(candidate-control)",
        "geometry": {"grid_ctas": GRID, "threads_per_cta": BLOCK},
        "shapes": {},
    }
    all_correct = True
    all_resources = True
    timing_cases = []

    for tokens in TOKENS:
        second_sliced = tokens <= 8
        second_width = SLICED if second_sliced else HIDDEN
        projected1 = (0.25 * torch.randn((tokens, HIDDEN), generator=generator, device="cuda")).to(torch.bfloat16)
        projected2 = (0.25 * torch.randn((tokens, second_width), generator=generator, device="cuda")).to(torch.bfloat16)
        stream1 = torch.randn((tokens, HIDDEN), generator=generator, device="cuda", dtype=torch.float32)
        stream2 = torch.randn((tokens, HIDDEN), generator=generator, device="cuda", dtype=torch.float32)

        def weights():
            post = (1.0 + 0.05 * torch.randn(HIDDEN, generator=generator, device="cuda")).to(torch.bfloat16)
            alpha = 0.8 + 0.05 * torch.randn(HIDDEN, generator=generator, device="cuda")
            beta = 0.6 + 0.05 * torch.randn(HIDDEN, generator=generator, device="cuda")
            nxt = (1.0 + 0.05 * torch.randn(HIDDEN, generator=generator, device="cuda")).to(torch.bfloat16)
            return post, alpha, beta, nxt

        post1, alpha1, beta1, next1 = weights()
        post2, alpha2, beta2, next2 = weights()

        materialized1 = torch.empty_like(projected1)
        materialized2 = torch.empty_like(projected2)
        p11 = torch.empty((tokens, GRID), dtype=torch.float32, device="cuda")
        p12 = torch.empty_like(p11)
        p21 = torch.empty_like(p11)
        p22 = torch.empty_like(p11)
        i11 = torch.empty(tokens, dtype=torch.float32, device="cuda")
        i12 = torch.empty_like(i11)
        i21 = torch.empty_like(i11)
        i22 = torch.empty_like(i11)
        out_s1 = torch.empty_like(stream1)
        out_s2 = torch.empty_like(stream2)
        out_h1 = torch.empty((tokens, HIDDEN), dtype=torch.bfloat16, device="cuda")
        out_h2 = torch.empty_like(out_h1)

        full_control = functions[(tokens, "control_full")]
        second_control = functions[(tokens, "control_slice" if second_sliced else "control_full")]
        full_fused = functions[(tokens, "fused_full")]
        second_fused = functions[(tokens, "fused_slice" if second_sliced else "fused_full")]

        def control_pair(full_control=full_control, second_control=second_control,
                         projected1=projected1, projected2=projected2,
                         materialized1=materialized1, materialized2=materialized2):
            _launch(cp, full_control, (_ptr(projected1), _ptr(materialized1)))
            _launch(cp, second_control, (_ptr(projected2), _ptr(materialized2)))
            return materialized2

        def fused_pair(full_fused=full_fused, second_fused=second_fused,
                       projected1=projected1, projected2=projected2,
                       materialized1=materialized1, materialized2=materialized2,
                       stream1=stream1, stream2=stream2,
                       post1=post1, post2=post2, alpha1=alpha1, alpha2=alpha2,
                       beta1=beta1, beta2=beta2, next1=next1, next2=next2,
                       p11=p11, p12=p12, p21=p21, p22=p22,
                       i11=i11, i12=i12, i21=i21, i22=i22,
                       out_s1=out_s1, out_s2=out_s2, out_h1=out_h1, out_h2=out_h2):
            _launch(cp, full_fused,
                    (_ptr(projected1), _ptr(materialized1), _ptr(stream1), _ptr(post1),
                     _ptr(alpha1), _ptr(beta1), _ptr(next1), _ptr(p11), _ptr(p12),
                     _ptr(i11), _ptr(i12), _ptr(out_s1), _ptr(out_h1)))
            _launch(cp, second_fused,
                    (_ptr(projected2), _ptr(materialized2), _ptr(stream2), _ptr(post2),
                     _ptr(alpha2), _ptr(beta2), _ptr(next2), _ptr(p21), _ptr(p22),
                     _ptr(i21), _ptr(i22), _ptr(out_s2), _ptr(out_h2)))
            return out_h2

        control_pair()
        fused_pair()
        torch.cuda.synchronize()
        control_exact = bool(torch.equal(materialized1, projected1) and
                             torch.equal(materialized2, projected2))
        ref_s1, ref_h1 = _reference(projected1, stream1, post1, alpha1, beta1, next1, False)
        ref_s2, ref_h2 = _reference(projected2, stream2, post2, alpha2, beta2, next2, second_sliced)
        errors = {
            "stream1_rel_l2": _rel_l2(out_s1, ref_s1),
            "hidden1_rel_l2": _rel_l2(out_h1, ref_h1),
            "stream2_rel_l2": _rel_l2(out_s2, ref_s2),
            "hidden2_rel_l2": _rel_l2(out_h2, ref_h2),
        }
        first = (out_s1.clone(), out_h1.clone(), out_s2.clone(), out_h2.clone())
        fused_pair()
        second = (out_s1.clone(), out_h1.clone(), out_s2.clone(), out_h2.clone())
        torch.cuda.synchronize()
        repeat_exact = all(torch.equal(a, b) for a, b in zip(first, second))
        correctness = (control_exact and repeat_exact and
                       max(errors["stream1_rel_l2"], errors["stream2_rel_l2"]) <= STREAM_REL_L2 and
                       max(errors["hidden1_rel_l2"], errors["hidden2_rel_l2"]) <= BF16_REL_L2)

        resources = {}
        resource_ok = True
        for label, fn in (("o_full", full_fused), ("unpooler", second_fused)):
            attrs = fn.attributes
            occupancy = int(cp.cuda.driver.occupancyMaxActiveBlocksPerMultiprocessor(
                _fptr(fn), BLOCK, 0))
            entry = {
                "registers": int(attrs.get("num_regs", -1)),
                "local_bytes": int(attrs.get("local_size_bytes", -1)),
                "static_shared_bytes": int(attrs.get("shared_size_bytes", -1)),
                "occupancy_cta_per_sm": occupancy,
                "cooperative_capacity_ctas": occupancy * SMS,
            }
            entry["gate"] = (entry["local_bytes"] == 0 and
                             entry["cooperative_capacity_ctas"] >= GRID)
            resources[label] = entry
            resource_ok &= entry["gate"]

        shape = {
            "tokens": tokens,
            "second_boundary": "sliced" if second_sliced else "full",
            "traffic_bytes_and_handoffs": _traffic(tokens, second_sliced),
            "validation": {"control_byte_exact": control_exact,
                           "repeat_byte_exact": repeat_exact, **errors},
            "correctness_gate": correctness,
            "resources": resources,
            "resource_gate": resource_ok,
            "delta_ceiling_us": DELTA_CEILING_US[tokens],
        }
        result["shapes"][str(tokens)] = shape
        all_correct &= correctness
        all_resources &= resource_ok
        timing_cases.append((tokens, fused_pair, control_pair))

    result["correctness_resource_gate"] = all_correct and all_resources
    OUTPUT.parent.mkdir(exist_ok=True)
    if not result["correctness_resource_gate"]:
        OUTPUT.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
        print(json.dumps(result, indent=2, sort_keys=True), flush=True)
        raise SystemExit("H28 correctness/resource/residency gate failed; stop before timing")

    timer = Timer(REPS)
    all_performance = True
    for tokens, fused_pair, control_pair in timing_cases:
        timing = _paired_delta(timer, fused_pair, control_pair)
        timing["delta_ceiling_us"] = DELTA_CEILING_US[tokens]
        timing["gate"] = timing["paired_delta_median_us"] <= DELTA_CEILING_US[tokens]
        result["shapes"][str(tokens)]["timing"] = timing
        result["shapes"][str(tokens)]["performance_gate"] = timing["gate"]
        all_performance &= timing["gate"]

    result["performance_gate"] = all_performance
    OUTPUT.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, indent=2, sort_keys=True), flush=True)
    if not all_performance:
        raise SystemExit("H28 Stage-A delta gate failed; stop without Stage B or topology sweep")


if __name__ == "__main__":
    main()
