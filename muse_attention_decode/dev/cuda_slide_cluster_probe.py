"""H100 H16: cluster-local merge for the fixed decode-1 sliding shape.

This is a focused probe, not a submission kernel.  It holds the 16 BLOCK_N=128
partials for each KV head in cluster shared memory.  Cluster rank 0 merges them
through DSMEM and writes the final output, avoiding H08's global workspace,
counter, and last-arriver reread.

Run on the rented H100::

    OKC_H100_IDENTITY=/Users/cokeice/.ssh/nebius_personal OKC_WS=attn-h16-cluster \
        tools/h100/run.sh --lock python \
        muse_attention_decode/dev/cuda_slide_cluster_probe.py --reps 31
"""

from __future__ import annotations

import argparse
import os
import statistics
import sys

import cupy as cp
import numpy as np
import torch


HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
import reference  # noqa: E402

sys.path.insert(0, HERE)
import h08  # noqa: E402


BATCH = 1
HQ = 16
HKV = 2
G = HQ // HKV
D = 64
SPLITS = 16
BN = 128
THREADS = 256
BLOCKS = HKV * SPLITS
LOG2E = 1.4426950408889634
LATENCY_GATE_US = 6.5


CUDA_SRC = r"""
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_fp16.h>
#include <math_constants.h>

typedef unsigned int u32;

constexpr int HQ = 16;
constexpr int HKV = 2;
constexpr int G = 8;
constexpr int D = 64;
constexpr int SPLITS = 16;
constexpr int BN = 128;
constexpr int THREADS = 256;
constexpr int QKV_STRIDE = (2 * HQ + 2 * HKV) * D;

__device__ __forceinline__ float warp_sum(float x) {
#pragma unroll
  for (int d = 16; d; d >>= 1) x += __shfl_down_sync(0xffffffffu, x, d);
  return __shfl_sync(0xffffffffu, x, 0);
}

__device__ __forceinline__ half fp8_to_half(unsigned char raw) {
  __nv_fp8_e4m3 x;
  x.__x = raw;
  return static_cast<half>(x);
}

__device__ __forceinline__ unsigned char float_to_fp8(float x) {
  const __nv_fp8_e4m3 y(x);
  return y.__x;
}

__device__ __forceinline__ void rope_cs(float angle, float& c, float& s) {
  // Match H08's explicit reduction before sin/cos for positions near 80K.
  const float k = floorf(angle * 0.15915494309189535f + 0.5f);
  float r = angle - k * 6.28125f;
  r -= k * 0.0019353071795864769f;
  sincosf(r, &s, &c);
}

__device__ __forceinline__ u32 smem_addr(const void* p) {
  u32 r;
  asm("{ .reg .u64 t; cvta.to.shared.u64 t, %1; cvt.u32.u64 %0, t; }"
      : "=r"(r) : "l"(p));
  return r;
}

__device__ __forceinline__ float ld_cluster(u32 local_addr, u32 rank) {
  u32 remote;
  float value;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;"
               : "=r"(remote) : "r"(local_addr), "r"(rank));
  asm volatile("ld.shared::cluster.f32 %0, [%1];"
               : "=f"(value) : "r"(remote) : "memory");
  return value;
}

__device__ __forceinline__ void cluster_sync() {
  asm volatile("barrier.cluster.arrive.release.aligned;\n"
               "barrier.cluster.wait.acquire.aligned;" ::: "memory");
}

__device__ __forceinline__ u32 cluster_rank() {
  u32 rank;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(rank));
  return rank;
}

extern "C" __global__ void __launch_bounds__(THREADS) __cluster_dims__(SPLITS, 1, 1)
slide_cluster(
    const __nv_bfloat16* __restrict__ qkv,
    unsigned char* __restrict__ kc,
    unsigned char* __restrict__ vc,
    const int* __restrict__ page_table,
    const int* __restrict__ seq_lens,
    const long long* __restrict__ cache_loc,
    const float* __restrict__ inv_freq,
    const float* __restrict__ k_scale,
    const float* __restrict__ v_scale,
    __nv_bfloat16* __restrict__ out,
    int pt_stride,
    int qkv_stride,
    float q_scale) {
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int split = blockIdx.x & (SPLITS - 1);
  const int h = blockIdx.x >> 4;
  const u32 rank = cluster_rank();

  __shared__ __align__(128) half k_tile[BN * D];
  __shared__ __align__(128) half v_tile[BN * D];
  __shared__ __align__(128) float scores[G * BN];
  __shared__ __align__(128) float part_o[G * D];
  __shared__ float part_m[G];
  __shared__ float part_l[G];
  __shared__ half new_k[D];
  __shared__ half new_v[D];
  __shared__ int rows[BN];
  __shared__ float merge_w[G * SPLITS];
  __shared__ float merge_l[G];

  const int seq = seq_lens[0];
  const int token0 = max(seq - 2047, 0) + split * BN;
  if (tid < BN) {
    const int token = token0 + tid;
    rows[tid] = token < seq ? page_table[token] : -1;
  }
  __syncthreads();

  // Coalesced conversion of the rank's one 128-token cached tile.
  for (int x = tid; x < BN * D; x += THREADS) {
    const int n = x >> 6;
    const int d = x & (D - 1);
    const int row = rows[n];
    half kh = __float2half(0.0f);
    half vh = __float2half(0.0f);
    if (row >= 0) {
      const long long off = static_cast<long long>(row) * HKV * D + h * D + d;
      kh = fp8_to_half(kc[off]);
      vh = fp8_to_half(vc[off]);
    }
    k_tile[x] = kh;
    v_tile[x] = vh;
  }
  __syncthreads();

  // One query head per warp.  Each lane owns an interleaved pair of dimensions.
  const int head = h * G + warp;
  const int d0 = lane << 1;
  const int d1 = d0 + 1;
  const __nv_bfloat16* qrow = qkv + head * D;
  float q0 = __bfloat162float(qrow[d0]);
  float q1 = __bfloat162float(qrow[d1]);
  const float qnorm = rsqrtf(warp_sum(q0 * q0 + q1 * q1) / D + 1.0e-5f);
  float c, s;
  rope_cs(static_cast<float>(seq) * inv_freq[lane], c, s);
  const float qr0 = q0 * c - q1 * s;
  const float qr1 = q1 * c + q0 * s;
  const float qs = qnorm * q_scale * *k_scale;
  const float qh0 = __half2float(__float2half_rn(qr0 * qs));
  const float qh1 = __half2float(__float2half_rn(qr1 * qs));

  float m = -CUDART_INF_F;
  // QK once; lane zero retains each scalar score for the probability/PV pass.
#pragma unroll
  for (int n = 0; n < BN; ++n) {
    float dot = qh0 * __half2float(k_tile[n * D + d0]);
    dot = fmaf(qh1, __half2float(k_tile[n * D + d1]), dot);
    dot = warp_sum(dot);
    if (lane == 0) {
      const float score = rows[n] >= 0 ? dot : -CUDART_INF_F;
      scores[warp * BN + n] = score;
      m = fmaxf(m, score);
    }
  }
  m = __shfl_sync(0xffffffffu, m, 0);

  float l = 0.0f;
  float o0 = 0.0f;
  float o1 = 0.0f;
#pragma unroll
  for (int n = 0; n < BN; ++n) {
    float p = 0.0f;
    if (lane == 0) {
      p = exp2f(scores[warp * BN + n] - m);
      // H08 rounds probabilities to FP16 before PV.
      p = __half2float(__float2half_rn(p));
      l += p;
    }
    p = __shfl_sync(0xffffffffu, p, 0);
    o0 = fmaf(p, __half2float(v_tile[n * D + d0]), o0);
    o1 = fmaf(p, __half2float(v_tile[n * D + d1]), o1);
  }

  // Rank zero writes and attends the one new token.  Warp zero prepares one KV
  // head; all eight query warps then consume the identically FP8-rounded values.
  if (rank == 0) {
    if (warp == 0) {
      const __nv_bfloat16* knew = qkv + HQ * D + h * D;
      const __nv_bfloat16* vnew = qkv + (HQ + HKV) * D + h * D;
      float k0 = __bfloat162float(knew[d0]);
      float k1 = __bfloat162float(knew[d1]);
      const float kinv = rsqrtf(warp_sum(k0 * k0 + k1 * k1) / D + 1.0e-5f);
      float kc0, ks0;
      rope_cs(static_cast<float>(seq) * inv_freq[lane], kc0, ks0);
      const float kr0 = (k0 * kc0 - k1 * ks0) * kinv;
      const float kr1 = (k1 * kc0 + k0 * ks0) * kinv;
      const float vs = *v_scale;
      const unsigned char kb0 = float_to_fp8(kr0 / *k_scale);
      const unsigned char kb1 = float_to_fp8(kr1 / *k_scale);
      const unsigned char vb0 = float_to_fp8(__bfloat162float(vnew[d0]) / vs);
      const unsigned char vb1 = float_to_fp8(__bfloat162float(vnew[d1]) / vs);
      new_k[d0] = fp8_to_half(kb0);
      new_k[d1] = fp8_to_half(kb1);
      new_v[d0] = fp8_to_half(vb0);
      new_v[d1] = fp8_to_half(vb1);
      const long long row = cache_loc[0];
      const long long off = row * HKV * D + h * D;
      kc[off + d0] = kb0;
      kc[off + d1] = kb1;
      vc[off + d0] = vb0;
      vc[off + d1] = vb1;
    }
    __syncthreads();
    float dot = qh0 * __half2float(new_k[d0]);
    dot = fmaf(qh1, __half2float(new_k[d1]), dot);
    dot = warp_sum(dot);
    float alpha = 0.0f;
    float p = 0.0f;
    if (lane == 0) {
      const float mn = fmaxf(m, dot);
      alpha = exp2f(m - mn);
      p = __half2float(__float2half_rn(exp2f(dot - mn)));
      l = l * alpha + p;
      m = mn;
    }
    alpha = __shfl_sync(0xffffffffu, alpha, 0);
    p = __shfl_sync(0xffffffffu, p, 0);
    m = __shfl_sync(0xffffffffu, m, 0);
    o0 = o0 * alpha + p * __half2float(new_v[d0]);
    o1 = o1 * alpha + p * __half2float(new_v[d1]);
  }

  part_o[warp * D + d0] = o0;
  part_o[warp * D + d1] = o1;
  if (lane == 0) {
    part_m[warp] = m;
    part_l[warp] = l;
  }
  __syncthreads();
  cluster_sync();

  if (rank == 0) {
    const u32 maddr = smem_addr(part_m + warp);
    const u32 laddr = smem_addr(part_l + warp);
    if (lane == 0) {
      float mg = -CUDART_INF_F;
#pragma unroll
      for (u32 r = 0; r < SPLITS; ++r) mg = fmaxf(mg, ld_cluster(maddr, r));
      float lg = 0.0f;
#pragma unroll
      for (u32 r = 0; r < SPLITS; ++r) {
        const float w = exp2f(ld_cluster(maddr, r) - mg);
        merge_w[warp * SPLITS + r] = w;
        lg += w * ld_cluster(laddr, r);
      }
      merge_l[warp] = lg;
    }
    __syncwarp();
    const u32 oaddr0 = smem_addr(part_o + warp * D + d0);
    const u32 oaddr1 = smem_addr(part_o + warp * D + d1);
    float total0 = 0.0f;
    float total1 = 0.0f;
#pragma unroll
    for (u32 r = 0; r < SPLITS; ++r) {
      const float w = merge_w[warp * SPLITS + r];
      total0 = fmaf(w, ld_cluster(oaddr0, r), total0);
      total1 = fmaf(w, ld_cluster(oaddr1, r), total1);
    }
    const float inv_l = 1.0f / merge_l[warp];
    const float vs = *v_scale;
    const float a0 = total0 * inv_l * vs;
    const float a1 = total1 * inv_l * vs;
    const float rinv = rsqrtf(warp_sum(a0 * a0 + a1 * a1) / D + 1.0e-5f);
    const __nv_bfloat16* gate = qkv + (HQ + 2 * HKV) * D + head * D;
    const float g0 = __bfloat162float(gate[d0]);
    const float g1 = __bfloat162float(gate[d1]);
    const float y0 = a0 * rinv / (1.0f + expf(-g0));
    const float y1 = a1 * rinv / (1.0f + expf(-g1));
    out[head * D + d0] = __float2bfloat16_rn(y0);
    out[head * D + d1] = __float2bfloat16_rn(y1);
  }

  // A peer must not retire while rank zero can still issue DSMEM loads from it.
  cluster_sync();
}
"""


def _fptr(fn: cp.RawKernel) -> int:
    for obj in (fn, getattr(fn, "kernel", None)):
        ptr = getattr(obj, "ptr", None)
        if ptr is not None:
            return int(ptr)
    raise AttributeError("no CUfunction pointer")


def _attrs(fn: cp.RawKernel) -> dict[str, int]:
    attrs = fn.attributes
    return {
        "num_regs": int(attrs.get("num_regs", fn.num_regs)),
        "local_size_bytes": int(attrs.get("local_size_bytes", -1)),
        "shared_size_bytes": int(attrs.get("shared_size_bytes", -1)),
        "max_threads_per_block": int(attrs.get("max_threads_per_block", -1)),
    }


class ClusterKernel:
    def __init__(self) -> None:
        module = cp.RawModule(
            code=CUDA_SRC,
            options=("--std=c++17", "-arch=sm_90", "--use_fast_math"),
        )
        self.fn = module.get_function("slide_cluster")
        drv = cp.cuda.driver
        attr = getattr(drv, "CU_FUNC_ATTRIBUTE_NON_PORTABLE_CLUSTER_SIZE_ALLOWED", 14)
        drv.funcSetAttribute(_fptr(self.fn), attr, 1)

    def launch(self, data: dict[str, object], inv_freq: torch.Tensor,
               out: torch.Tensor) -> None:
        cfg = data["config"]
        args = (
            np.uint64(data["qkv"].data_ptr()),
            np.uint64(data["k_cache"].data_ptr()),
            np.uint64(data["v_cache"].data_ptr()),
            np.uint64(data["page_table"].data_ptr()),
            np.uint64(data["seq_lens"].data_ptr()),
            np.uint64(data["cache_loc"].data_ptr()),
            np.uint64(inv_freq.data_ptr()),
            np.uint64(data["k_scale"].data_ptr()),
            np.uint64(data["v_scale"].data_ptr()),
            np.uint64(out.data_ptr()),
            np.int32(data["page_table"].stride(0)),
            np.int32(data["qkv"].stride(1)),
            np.float32(cfg["qk_scale_factor"] * cfg["sm_scale"] * LOG2E),
        )
        stream = cp.cuda.ExternalStream(torch.cuda.current_stream().cuda_stream)
        with stream:
            self.fn((BLOCKS,), (THREADS,), args)


def make_input(seed: int) -> dict[str, object]:
    return reference.generate_input(
        batch=BATCH,
        ctx=80000,
        heads="tp8",
        layer="sliding",
        page=1,
        q_len=1,
        spread="fixed",
        dist="soft",
        seed=seed,
    )


def correctness(kernel: ClusterKernel, data: dict[str, object], inv_freq: torch.Tensor,
                out: torch.Tensor) -> bool:
    kernel.launch(data, inv_freq, out)
    torch.cuda.synchronize()
    raw_first = reference.collect(data, out).clone()
    kernel.launch(data, inv_freq, out)
    torch.cuda.synchronize()
    raw_second = reference.collect(data, out).clone()
    repeat = bool(torch.equal(raw_first, raw_second))
    ok, msg = reference.check_implementation(data, raw_second)
    print(f"OKC| reference_check {'PASSED' if ok else 'FAILED'}: {msg}")
    print(f"OKC| exact_repeat {'PASSED' if repeat else 'FAILED'}")
    return bool(ok and repeat)


def median_mad(values: list[float]) -> tuple[float, float]:
    med = statistics.median(values)
    return med, statistics.median(abs(x - med) for x in values)


def timing(kernel: ClusterKernel, candidate_data: dict[str, object],
           baseline_data: dict[str, object], inv_freq: torch.Tensor,
           out: torch.Tensor, reps: int) -> dict[str, tuple[float, float]]:
    flush = torch.empty(512 * 1024 * 1024, dtype=torch.uint8, device="cuda")

    def candidate() -> None:
        kernel.launch(candidate_data, inv_freq, out)

    baseline_keepalive: list[torch.Tensor] = []

    def baseline() -> None:
        value = h08.kernel_fn(baseline_data)
        if not baseline_keepalive:
            baseline_keepalive.append(value)

    for _ in range(2):
        candidate()
        baseline()
    torch.cuda.synchronize()

    fns = {"cluster": candidate, "h08": baseline}
    samples: dict[str, list[float]] = {name: [] for name in fns}
    for rep in range(reps):
        order = ("cluster", "h08") if rep % 2 == 0 else ("h08", "cluster")
        for name in order:
            flush.add_(1)
            begin = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            begin.record()
            fns[name]()
            end.record()
            end.synchronize()
            samples[name].append(begin.elapsed_time(end) * 1000.0)

    stats = {name: median_mad(values) for name, values in samples.items()}
    for name in ("cluster", "h08"):
        med, mad = stats[name]
        print(f"OKC| timing {name}_us={med:.3f} mad={mad:.3f} "
              f"samples={[round(v, 3) for v in samples[name]]}")
    candidate_us = stats["cluster"][0]
    baseline_us = stats["h08"][0]
    print(f"OKC| speedup_vs_h08={baseline_us / candidate_us:.4f}x "
          f"absolute_gate={'PASSED' if candidate_us <= LATENCY_GATE_US else 'FAILED'}")
    return stats


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reps", type=int, default=31)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required")
    torch.manual_seed(0)
    candidate_data = make_input(20261024)
    baseline_data = make_input(20261024)
    out = torch.empty((BATCH, 1, HQ * D), dtype=torch.bfloat16, device="cuda")
    inv_freq = 1.0 / (
        500000.0 ** (torch.arange(0, D, 2, device="cuda").float() / D)
    )
    kernel = ClusterKernel()
    attrs = _attrs(kernel.fn)
    print(f"OKC| attrs cluster={attrs}")
    if attrs["local_size_bytes"] != 0:
        print("OKC| zero_spill_gate FAILED")
        raise SystemExit(3)
    print("OKC| zero_spill_gate PASSED")
    ok = correctness(kernel, candidate_data, inv_freq, out)
    if not ok:
        raise SystemExit(2)
    stats = timing(kernel, candidate_data, baseline_data, inv_freq, out, args.reps)
    if stats["cluster"][0] > LATENCY_GATE_US:
        raise SystemExit(4)


if __name__ == "__main__":
    main()
