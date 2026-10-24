"""H100 H17: H16's 16-CTA DSMEM lifecycle with a fixed WMMA QK/PV core.

This probe deliberately imports H16's input, full reference/cache/repeat check,
matched timing harness, launch geometry, and 6.5 us hard gate.  Only the scalar
QK/PV body is replaced: eight QK WMMA tiles feed row softmax, then four PV WMMA
column tiles produce the same persistent partials consumed by the DSMEM merge.
"""

from __future__ import annotations

import argparse
import os
import sys

import cupy as cp
import torch


HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cuda_slide_cluster_probe as h16  # noqa: E402


CUDA_SRC = r"""
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_fp16.h>
#include <math_constants.h>
#include <mma.h>

using namespace nvcuda;
typedef unsigned int u32;

constexpr int HQ = 16;
constexpr int HKV = 2;
constexpr int G = 8;
constexpr int D = 64;
constexpr int SPLITS = 16;
constexpr int BN = 128;
constexpr int THREADS = 256;

__device__ __forceinline__ float warp_sum(float x) {
#pragma unroll
  for (int d = 16; d; d >>= 1) x += __shfl_down_sync(0xffffffffu, x, d);
  return __shfl_sync(0xffffffffu, x, 0);
}

__device__ __forceinline__ float warp_max(float x) {
#pragma unroll
  for (int d = 16; d; d >>= 1)
    x = fmaxf(x, __shfl_down_sync(0xffffffffu, x, d));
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
slide_cluster_wmma(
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
  __shared__ __align__(128) half q_tile[16 * D];
  // QK score tiles are [key_tile, q_row, key_col].  After softmax the first
  // half is safely reused as row-major [16,64] PV output / DSMEM partial O.
  __shared__ __align__(128) float scratch[8 * 16 * 16];
  __shared__ __align__(128) half probs[16 * BN];
  __shared__ float part_m[G];
  __shared__ float part_l[G];
  __shared__ half new_k[D];
  __shared__ half new_v[D];
  __shared__ int rows[BN];
  __shared__ float merge_w[G * SPLITS];
  __shared__ float merge_l[G];
  float* const part_o = scratch;

  const int seq = seq_lens[0];
  const int token0 = max(seq - 2047, 0) + split * BN;
  if (tid < BN) {
    const int token = token0 + tid;
    rows[tid] = token < seq ? page_table[token] : -1;
  }
  for (int x = tid; x < 8 * D; x += THREADS)
    q_tile[8 * D + x] = __float2half(0.0f);
  for (int x = tid; x < 8 * BN; x += THREADS)
    probs[8 * BN + x] = __float2half(0.0f);
  __syncthreads();

  // Distributed, coalesced E4M3 -> FP16 conversion for one 128-token rank.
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

  // Eight real query rows and eight zero padding rows for m16 WMMA.
  const int head = h * G + warp;
  const int d0 = lane << 1;
  const int d1 = d0 + 1;
  const __nv_bfloat16* qrow = qkv + head * D;
  float q0 = __bfloat162float(qrow[d0]);
  float q1 = __bfloat162float(qrow[d1]);
  const float qnorm = rsqrtf(warp_sum(q0 * q0 + q1 * q1) / D + 1.0e-5f);
  float c, s;
  rope_cs(static_cast<float>(seq) * inv_freq[lane], c, s);
  const float qs = qnorm * q_scale * *k_scale;
  q_tile[warp * D + d0] = __float2half_rn((q0 * c - q1 * s) * qs);
  q_tile[warp * D + d1] = __float2half_rn((q1 * c + q0 * s) * qs);

  // Rank zero prepares exactly the quantized new token that it stores/attends.
  if (rank == 0 && warp == 0) {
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

  // Warp w computes Q[16,64] @ K[16*w:16*w+16,64]^T.
  wmma::fragment<wmma::accumulator, 16, 16, 16, float> score_acc;
  wmma::fill_fragment(score_acc, 0.0f);
#pragma unroll
  for (int kk = 0; kk < D; kk += 16) {
    wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> qa;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> kb;
    wmma::load_matrix_sync(qa, q_tile + kk, D);
    wmma::load_matrix_sync(kb, k_tile + warp * 16 * D + kk, D);
    wmma::mma_sync(score_acc, qa, kb, score_acc);
  }
  wmma::store_matrix_sync(scratch + warp * 16 * 16, score_acc, 16,
                          wmma::mem_row_major);
  __syncthreads();

  // One warp per real query row.  P is rounded to FP16 only for PV; l keeps
  // H08's full-FP32 exp2 values.  Entirely empty ranks publish neutral state.
  const bool has_keys = token0 < seq;
  float lane_max = -CUDART_INF_F;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int n = lane + 32 * i;
    const float score = rows[n] >= 0
        ? scratch[(n >> 4) * 256 + warp * 16 + (n & 15)]
        : -CUDART_INF_F;
    lane_max = fmaxf(lane_max, score);
  }
  float m = has_keys ? warp_max(lane_max) : -1.0e30f;
  float lane_l = 0.0f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int n = lane + 32 * i;
    float p = 0.0f;
    if (rows[n] >= 0) {
      const float score = scratch[(n >> 4) * 256 + warp * 16 + (n & 15)];
      p = exp2f(score - m);
    }
    lane_l += p;
    probs[warp * BN + n] = __float2half_rn(p);
  }
  const float l = warp_sum(lane_l);
  if (lane == 0) {
    part_m[warp] = m;
    part_l[warp] = l;
  }
  __syncthreads();

  // Four warps compute P[16,128] @ V[128,64], one 16-column tile each.
  // QK scores are dead, so this store reuses scratch as [16,64] partial O.
  if (warp < 4) {
    const int col0 = warp * 16;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> out_acc;
    wmma::fill_fragment(out_acc, 0.0f);
#pragma unroll
    for (int kk = 0; kk < BN; kk += 16) {
      wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> pa;
      wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> vb;
      wmma::load_matrix_sync(pa, probs + kk, BN);
      wmma::load_matrix_sync(vb, v_tile + kk * D + col0, D);
      wmma::mma_sync(out_acc, pa, vb, out_acc);
    }
    wmma::store_matrix_sync(part_o + col0, out_acc, D, wmma::mem_row_major);
  }
  __syncthreads();

  // Merge the already-quantized new token into rank zero's cached partial.
  if (rank == 0) {
    float dot = __half2float(q_tile[warp * D + d0]) * __half2float(new_k[d0]);
    dot = fmaf(__half2float(q_tile[warp * D + d1]),
               __half2float(new_k[d1]), dot);
    dot = warp_sum(dot);
    float alpha = 0.0f;
    float p16 = 0.0f;
    if (lane == 0) {
      const float mn = fmaxf(part_m[warp], dot);
      alpha = exp2f(part_m[warp] - mn);
      const float p = exp2f(dot - mn);
      p16 = __half2float(__float2half_rn(p));
      part_l[warp] = part_l[warp] * alpha + p;
      part_m[warp] = mn;
    }
    alpha = __shfl_sync(0xffffffffu, alpha, 0);
    p16 = __shfl_sync(0xffffffffu, p16, 0);
    part_o[warp * D + d0] =
        part_o[warp * D + d0] * alpha + p16 * __half2float(new_v[d0]);
    part_o[warp * D + d1] =
        part_o[warp * D + d1] * alpha + p16 * __half2float(new_v[d1]);
  }
  __syncthreads();
  cluster_sync();

  // H16's validated cluster-local stable merge and direct final output.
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
    out[head * D + d0] =
        __float2bfloat16_rn(a0 * rinv / (1.0f + expf(-g0)));
    out[head * D + d1] =
        __float2bfloat16_rn(a1 * rinv / (1.0f + expf(-g1)));
  }
  cluster_sync();
}
"""


class ClusterWmmaKernel(h16.ClusterKernel):
    def __init__(self) -> None:
        module = cp.RawModule(
            code=CUDA_SRC,
            options=("--std=c++17", "-arch=sm_90", "--use_fast_math"),
        )
        self.fn = module.get_function("slide_cluster_wmma")
        drv = cp.cuda.driver
        attr = getattr(drv, "CU_FUNC_ATTRIBUTE_NON_PORTABLE_CLUSTER_SIZE_ALLOWED", 14)
        drv.funcSetAttribute(h16._fptr(self.fn), attr, 1)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reps", type=int, default=31)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required")
    torch.manual_seed(0)
    candidate_data = h16.make_input(20261024)
    baseline_data = h16.make_input(20261024)
    out = torch.empty((h16.BATCH, 1, h16.HQ * h16.D),
                      dtype=torch.bfloat16, device="cuda")
    inv_freq = 1.0 / (
        500000.0 ** (torch.arange(0, h16.D, 2, device="cuda").float() / h16.D)
    )
    kernel = ClusterWmmaKernel()
    attrs = h16._attrs(kernel.fn)
    print(f"OKC| attrs cluster_wmma={attrs}")
    if attrs["local_size_bytes"] != 0:
        print("OKC| zero_spill_gate FAILED")
        raise SystemExit(3)
    print("OKC| zero_spill_gate PASSED")
    ok = h16.correctness(kernel, candidate_data, inv_freq, out)
    if not ok:
        raise SystemExit(2)
    stats = h16.timing(
        kernel, candidate_data, baseline_data, inv_freq, out, args.reps
    )
    if stats["cluster"][0] > h16.LATENCY_GATE_US:
        raise SystemExit(4)


if __name__ == "__main__":
    main()
