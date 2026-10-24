"""H100 A3 stage-1 probe: warp-specialized verify-full attention partials.

The four consumer warps retain QK fragments, online-softmax state, and PV accumulators in
registers.  A fifth producer warp ping-pongs two buffers: it gathers one raw FP8 K/V tile with
``cp.async``, converts it once to FP16, publishes it, and starts filling the other buffer while
the consumers compute.  Only FP16 probabilities are exchanged through warp-private shared
memory; the H11 per-tile FP32 score and PV round trips are gone.

This remains a stage-only probe: it computes cached-token partials for the fixed B16 scored
verify-full shape and deliberately has no cross-CTA merge, cache update, normalization, or gate.
Run through ``tools/h100/run.sh --lock`` as registered in H13.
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
sys.path.insert(0, HERE)
import cuda_verify_reuse_probe as h11  # noqa: E402


BATCH = h11.BATCH
HKV = h11.HKV
M = h11.M
D = h11.D
SPLITS = h11.SPLITS
BN = h11.BN
THREADS = 160


CUDA_SRC = r"""
#include <cuda_fp8.h>
#include <cuda_fp16.h>
#include <mma.h>
#include <math_constants.h>

using namespace nvcuda;

constexpr int HKV = 2;
constexpr int M = 64;
constexpr int D = 64;
constexpr int SPLITS = 16;
constexpr int BN = 32;
constexpr int CONSUMERS = 4;
constexpr int THREADS = 160;

__device__ __forceinline__ half fp8_to_half(unsigned char raw) {
  __nv_fp8_e4m3 x;
  x.__x = raw;
  return static_cast<half>(x);
}

__device__ __forceinline__ void cp_async_16(void* dst, const void* src, int valid_bytes) {
  const unsigned smem = static_cast<unsigned>(__cvta_generic_to_shared(dst));
  asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n" ::
               "r"(smem), "l"(src), "r"(valid_bytes));
}

__device__ __forceinline__ void commit_wait_async() {
  asm volatile("cp.async.commit_group;\n" ::);
  asm volatile("cp.async.wait_group 0;\n" ::);
}

template <class Frag>
__device__ __forceinline__ void fragment_max(
    const Frag& x, int nt, int lane, int valid, float& a, float& b) {
  const int col = (lane & 3) * 2;
  if (nt + col < valid) {
    a = fmaxf(a, x.x[0]);
    b = fmaxf(b, x.x[2]);
  }
  if (nt + col + 1 < valid) {
    a = fmaxf(a, x.x[1]);
    b = fmaxf(b, x.x[3]);
  }
  if (nt + 8 + col < valid) {
    a = fmaxf(a, x.x[4]);
    b = fmaxf(b, x.x[6]);
  }
  if (nt + 8 + col + 1 < valid) {
    a = fmaxf(a, x.x[5]);
    b = fmaxf(b, x.x[7]);
  }
}

template <class Frag>
__device__ __forceinline__ void fragment_probs(
    const Frag& x, half* p, int nt, int lane, int valid, float m0, float m1,
    float& s0, float& s1) {
  const int group = lane >> 2;
  const int col = (lane & 3) * 2;
  const float p00 = nt + col < valid ? exp2f(x.x[0] - m0) : 0.0f;
  const float p01 = nt + col + 1 < valid ? exp2f(x.x[1] - m0) : 0.0f;
  const float p08 = nt + 8 + col < valid ? exp2f(x.x[4] - m0) : 0.0f;
  const float p09 = nt + 8 + col + 1 < valid ? exp2f(x.x[5] - m0) : 0.0f;
  const float p80 = nt + col < valid ? exp2f(x.x[2] - m1) : 0.0f;
  const float p81 = nt + col + 1 < valid ? exp2f(x.x[3] - m1) : 0.0f;
  const float p88 = nt + 8 + col < valid ? exp2f(x.x[6] - m1) : 0.0f;
  const float p89 = nt + 8 + col + 1 < valid ? exp2f(x.x[7] - m1) : 0.0f;
  p[group * BN + nt + col] = __float2half_rn(p00);
  p[group * BN + nt + col + 1] = __float2half_rn(p01);
  p[group * BN + nt + 8 + col] = __float2half_rn(p08);
  p[group * BN + nt + 8 + col + 1] = __float2half_rn(p09);
  p[(group + 8) * BN + nt + col] = __float2half_rn(p80);
  p[(group + 8) * BN + nt + col + 1] = __float2half_rn(p81);
  p[(group + 8) * BN + nt + 8 + col] = __float2half_rn(p88);
  p[(group + 8) * BN + nt + 8 + col + 1] = __float2half_rn(p89);
  s0 += p00 + p01 + p08 + p09;
  s1 += p80 + p81 + p88 + p89;
}

template <class Frag>
__device__ __forceinline__ void scale_rows(Frag& x, float a0, float a1) {
  x.x[0] *= a0;
  x.x[1] *= a0;
  x.x[4] *= a0;
  x.x[5] *= a0;
  x.x[2] *= a1;
  x.x[3] *= a1;
  x.x[6] *= a1;
  x.x[7] *= a1;
}

extern "C" __global__ __launch_bounds__(THREADS) void verify_register_partial(
    const half* __restrict__ q,
    const unsigned char* __restrict__ kc,
    const unsigned char* __restrict__ vc,
    const int* __restrict__ page_table,
    const int* __restrict__ seq_lens,
    float* __restrict__ out,
    float* __restrict__ out_m,
    float* __restrict__ out_l,
    int pt_stride) {
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  int z = blockIdx.x;
  const int split = z % SPLITS;
  z /= SPLITS;
  const int h = z % HKV;
  const int b = z / HKV;

  // Two raw gather buffers and two converted buffers.  K precedes V in each buffer.
  __shared__ __align__(16) unsigned char raw[2][2 * BN * D];
  __shared__ __align__(16) half kv[2][2 * BN * D];
  __shared__ __align__(16) half probs[CONSUMERS][16 * BN];
  __shared__ volatile int ready[2];
  __shared__ volatile int done[2];

  if (tid < 2) {
    ready[tid] = -1;
    done[tid] = 0;
  }
  __syncthreads();

  const int seq = seq_lens[b];
  const int nblk = (seq + BN - 1) / BN;
  const int per = (nblk + SPLITS - 1) / SPLITS;
  const int blk0 = split * per;
  const int blk1 = min(blk0 + per, nblk);
  const int niter = max(0, blk1 - blk0);

  if (warp == 0) {
    for (int it = 0; it < niter; ++it) {
      const int buf = it & 1;
      if (it >= 2 && lane == 0) {
        const int want = (it >> 1) * CONSUMERS;
        while (done[buf] < want) __nanosleep(32);
      }
      __syncwarp();

      const int token0 = (blk0 + it) * BN;
      // 2 * BN * D bytes = 256 independent 16-byte cache-line segments.
      for (int seg = lane; seg < (2 * BN * D) / 16; seg += 32) {
        const int which = seg / ((BN * D) / 16);
        const int local = seg - which * ((BN * D) / 16);
        const int n = local >> 2;
        const int d16 = (local & 3) * 16;
        const int token = token0 + n;
        const bool valid = token < seq;
        int row = 0;
        if (valid) row = page_table[b * pt_stride + token];
        const unsigned char* cache = which == 0 ? kc : vc;
        const long long off = static_cast<long long>(row) * HKV * D + h * D + d16;
        cp_async_16(raw[buf] + which * BN * D + n * D + d16,
                    cache + off, valid ? 16 : 0);
      }
      commit_wait_async();
      __syncwarp();
      for (int x = lane; x < 2 * BN * D; x += 32) {
        kv[buf][x] = fp8_to_half(raw[buf][x]);
      }
      __threadfence_block();
      __syncwarp();
      if (lane == 0) ready[buf] = it;
    }
    return;
  }

  const int consumer = warp - 1;
  const half* qwarp = q + ((b * HKV + h) * M + consumer * 16) * D;
  wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> qf[4];
  #pragma unroll
  for (int kk = 0; kk < D; kk += 16) {
    wmma::load_matrix_sync(qf[kk / 16], qwarp + kk, D);
  }
  wmma::fragment<wmma::accumulator, 16, 16, 16, float> of[4];
  #pragma unroll
  for (int dc = 0; dc < D; dc += 16) wmma::fill_fragment(of[dc / 16], 0.0f);
  float row_m0 = -CUDART_INF_F;
  float row_m1 = -CUDART_INF_F;
  float row_l0 = 0.0f;
  float row_l1 = 0.0f;

  for (int it = 0; it < niter; ++it) {
    const int buf = it & 1;
    if (lane == 0) {
      while (ready[buf] != it) __nanosleep(32);
    }
    __syncwarp();
    const half* ktile = kv[buf];
    const half* vtile = kv[buf] + BN * D;
    half* my_probs = probs[consumer];
    const int valid = min(BN, seq - (blk0 + it) * BN);

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> c0, c1;
    wmma::fill_fragment(c0, 0.0f);
    wmma::fill_fragment(c1, 0.0f);
    #pragma unroll
    for (int kk = 0; kk < D; kk += 16) {
      wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> bk0, bk1;
      wmma::load_matrix_sync(bk0, ktile + kk, D);
      wmma::load_matrix_sync(bk1, ktile + 16 * D + kk, D);
      wmma::mma_sync(c0, qf[kk / 16], bk0, c0);
      wmma::mma_sync(c1, qf[kk / 16], bk1, c1);
    }

    float mb0 = -CUDART_INF_F;
    float mb1 = -CUDART_INF_F;
    fragment_max(c0, 0, lane, valid, mb0, mb1);
    fragment_max(c1, 16, lane, valid, mb0, mb1);
    mb0 = fmaxf(mb0, __shfl_xor_sync(0xffffffffu, mb0, 1));
    mb0 = fmaxf(mb0, __shfl_xor_sync(0xffffffffu, mb0, 2));
    mb1 = fmaxf(mb1, __shfl_xor_sync(0xffffffffu, mb1, 1));
    mb1 = fmaxf(mb1, __shfl_xor_sync(0xffffffffu, mb1, 2));
    const float mn0 = fmaxf(row_m0, mb0);
    const float mn1 = fmaxf(row_m1, mb1);
    const float alpha0 = exp2f(row_m0 - mn0);
    const float alpha1 = exp2f(row_m1 - mn1);

    float ps0 = 0.0f;
    float ps1 = 0.0f;
    fragment_probs(c0, my_probs, 0, lane, valid, mn0, mn1, ps0, ps1);
    fragment_probs(c1, my_probs, 16, lane, valid, mn0, mn1, ps0, ps1);
    ps0 += __shfl_xor_sync(0xffffffffu, ps0, 1);
    ps0 += __shfl_xor_sync(0xffffffffu, ps0, 2);
    ps1 += __shfl_xor_sync(0xffffffffu, ps1, 1);
    ps1 += __shfl_xor_sync(0xffffffffu, ps1, 2);
    row_l0 = row_l0 * alpha0 + ps0;
    row_l1 = row_l1 * alpha1 + ps1;
    row_m0 = mn0;
    row_m1 = mn1;
    __syncwarp();

    wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> p0, p1;
    wmma::load_matrix_sync(p0, my_probs, BN);
    wmma::load_matrix_sync(p1, my_probs + 16, BN);
    #pragma unroll
    for (int dc = 0; dc < D; dc += 16) {
      wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> bv0, bv1;
      wmma::load_matrix_sync(bv0, vtile + dc, D);
      wmma::load_matrix_sync(bv1, vtile + 16 * D + dc, D);
      scale_rows(of[dc / 16], alpha0, alpha1);
      wmma::mma_sync(of[dc / 16], p0, bv0, of[dc / 16]);
      wmma::mma_sync(of[dc / 16], p1, bv1, of[dc / 16]);
    }
    __threadfence_block();
    __syncwarp();
    if (lane == 0) atomicAdd((int*)&done[buf], 1);
  }

  const long long group = (static_cast<long long>(b) * HKV + h) * SPLITS + split;
  float* outwarp = out + (group * M + consumer * 16) * D;
  #pragma unroll
  for (int dc = 0; dc < D; dc += 16) {
    wmma::store_matrix_sync(outwarp + dc, of[dc / 16], D, wmma::mem_row_major);
  }
  if ((lane & 3) == 0) {
    const int row0 = lane >> 2;
    out_m[group * M + consumer * 16 + row0] = row_m0;
    out_l[group * M + consumer * 16 + row0] = row_l0;
    out_m[group * M + consumer * 16 + row0 + 8] = row_m1;
    out_l[group * M + consumer * 16 + row0 + 8] = row_l1;
  }
}
"""


def _attrs(fn: cp.RawKernel) -> dict[str, int]:
    attrs = fn.attributes
    return {
        "num_regs": int(attrs.get("num_regs", fn.num_regs)),
        "local_size_bytes": int(attrs.get("local_size_bytes", -1)),
        "shared_size_bytes": int(attrs.get("shared_size_bytes", -1)),
        "max_dynamic_shared_size_bytes": int(attrs.get("max_dynamic_shared_size_bytes", -1)),
    }


class RegisterKernel:
    def __init__(self) -> None:
        module = cp.RawModule(
            code=CUDA_SRC,
            options=("--std=c++17", "-arch=sm_90a", "--use_fast_math"),
        )
        self.fn = module.get_function("verify_register_partial")

    def launch(self, q: torch.Tensor, data: dict[str, object], outputs: tuple[torch.Tensor, ...]) -> None:
        out, out_m, out_l = outputs
        args = (
            np.uint64(q.data_ptr()),
            np.uint64(data["k_cache"].data_ptr()),
            np.uint64(data["v_cache"].data_ptr()),
            np.uint64(data["page_table"].data_ptr()),
            np.uint64(data["seq_lens"].data_ptr()),
            np.uint64(out.data_ptr()),
            np.uint64(out_m.data_ptr()),
            np.uint64(out_l.data_ptr()),
            np.int32(data["page_table"].stride(0)),
        )
        with cp.cuda.ExternalStream(torch.cuda.current_stream().cuda_stream):
            self.fn((BATCH * HKV * SPLITS,), (THREADS,), args)


def rel_l2(got: torch.Tensor, ref: torch.Tensor) -> float:
    return float((got.float() - ref.float()).norm() / ref.float().norm().clamp_min(1e-30))


def correctness(kernel: RegisterKernel, data: dict[str, object], q: torch.Tensor,
                outputs: tuple[torch.Tensor, ...]) -> bool:
    kernel.launch(q, data, outputs)
    torch.cuda.synchronize()
    worst = 0.0
    finite = True
    for b, h, split in ((0, 0, 3), (BATCH - 1, 1, SPLITS - 1)):
        rm, rl, ro = h11.partial_reference(data, q, b, h, split)
        go = outputs[0][b, h, split]
        gm = outputs[1][b, h, split]
        gl = outputs[2][b, h, split]
        err = rel_l2(go / gl[:, None], ro / rl[:, None])
        lerr = rel_l2(gl, rl)
        merr = float((gm - rm).abs().max())
        finite = finite and bool(torch.isfinite(go).all() and torch.isfinite(gm).all() and torch.isfinite(gl).all())
        worst = max(worst, err)
        print(f"OKC| check b={b} h={h} split={split}: norm_o={err:.3e} l={lerr:.3e} max_m={merr:.3e}")
    ok = finite and worst <= 3e-3
    print(f"OKC| check finite={finite} worst_norm_o={worst:.3e} {'PASSED' if ok else 'FAILED'}")
    return ok


def timing(candidate: RegisterKernel, baseline: h11.Kernels, data: dict[str, object],
           q: torch.Tensor, outputs: tuple[torch.Tensor, ...], reps: int) -> float:
    flush = torch.empty(512 * 1024 * 1024, dtype=torch.uint8, device="cuda")
    for _ in range(2):
        candidate.launch(q, data, outputs)
        baseline.launch(baseline.reuse, q, data, *outputs)
    torch.cuda.synchronize()
    samples: dict[str, list[float]] = {"register": [], "h11": []}
    for rep in range(reps):
        order = ("register", "h11") if rep % 2 == 0 else ("h11", "register")
        for name in order:
            flush.add_(1)
            begin = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            begin.record()
            if name == "register":
                candidate.launch(q, data, outputs)
            else:
                baseline.launch(baseline.reuse, q, data, *outputs)
            end.record()
            end.synchronize()
            samples[name].append(begin.elapsed_time(end) * 1000.0)
    cand = statistics.median(samples["register"])
    old = statistics.median(samples["h11"])
    speedup = old / cand
    print(f"OKC| attrs register={_attrs(candidate.fn)} h11={_attrs(baseline.reuse)}")
    print(f"OKC| timing register_us={cand:.2f} samples={[round(v, 2) for v in samples['register']]}")
    print(f"OKC| timing h11_us={old:.2f} samples={[round(v, 2) for v in samples['h11']]}")
    print(f"OKC| stage_speedup={speedup:.4f}x gate={'PASSED' if speedup >= 2.0 else 'FAILED'}")
    return speedup


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reps", type=int, default=9)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required")
    torch.manual_seed(0)
    data, q = h11.make_input()
    outputs = h11.alloc_outputs()
    candidate = RegisterKernel()
    baseline = h11.Kernels()
    ok = correctness(candidate, data, q, outputs)
    speedup = timing(candidate, baseline, data, q, outputs, args.reps) if ok else 0.0
    attrs = _attrs(candidate.fn)
    if not ok or attrs["local_size_bytes"] != 0:
        raise SystemExit(2)
    if speedup < 2.0:
        raise SystemExit(3)


if __name__ == "__main__":
    main()
