"""H100 stage-0 probe for a CUDA verify-full kernel with CTA-local K/V reuse.

This is deliberately not a submission kernel.  It computes cached-token attention partials for
the B=16, q_len=8 full-context scored shape with the H08 split/tile geometry.  One 128-thread CTA
owns the 64 query rows of one (request, KV head, split); each warp owns 16 rows.  ``reuse`` loads
and converts each E4M3 K/V tile once, while ``duplicate`` materializes a second copy for the upper
32 query rows.  The QK, online-softmax and PV work is otherwise identical.

Run on the rented H100:

    OKC_H100_IDENTITY=/Users/cokeice/.ssh/nebius_personal OKC_WS=attn-codex \
        tools/h100/run.sh --lock python muse_attention_decode/dev/cuda_verify_reuse_probe.py
"""

from __future__ import annotations

import argparse
import math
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


BATCH = 16
HKV = 2
G = 8
M = 64
D = 64
SPLITS = 16
BN = 32
THREADS = 128
LOG2E = 1.4426950408889634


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
constexpr int WARPS = 4;
constexpr int WM = 16;

__device__ __forceinline__ half load_e4m3(const unsigned char* p) {
  // Volatile makes the duplicate variant issue and convert its second copy independently.
  const unsigned char raw = *(reinterpret_cast<const volatile unsigned char*>(p));
  __nv_fp8_e4m3 x;
  x.__x = raw;
  return static_cast<half>(x);
}

template<int DUPLICATE>
__global__ __launch_bounds__(128) void verify_partial(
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

  __shared__ __align__(16) half ks[(DUPLICATE + 1) * BN * D];
  __shared__ __align__(16) half vs[(DUPLICATE + 1) * BN * D];
  __shared__ __align__(16) float scores[WARPS * WM * BN];
  __shared__ __align__(16) half probs[WARPS * WM * BN];
  __shared__ __align__(16) float pv[WARPS * WM * D];
  __shared__ int rows[BN];

  const int local_row = lane & 15;
  const int dhalf = lane >> 4;
  float row_m = -CUDART_INF_F;
  float row_l = 0.0f;
  float row_o[32];
  #pragma unroll
  for (int i = 0; i < 32; ++i) row_o[i] = 0.0f;

  const int seq = seq_lens[b];
  const int nblk = (seq + BN - 1) / BN;
  const int per = (nblk + SPLITS - 1) / SPLITS;
  const int blk0 = split * per;
  const int blk1 = min(blk0 + per, nblk);
  const half* qwarp = q + ((b * HKV + h) * M + warp * WM) * D;

  for (int blk = blk0; blk < blk1; ++blk) {
    const int token0 = blk * BN;
    if (tid < BN) {
      const int token = token0 + tid;
      rows[tid] = token < seq ? page_table[b * pt_stride + token] : -1;
    }
    __syncthreads();

    for (int x = tid; x < BN * D; x += blockDim.x) {
      const int n = x / D;
      const int d = x % D;
      const int row = rows[n];
      half kh = __float2half(0.0f);
      half vh = __float2half(0.0f);
      if (row >= 0) {
        const long long off = static_cast<long long>(row) * HKV * D + h * D + d;
        kh = load_e4m3(kc + off);
        vh = load_e4m3(vc + off);
      }
      ks[x] = kh;
      vs[x] = vh;
      if constexpr (DUPLICATE) {
        half kh2 = __float2half(0.0f);
        half vh2 = __float2half(0.0f);
        if (row >= 0) {
          const long long off = static_cast<long long>(row) * HKV * D + h * D + d;
          kh2 = load_e4m3(kc + off);
          vh2 = load_e4m3(vc + off);
        }
        ks[BN * D + x] = kh2;
        vs[BN * D + x] = vh2;
      }
    }
    __syncthreads();

    const int copy = DUPLICATE && warp >= 2;
    const half* ktile = ks + copy * BN * D;
    const half* vtile = vs + copy * BN * D;
    float* my_scores = scores + warp * WM * BN;
    half* my_probs = probs + warp * WM * BN;
    float* my_pv = pv + warp * WM * D;

    #pragma unroll
    for (int nt = 0; nt < BN; nt += 16) {
      wmma::fragment<wmma::accumulator, 16, 16, 16, float> cfrag;
      wmma::fill_fragment(cfrag, 0.0f);
      #pragma unroll
      for (int kk = 0; kk < D; kk += 16) {
        wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> afrag;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> bfrag;
        wmma::load_matrix_sync(afrag, qwarp + kk, D);
        wmma::load_matrix_sync(bfrag, ktile + nt * D + kk, D);
        wmma::mma_sync(cfrag, afrag, bfrag, cfrag);
      }
      wmma::store_matrix_sync(my_scores + nt, cfrag, BN, wmma::mem_row_major);
    }
    __syncwarp();

    float alpha = 0.0f;
    if (lane < WM) {
      const int valid = min(BN, seq - token0);
      float mb = -CUDART_INF_F;
      #pragma unroll
      for (int n = 0; n < BN; ++n) {
        if (n < valid) mb = fmaxf(mb, my_scores[local_row * BN + n]);
      }
      const float mn = fmaxf(row_m, mb);
      alpha = exp2f(row_m - mn);
      float psum = 0.0f;
      #pragma unroll
      for (int n = 0; n < BN; ++n) {
        const float p = n < valid ? exp2f(my_scores[local_row * BN + n] - mn) : 0.0f;
        psum += p;
        my_probs[local_row * BN + n] = __float2half_rn(p);
      }
      row_l = row_l * alpha + psum;
      row_m = mn;
    }
    alpha = __shfl_sync(0xffffffffu, alpha, local_row);
    __syncwarp();

    #pragma unroll
    for (int dc = 0; dc < D; dc += 16) {
      wmma::fragment<wmma::accumulator, 16, 16, 16, float> cfrag;
      wmma::fill_fragment(cfrag, 0.0f);
      #pragma unroll
      for (int kk = 0; kk < BN; kk += 16) {
        wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> afrag;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> bfrag;
        wmma::load_matrix_sync(afrag, my_probs + kk, BN);
        wmma::load_matrix_sync(bfrag, vtile + kk * D + dc, D);
        wmma::mma_sync(cfrag, afrag, bfrag, cfrag);
      }
      wmma::store_matrix_sync(my_pv + dc, cfrag, D, wmma::mem_row_major);
    }
    __syncwarp();

    #pragma unroll
    for (int i = 0; i < 32; ++i) {
      row_o[i] = row_o[i] * alpha + my_pv[local_row * D + dhalf * 32 + i];
    }
    __syncthreads();
  }

  const int qrow = warp * WM + local_row;
  const long long group = (static_cast<long long>(b) * HKV + h) * SPLITS + split;
  const long long obase = (group * M + qrow) * D;
  #pragma unroll
  for (int i = 0; i < 32; ++i) out[obase + dhalf * 32 + i] = row_o[i];
  if (lane < WM) {
    out_m[group * M + qrow] = row_m;
    out_l[group * M + qrow] = row_l;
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


class Kernels:
    def __init__(self) -> None:
        names = ("verify_partial<0>", "verify_partial<1>")
        module = cp.RawModule(
            code=CUDA_SRC,
            options=("--std=c++17", "-arch=sm_90a", "--use_fast_math"),
            name_expressions=names,
        )
        self.reuse = module.get_function(names[0])
        self.duplicate = module.get_function(names[1])

    @staticmethod
    def launch(fn: cp.RawKernel, q: torch.Tensor, data: dict[str, object], out: torch.Tensor,
               out_m: torch.Tensor, out_l: torch.Tensor) -> None:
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
            fn((BATCH * HKV * SPLITS,), (THREADS,), args)


def make_input() -> tuple[dict[str, object], torch.Tensor]:
    data = reference.generate_input(
        batch=BATCH,
        ctx=80000,
        heads="tp8",
        layer="full",
        page=1,
        q_len=8,
        spread="agentic",
        dist="soft",
        seed=20261024,
    )
    qkv = data["qkv"]
    q = qkv[..., : 16 * D].reshape(BATCH, 8, 16, D).float()
    q = q.view(BATCH, 8, HKV, G, D).permute(0, 2, 1, 3, 4).reshape(BATCH, HKV, M, D)
    inv = torch.rsqrt(q.square().mean(-1, keepdim=True) + 1e-5)
    cfg = data["config"]
    scale = cfg["qk_scale_factor"] * cfg["sm_scale"] * LOG2E * float(data["k_scale"])
    return data, (q * inv * scale).half().contiguous()


def alloc_outputs() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    shape = (BATCH, HKV, SPLITS, M)
    out = torch.empty((*shape, D), dtype=torch.float32, device="cuda")
    return out, torch.empty(shape, dtype=torch.float32, device="cuda"), torch.empty(shape, dtype=torch.float32, device="cuda")


def partial_reference(data: dict[str, object], q: torch.Tensor, b: int, h: int, split: int):
    seq = int(data["seq_lens"][b])
    nblk = math.ceil(seq / BN)
    per = math.ceil(nblk / SPLITS)
    blk0, blk1 = split * per, min((split + 1) * per, nblk)
    m = torch.full((M,), -float("inf"), dtype=torch.float32, device="cuda")
    l = torch.zeros(M, dtype=torch.float32, device="cuda")
    acc = torch.zeros((M, D), dtype=torch.float32, device="cuda")
    kflat = data["k_cache"].reshape(-1, HKV, D)
    vflat = data["v_cache"].reshape(-1, HKV, D)
    for blk in range(blk0, blk1):
        t0 = blk * BN
        t1 = min(t0 + BN, seq)
        rows = data["page_table"][b, t0:t1].long()
        k = kflat[rows, h].half()
        v = vflat[rows, h].half()
        sc = q[b, h].float() @ k.float().T
        mb = sc.max(1).values
        mn = torch.maximum(m, mb)
        alpha = torch.exp2(m - mn)
        p = torch.exp2(sc - mn[:, None])
        l = l * alpha + p.sum(1)
        acc = acc * alpha[:, None] + p.half().float() @ v.float()
        m = mn
    return m, l, acc


def rel_l2(got: torch.Tensor, ref: torch.Tensor) -> float:
    return float((got.float() - ref.float()).norm() / ref.float().norm().clamp_min(1e-30))


def correctness(kernels: Kernels, data: dict[str, object], q: torch.Tensor) -> tuple[bool, tuple[torch.Tensor, ...]]:
    reuse = alloc_outputs()
    duplicate = alloc_outputs()
    kernels.launch(kernels.reuse, q, data, *reuse)
    kernels.launch(kernels.duplicate, q, data, *duplicate)
    torch.cuda.synchronize()
    pair = rel_l2(reuse[0], duplicate[0])
    worst = 0.0
    finite = True
    for b, h, split in ((0, 0, 3), (BATCH - 1, 1, SPLITS - 1)):
        rm, rl, ro = partial_reference(data, q, b, h, split)
        gm, gl = reuse[1][b, h, split], reuse[2][b, h, split]
        go = reuse[0][b, h, split]
        err = rel_l2(go / gl[:, None], ro / rl[:, None])
        lerr = rel_l2(gl, rl)
        merr = float((gm - rm).abs().max())
        finite = finite and bool(torch.isfinite(go).all() and torch.isfinite(gm).all() and torch.isfinite(gl).all())
        worst = max(worst, err)
        print(f"OKC| check b={b} h={h} split={split}: norm_o={err:.3e} l={lerr:.3e} max_m={merr:.3e}")
    ok = finite and worst <= 3e-3 and pair <= 1e-7
    print(f"OKC| check pair={pair:.3e} finite={finite} worst_norm_o={worst:.3e} {'PASSED' if ok else 'FAILED'}")
    return ok, reuse


def timing(kernels: Kernels, data: dict[str, object], q: torch.Tensor, outputs: tuple[torch.Tensor, ...], reps: int):
    flush = torch.empty(512 * 1024 * 1024, dtype=torch.uint8, device="cuda")
    for _ in range(2):
        kernels.launch(kernels.reuse, q, data, *outputs)
        kernels.launch(kernels.duplicate, q, data, *outputs)
    torch.cuda.synchronize()
    samples: dict[str, list[float]] = {"reuse": [], "duplicate": []}
    fns = {"reuse": kernels.reuse, "duplicate": kernels.duplicate}
    for rep in range(reps):
        order = ("reuse", "duplicate") if rep % 2 == 0 else ("duplicate", "reuse")
        for name in order:
            flush.add_(1)
            begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            begin.record()
            kernels.launch(fns[name], q, data, *outputs)
            end.record()
            end.synchronize()
            samples[name].append(begin.elapsed_time(end) * 1000.0)
    med_r = statistics.median(samples["reuse"])
    med_d = statistics.median(samples["duplicate"])
    speedup = med_d / med_r
    print(f"OKC| attrs reuse={_attrs(kernels.reuse)} duplicate={_attrs(kernels.duplicate)}")
    print(f"OKC| timing reuse_us={med_r:.2f} samples={[round(v, 2) for v in samples['reuse']]}")
    print(f"OKC| timing duplicate_us={med_d:.2f} samples={[round(v, 2) for v in samples['duplicate']]}")
    print(f"OKC| reuse_speedup={speedup:.4f}x gate={'PASSED' if speedup >= 1.10 else 'FAILED'}")
    return speedup


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reps", type=int, default=15)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required")
    torch.manual_seed(0)
    kernels = Kernels()
    data, q = make_input()
    ok, outputs = correctness(kernels, data, q)
    speedup = timing(kernels, data, q, outputs, args.reps) if ok else 0.0
    if not ok:
        raise SystemExit(2)
    if speedup < 1.10:
        raise SystemExit(3)


if __name__ == "__main__":
    main()
