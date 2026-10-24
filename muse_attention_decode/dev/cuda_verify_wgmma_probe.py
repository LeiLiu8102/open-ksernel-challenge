"""H100 A3 stage-2 probe: concurrent warpgroup GMMA for verify-full partials.

Warps 0--3 are one aligned consumer warpgroup.  They issue four m64n32k16 QK groups before
waiting, keep logits and online-softmax state in registers, then issue two m64n64k16 PV groups.
Warp 4 retains H13's asynchronous two-buffer FP8 gather/conversion pipeline.  This is still a
fixed B16 cached-partial probe; merge, cache update, RMSNorm and gate are intentionally absent.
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
import cuda_verify_register_probe as h13  # noqa: E402


h11 = h13.h11
BATCH = h11.BATCH
HKV = h11.HKV
M = h11.M
D = h11.D
SPLITS = h11.SPLITS
BN = h11.BN
THREADS = 160


def wgmma_asm(n: int, acc: str) -> str:
    nacc = n // 2
    dst = ",".join(f"%{i}" for i in range(nacc))
    areg = ",".join(f"%{nacc + i}" for i in range(4))
    outputs = ",".join(f'"+f"({acc}[{i}])' for i in range(nacc))
    return (
        f'asm volatile("{{\\n.reg .pred p;\\nsetp.ne.b32 p, %{nacc + 5}, 0;\\n'
        f'wgmma.mma_async.sync.aligned.m64n{n}k16.f32.f16.f16 '
        f'{{{dst}}}, {{{areg}}}, %{nacc + 4}, p, 1, 1, 0;\\n}}\\n" '
        f': {outputs} : "r"(a0), "r"(a1), "r"(a2), "r"(a3), '
        '"l"(desc), "r"(scale_d) : "memory");'
    )


CUDA_SRC = r"""
#include <cuda_fp8.h>
#include <cuda_fp16.h>
#include <math_constants.h>

typedef unsigned int u32;
typedef unsigned long long u64;

constexpr int HKV = 2;
constexpr int M = 64;
constexpr int D = 64;
constexpr int SPLITS = 16;
constexpr int BN = 32;
constexpr int THREADS = 160;
constexpr int RAW_BYTES = 2 * BN * D;
constexpr int K_HALF = BN * D;
constexpr int V_HALF = D * 64;
constexpr int BUF_BYTES = RAW_BYTES + 2 * (K_HALF + V_HALF);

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

__device__ __forceinline__ void cp_commit_wait() {
  asm volatile("cp.async.commit_group;\n" ::: "memory");
  asm volatile("cp.async.wait_group 0;\n" ::: "memory");
}

__device__ __forceinline__ u32 smem_u32(const void* p) {
  u32 a;
  asm("{ .reg .u64 t; cvta.to.shared.u64 t, %1; cvt.u32.u64 %0, t; }"
      : "=r"(a) : "l"(p));
  return a;
}

__device__ __forceinline__ u64 desc_sw128(u32 saddr) {
  return (u64)((saddr & 0x3FFFF) >> 4) |
         ((u64)1 << 16) |
         ((u64)(1024 >> 4) << 32) |
         ((u64)1 << 62);
}

__device__ __forceinline__ void wg_fence() {
  asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
}
__device__ __forceinline__ void wg_commit() {
  asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
}
template <int N> __device__ __forceinline__ void wg_wait() {
  asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory");
}

__device__ __forceinline__ void wgmma32(
    float* score, u32 a0, u32 a1, u32 a2, u32 a3, u64 desc, u32 scale_d) {
  WGMMA32
}

__device__ __forceinline__ void wgmma64(
    float* outacc, u32 a0, u32 a1, u32 a2, u32 a3, u64 desc, u32 scale_d) {
  WGMMA64
}

__device__ __forceinline__ u32 pack_half2(float x, float y) {
  union { half2 h; u32 u; } p;
  p.h = __floats2half2_rn(x, y);
  return p.u;
}

extern "C" __global__ __launch_bounds__(THREADS) void verify_wgmma_partial(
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
  const int g = lane >> 2;
  const int t = lane & 3;
  int z = blockIdx.x;
  const int split = z % SPLITS;
  z /= SPLITS;
  const int h = z % HKV;
  const int b = z / HKV;

  // Buffer layout, each region 1024-byte aligned:
  // raw[2][4096], then per-buffer K[4096 bytes] and transposed/padded V[8192 bytes].
  __shared__ __align__(1024) unsigned char storage[32768];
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

  if (warp == 4) {
    for (int it = 0; it < niter; ++it) {
      const int buf = it & 1;
      if (it >= 2 && lane == 0) {
        const int want = it >> 1;
        while (done[buf] < want) __nanosleep(32);
      }
      __syncwarp();
      unsigned char* raw = storage + buf * RAW_BYTES;
      const int token0 = (blk0 + it) * BN;
      for (int seg = lane; seg < RAW_BYTES / 16; seg += 32) {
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
        cp_async_16(raw + which * BN * D + n * D + d16,
                    cache + off, valid ? 16 : 0);
      }
      cp_commit_wait();
      __syncwarp();

      half* ks = reinterpret_cast<half*>(storage + 8192 + buf * 12288);
      half* vs = ks + K_HALF;
      for (int x = lane; x < BN * D; x += 32) {
        const int n = x / D;
        const int d = x - n * D;
        const int kc16 = d >> 3;
        const int ki = n * D + ((kc16 ^ (n & 7)) << 3) + (d & 7);
        const int vc16 = n >> 3;
        const int vi = d * 64 + ((vc16 ^ (d & 7)) << 3) + (n & 7);
        ks[ki] = fp8_to_half(raw[x]);
        vs[vi] = fp8_to_half(raw[BN * D + x]);
      }
      __threadfence_block();
      __syncwarp();
      if (lane == 0) ready[buf] = it;
    }
    return;
  }

  const int row0 = 16 * warp + g;
  const int row1 = row0 + 8;
  const half* q0 = q + ((b * HKV + h) * M + row0) * D;
  const half* q1 = q + ((b * HKV + h) * M + row1) * D;
  float outacc[32];
#pragma unroll
  for (int i = 0; i < 32; ++i) outacc[i] = 0.0f;
  float row_m0 = -CUDART_INF_F;
  float row_m1 = -CUDART_INF_F;
  float row_l0 = 0.0f;
  float row_l1 = 0.0f;

  for (int it = 0; it < niter; ++it) {
    const int buf = it & 1;
    if ((lane & 31) == 0) {
      while (ready[buf] != it) __nanosleep(32);
    }
    __syncwarp();
    asm volatile("bar.sync 1, 128;" ::: "memory");
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    half* ks = reinterpret_cast<half*>(storage + 8192 + buf * 12288);
    half* vs = ks + K_HALF;

    float score[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) score[i] = 0.0f;
    wg_fence();
#pragma unroll
    for (int kk = 0; kk < D; kk += 16) {
      const u32 a0 = *reinterpret_cast<const u32*>(q0 + kk + 2 * t);
      const u32 a1 = *reinterpret_cast<const u32*>(q1 + kk + 2 * t);
      const u32 a2 = *reinterpret_cast<const u32*>(q0 + kk + 8 + 2 * t);
      const u32 a3 = *reinterpret_cast<const u32*>(q1 + kk + 8 + 2 * t);
      const u64 desc = desc_sw128(smem_u32(ks) + 32 * (kk >> 4));
      wgmma32(score, a0, a1, a2, a3, desc, 1);
      wg_commit();
    }
    wg_wait<0>();

    const int valid = min(BN, seq - (blk0 + it) * BN);
    float mb0 = -CUDART_INF_F;
    float mb1 = -CUDART_INF_F;
#pragma unroll
    for (int n = 0; n < 4; ++n) {
      const int col = 8 * n + 2 * t;
      if (col < valid) {
        mb0 = fmaxf(mb0, score[4 * n]);
        mb1 = fmaxf(mb1, score[4 * n + 2]);
      }
      if (col + 1 < valid) {
        mb0 = fmaxf(mb0, score[4 * n + 1]);
        mb1 = fmaxf(mb1, score[4 * n + 3]);
      }
    }
    mb0 = fmaxf(mb0, __shfl_xor_sync(0xffffffffu, mb0, 1));
    mb0 = fmaxf(mb0, __shfl_xor_sync(0xffffffffu, mb0, 2));
    mb1 = fmaxf(mb1, __shfl_xor_sync(0xffffffffu, mb1, 1));
    mb1 = fmaxf(mb1, __shfl_xor_sync(0xffffffffu, mb1, 2));
    const float mn0 = fmaxf(row_m0, mb0);
    const float mn1 = fmaxf(row_m1, mb1);
    const float alpha0 = exp2f(row_m0 - mn0);
    const float alpha1 = exp2f(row_m1 - mn1);

    u32 pp[8];
    float ps0 = 0.0f;
    float ps1 = 0.0f;
#pragma unroll
    for (int n = 0; n < 4; ++n) {
      const int col = 8 * n + 2 * t;
      const float p00 = col < valid ? exp2f(score[4 * n] - mn0) : 0.0f;
      const float p01 = col + 1 < valid ? exp2f(score[4 * n + 1] - mn0) : 0.0f;
      const float p10 = col < valid ? exp2f(score[4 * n + 2] - mn1) : 0.0f;
      const float p11 = col + 1 < valid ? exp2f(score[4 * n + 3] - mn1) : 0.0f;
      pp[2 * n] = pack_half2(p00, p01);
      pp[2 * n + 1] = pack_half2(p10, p11);
      ps0 += p00 + p01;
      ps1 += p10 + p11;
    }
    ps0 += __shfl_xor_sync(0xffffffffu, ps0, 1);
    ps0 += __shfl_xor_sync(0xffffffffu, ps0, 2);
    ps1 += __shfl_xor_sync(0xffffffffu, ps1, 1);
    ps1 += __shfl_xor_sync(0xffffffffu, ps1, 2);
    row_l0 = row_l0 * alpha0 + ps0;
    row_l1 = row_l1 * alpha1 + ps1;
    row_m0 = mn0;
    row_m1 = mn1;

#pragma unroll
    for (int n = 0; n < 8; ++n) {
      outacc[4 * n] *= alpha0;
      outacc[4 * n + 1] *= alpha0;
      outacc[4 * n + 2] *= alpha1;
      outacc[4 * n + 3] *= alpha1;
    }
    wg_fence();
    u64 desc = desc_sw128(smem_u32(vs));
    wgmma64(outacc, pp[0], pp[1], pp[2], pp[3], desc, 1);
    wg_commit();
    desc = desc_sw128(smem_u32(vs) + 32);
    wgmma64(outacc, pp[4], pp[5], pp[6], pp[7], desc, 1);
    wg_commit();
    wg_wait<0>();
    asm volatile("bar.sync 1, 128;" ::: "memory");
    if (tid == 0) atomicAdd((int*)&done[buf], 1);
  }

  const long long group = (static_cast<long long>(b) * HKV + h) * SPLITS + split;
  float* outbase = out + group * M * D;
#pragma unroll
  for (int n = 0; n < 8; ++n) {
    const int col = 8 * n + 2 * t;
    outbase[row0 * D + col] = outacc[4 * n];
    outbase[row0 * D + col + 1] = outacc[4 * n + 1];
    outbase[row1 * D + col] = outacc[4 * n + 2];
    outbase[row1 * D + col + 1] = outacc[4 * n + 3];
  }
  if (t == 0) {
    out_m[group * M + row0] = row_m0;
    out_l[group * M + row0] = row_l0;
    out_m[group * M + row1] = row_m1;
    out_l[group * M + row1] = row_l1;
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


class WgmmaKernel:
    def __init__(self) -> None:
        source = CUDA_SRC.replace("WGMMA32", wgmma_asm(32, "score"))
        source = source.replace("WGMMA64", wgmma_asm(64, "outacc"))
        module = cp.RawModule(code=source, options=("--std=c++17", "-arch=sm_90a", "--use_fast_math"))
        self.fn = module.get_function("verify_wgmma_partial")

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


def correctness(kernel: WgmmaKernel, data: dict[str, object], q: torch.Tensor,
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


def timing(candidate: WgmmaKernel, baseline: h13.RegisterKernel, data: dict[str, object],
           q: torch.Tensor, outputs: tuple[torch.Tensor, ...], reps: int) -> tuple[float, float]:
    flush = torch.empty(512 * 1024 * 1024, dtype=torch.uint8, device="cuda")
    for _ in range(2):
        candidate.launch(q, data, outputs)
        baseline.launch(q, data, outputs)
    torch.cuda.synchronize()
    samples: dict[str, list[float]] = {"wgmma": [], "h13": []}
    for rep in range(reps):
        order = ("wgmma", "h13") if rep % 2 == 0 else ("h13", "wgmma")
        for name in order:
            flush.add_(1)
            begin = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            begin.record()
            if name == "wgmma":
                candidate.launch(q, data, outputs)
            else:
                baseline.launch(q, data, outputs)
            end.record()
            end.synchronize()
            samples[name].append(begin.elapsed_time(end) * 1000.0)
    cand = statistics.median(samples["wgmma"])
    old = statistics.median(samples["h13"])
    speedup = old / cand
    print(f"OKC| attrs wgmma={_attrs(candidate.fn)} h13={_attrs(baseline.fn)}")
    print(f"OKC| timing wgmma_us={cand:.2f} samples={[round(v, 2) for v in samples['wgmma']]}")
    print(f"OKC| timing h13_us={old:.2f} samples={[round(v, 2) for v in samples['h13']]}")
    passed = speedup >= 3.0 and cand <= 500.0
    print(f"OKC| stage_speedup={speedup:.4f}x under_500us={cand <= 500.0} gate={'PASSED' if passed else 'FAILED'}")
    return speedup, cand


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reps", type=int, default=9)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required")
    torch.manual_seed(0)
    data, q = h11.make_input()
    outputs = h11.alloc_outputs()
    candidate = WgmmaKernel()
    baseline = h13.RegisterKernel()
    ok = correctness(candidate, data, q, outputs)
    speedup, cand = timing(candidate, baseline, data, q, outputs, args.reps) if ok else (0.0, float("inf"))
    attrs = _attrs(candidate.fn)
    if not ok or attrs["local_size_bytes"] != 0:
        raise SystemExit(2)
    if speedup < 3.0 or cand > 500.0:
        raise SystemExit(3)


if __name__ == "__main__":
    main()
