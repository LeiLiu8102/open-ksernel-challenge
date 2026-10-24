"""H100 H18: eight-warp gather/conversion floor for H14's exact producer route.

The candidate keeps H15's 512-CTA split routing and 32 KiB double-buffered
raw/K/V shared layout.  Instead of one producer warp, all 256 threads issue one
aligned 16-byte K/V segment and convert eight logical K/V elements per tile.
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
sys.path.insert(0, HERE)
import cuda_verify_producer_floor as h15  # noqa: E402


BATCH = h15.BATCH
HKV = h15.HKV
D = h15.D
SPLITS = h15.SPLITS
BN = h15.BN
BLOCKS = h15.BLOCKS
THREADS = 256
H08_US = h15.H08_US
FLOOR_GATE_US = 150.0


CUDA_SRC = r"""
#include <cuda_fp8.h>
#include <cuda_fp16.h>

typedef unsigned int u32;

constexpr int HKV = 2;
constexpr int D = 64;
constexpr int SPLITS = 16;
constexpr int BN = 32;
constexpr int THREADS = 256;
constexpr int RAW_BYTES = 2 * BN * D;
constexpr int K_HALF = BN * D;

__device__ __forceinline__ half fp8_to_half(unsigned char raw) {
  __nv_fp8_e4m3 x;
  x.__x = raw;
  return static_cast<half>(x);
}

__device__ __forceinline__ void cp_async_16(
    void* dst, const void* src, int valid_bytes) {
  const unsigned smem = static_cast<unsigned>(__cvta_generic_to_shared(dst));
  asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n" ::
               "r"(smem), "l"(src), "r"(valid_bytes));
}

__device__ __forceinline__ void cp_commit_wait() {
  asm volatile("cp.async.commit_group;\n" ::: "memory");
  asm volatile("cp.async.wait_group 0;\n" ::: "memory");
}

__device__ __forceinline__ int k_index(int n, int d) {
  const int dc = d >> 3;
  return n * D + ((dc ^ (n & 7)) << 3) + (d & 7);
}

__device__ __forceinline__ int v_index(int n, int d) {
  const int nc = n >> 3;
  return d * 64 + ((nc ^ (d & 7)) << 3) + (n & 7);
}

template <int CONVERT, int VALIDATE>
__device__ __forceinline__ void producer_body(
    const unsigned char* __restrict__ kc,
    const unsigned char* __restrict__ vc,
    const int* __restrict__ page_table,
    const int* __restrict__ seq_lens,
    u32* __restrict__ raw_sink,
    half* __restrict__ probe4,
    half* __restrict__ whole_probe,
    int pt_stride,
    unsigned char* storage) {
  const int tid = threadIdx.x;
  int z = blockIdx.x;
  const int split = z % SPLITS;
  z /= SPLITS;
  const int h = z % HKV;
  const int b = z / HKV;
  const int seq = seq_lens[b];
  const int nblk = (seq + BN - 1) / BN;
  const int per = (nblk + SPLITS - 1) / SPLITS;
  const int blk0 = split * per;
  const int blk1 = min(blk0 + per, nblk);
  const int niter = max(0, blk1 - blk0);

  for (int it = 0; it < niter; ++it) {
    const int buf = it & 1;
    unsigned char* raw = storage + buf * RAW_BYTES;
    // Exactly 256 segments: warps 0--3 issue K, warps 4--7 issue V.
    const int seg = tid;
    const int which = seg >> 7;
    const int local = seg & 127;
    const int n = local >> 2;
    const int d16 = (local & 3) * 16;
    const int token = (blk0 + it) * BN + n;
    const bool valid = token < seq;
    int row = 0;
    if (valid) row = page_table[b * pt_stride + token];
    const unsigned char* cache = which == 0 ? kc : vc;
    const long long off = static_cast<long long>(row) * HKV * D + h * D + d16;
    cp_async_16(raw + which * BN * D + n * D + d16,
                cache + off, valid ? 16 : 0);
    cp_commit_wait();
    __syncthreads();

    if constexpr (CONVERT) {
      volatile half* ks = reinterpret_cast<half*>(storage + 8192 + buf * 12288);
      volatile half* vs = ks + K_HALF;
#pragma unroll
      for (int x = tid; x < BN * D; x += THREADS) {
        const int xn = x >> 6;
        const int xd = x & 63;
        ks[k_index(xn, xd)] = fp8_to_half(raw[x]);
        vs[v_index(xn, xd)] = fp8_to_half(raw[BN * D + x]);
      }
      __threadfence_block();
      __syncthreads();
    }
  }

  if (niter <= 0) return;
  const int buf = (niter - 1) & 1;
  const unsigned char* raw = storage + buf * RAW_BYTES;
  if (tid == 0) {
    raw_sink[blockIdx.x] = (u32)raw[0] | ((u32)raw[BN * D] << 8) |
                           ((u32)raw[BN * D - 1] << 16) |
                           ((u32)raw[2 * BN * D - 1] << 24);
  }
  if constexpr (CONVERT) {
    volatile half* ks = reinterpret_cast<half*>(storage + 8192 + buf * 12288);
    volatile half* vs = ks + K_HALF;
    if (tid == 0) {
      probe4[4 * blockIdx.x] = ks[k_index(0, 0)];
      probe4[4 * blockIdx.x + 1] = vs[v_index(0, 0)];
      probe4[4 * blockIdx.x + 2] = ks[k_index(31, 63)];
      probe4[4 * blockIdx.x + 3] = vs[v_index(31, 63)];
    }
    if constexpr (VALIDATE) {
      int slot = -1;
      if (blockIdx.x == 3) slot = 0;
      if (blockIdx.x == 511) slot = 1;
      if (slot >= 0) {
        for (int x = tid; x < BN * D; x += THREADS) {
          const int xn = x >> 6;
          const int xd = x & 63;
          whole_probe[(slot * 2) * BN * D + x] = ks[k_index(xn, xd)];
          whole_probe[(slot * 2 + 1) * BN * D + x] = vs[v_index(xn, xd)];
        }
      }
    }
  }
}

extern "C" __global__ __launch_bounds__(THREADS) void producer_convert_wide(
    const unsigned char* kc, const unsigned char* vc, const int* page_table,
    const int* seq_lens, u32* raw_sink, half* probe4, half* whole_probe,
    int pt_stride) {
  __shared__ __align__(1024) unsigned char storage[32768];
  producer_body<1, 0>(kc, vc, page_table, seq_lens, raw_sink, probe4,
                      whole_probe, pt_stride, storage);
}

extern "C" __global__ __launch_bounds__(THREADS) void producer_gather_wide(
    const unsigned char* kc, const unsigned char* vc, const int* page_table,
    const int* seq_lens, u32* raw_sink, half* probe4, half* whole_probe,
    int pt_stride) {
  __shared__ __align__(1024) unsigned char storage[32768];
  producer_body<0, 0>(kc, vc, page_table, seq_lens, raw_sink, probe4,
                      whole_probe, pt_stride, storage);
}

extern "C" __global__ __launch_bounds__(THREADS) void producer_validate_wide(
    const unsigned char* kc, const unsigned char* vc, const int* page_table,
    const int* seq_lens, u32* raw_sink, half* probe4, half* whole_probe,
    int pt_stride) {
  __shared__ __align__(1024) unsigned char storage[32768];
  producer_body<1, 1>(kc, vc, page_table, seq_lens, raw_sink, probe4,
                      whole_probe, pt_stride, storage);
}
"""


class WideProducerKernels:
    def __init__(self) -> None:
        module = cp.RawModule(
            code=CUDA_SRC,
            options=("--std=c++17", "-arch=sm_90a", "--use_fast_math"),
        )
        self.convert = module.get_function("producer_convert_wide")
        self.gather = module.get_function("producer_gather_wide")
        self.validate = module.get_function("producer_validate_wide")

    @staticmethod
    def launch(fn: cp.RawKernel, data: dict[str, object], raw_sink: torch.Tensor,
               probe4: torch.Tensor, whole_probe: torch.Tensor) -> None:
        args = (
            np.uint64(data["k_cache"].data_ptr()),
            np.uint64(data["v_cache"].data_ptr()),
            np.uint64(data["page_table"].data_ptr()),
            np.uint64(data["seq_lens"].data_ptr()),
            np.uint64(raw_sink.data_ptr()),
            np.uint64(probe4.data_ptr()),
            np.uint64(whole_probe.data_ptr()),
            np.int32(data["page_table"].stride(0)),
        )
        with cp.cuda.ExternalStream(torch.cuda.current_stream().cuda_stream):
            fn((BLOCKS,), (THREADS,), args)


def _last_tile_reference(data: dict[str, object], b: int, h: int,
                         split: int) -> torch.Tensor:
    seq = int(data["seq_lens"][b])
    nblk = math.ceil(seq / BN)
    per = math.ceil(nblk / SPLITS)
    blk1 = min((split + 1) * per, nblk)
    token0 = (blk1 - 1) * BN
    ref = torch.zeros((2, BN, D), dtype=torch.float16, device="cuda")
    tokens = torch.arange(token0, token0 + BN, device="cuda")
    valid = tokens < seq
    if bool(valid.any()):
        rows = data["page_table"][b, tokens[valid]].long()
        ref[0, valid] = data["k_cache"].reshape(-1, HKV, D)[rows, h].half()
        ref[1, valid] = data["v_cache"].reshape(-1, HKV, D)[rows, h].half()
    return ref


def validate(kernels: WideProducerKernels, data: dict[str, object],
             raw_sink: torch.Tensor, probe4: torch.Tensor,
             whole_probe: torch.Tensor) -> bool:
    kernels.launch(kernels.validate, data, raw_sink, probe4, whole_probe)
    torch.cuda.synchronize()
    ok = True
    for slot, (b, h, split, label) in enumerate(
        ((0, 0, 3, "full"), (BATCH - 1, 1, SPLITS - 1, "ragged"))
    ):
        ref = _last_tile_reference(data, b, h, split)
        exact = bool(torch.equal(whole_probe[slot], ref))
        mismatches = int((whole_probe[slot] != ref).sum())
        ok = ok and exact
        print(f"OKC| whole_tile_check {label}: exact={exact} "
              f"mismatches={mismatches}")
    print(f"OKC| wide_producer_layout_check {'PASSED' if ok else 'FAILED'}")
    return ok


def median_mad(values: list[float]) -> tuple[float, float]:
    med = statistics.median(values)
    return med, statistics.median(abs(x - med) for x in values)


def timing(candidate: WideProducerKernels, baseline: h15.ProducerKernels,
           data: dict[str, object], candidate_buffers: tuple[torch.Tensor, ...],
           baseline_buffers: tuple[torch.Tensor, ...], reps: int
           ) -> dict[str, tuple[float, float]]:
    c_raw, c_probe, whole_probe = candidate_buffers
    b_raw, b_probe = baseline_buffers
    flush = torch.empty(512 * 1024 * 1024, dtype=torch.uint8, device="cuda")

    def wide_convert() -> None:
        candidate.launch(candidate.convert, data, c_raw, c_probe, whole_probe)

    def wide_gather() -> None:
        candidate.launch(candidate.gather, data, c_raw, c_probe, whole_probe)

    def h15_convert() -> None:
        baseline.launch(baseline.convert, data, b_raw, b_probe)

    def h15_gather() -> None:
        baseline.launch(baseline.gather, data, b_raw, b_probe)

    fns = {
        "wide_convert": wide_convert,
        "wide_gather": wide_gather,
        "h15_convert": h15_convert,
        "h15_gather": h15_gather,
    }
    for fn in fns.values():
        fn()
        fn()
    torch.cuda.synchronize()
    samples: dict[str, list[float]] = {name: [] for name in fns}
    names = tuple(fns)
    for rep in range(reps):
        shift = rep % len(names)
        order = names[shift:] + names[:shift]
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
    for name in names:
        med, mad = stats[name]
        print(f"OKC| timing {name}_us={med:.2f} mad={mad:.2f} "
              f"samples={[round(v, 2) for v in samples[name]]}")
    floor = stats["wide_convert"][0]
    print(
        f"OKC| convert_speedup={stats['h15_convert'][0] / floor:.4f}x "
        f"gather_speedup={stats['h15_gather'][0] / stats['wide_gather'][0]:.4f}x "
        f"floor_over_h08={floor / H08_US:.4f} "
        f"absolute_gate={'PASSED' if floor <= FLOOR_GATE_US else 'FAILED'}"
    )
    return stats


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reps", type=int, default=21)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required")
    torch.manual_seed(0)
    data, _ = h15.h11.make_input()
    candidate = WideProducerKernels()
    baseline = h15.ProducerKernels()
    candidate_buffers = (
        torch.empty(BLOCKS, dtype=torch.int32, device="cuda"),
        torch.empty((BLOCKS, 4), dtype=torch.float16, device="cuda"),
        torch.empty((2, 2, BN, D), dtype=torch.float16, device="cuda"),
    )
    baseline_buffers = (
        torch.empty(BLOCKS, dtype=torch.int32, device="cuda"),
        torch.empty((BLOCKS, 4), dtype=torch.float16, device="cuda"),
    )
    attrs = {
        "wide_convert": h15._attrs(candidate.convert),
        "wide_gather": h15._attrs(candidate.gather),
        "h15_convert": h15._attrs(baseline.convert),
        "h15_gather": h15._attrs(baseline.gather),
    }
    print(f"OKC| attrs {attrs}")
    ok = validate(candidate, data, *candidate_buffers)
    if not ok:
        raise SystemExit(2)
    if any(attrs[name]["local_size_bytes"] != 0
           for name in ("wide_convert", "wide_gather")):
        print("OKC| zero_spill_gate FAILED")
        raise SystemExit(3)
    print("OKC| zero_spill_gate PASSED")
    stats = timing(
        candidate, baseline, data, candidate_buffers, baseline_buffers, args.reps
    )
    if stats["wide_convert"][0] > FLOOR_GATE_US:
        raise SystemExit(4)


if __name__ == "__main__":
    main()
