"""H100 H20: paired-head whole-row producer floor for verify-full.

This changes H18's routing from one 64-byte KV-head half per CTA to both
heads per CTA.  Adjacent lanes cover each complete aligned 128-byte cache row;
the grid is correspondingly halved from 512 to 256 CTAs.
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
import cuda_verify_wide_producer as h18  # noqa: E402


BATCH = h18.BATCH
HKV = h18.HKV
D = h18.D
SPLITS = h18.SPLITS
BN = h18.BN
BLOCKS = BATCH * SPLITS
THREADS = 256
SMEM_BYTES = 65536
GATHER_GATE_US = 145.0
CONVERT_GATE_US = 190.0


CUDA_SRC = r"""
#include <cuda_fp8.h>
#include <cuda_fp16.h>

typedef unsigned int u32;

constexpr int HKV = 2;
constexpr int D = 64;
constexpr int SPLITS = 16;
constexpr int BN = 32;
constexpr int THREADS = 256;
constexpr int HEAD_ELEMS = BN * D;
constexpr int V_HEAD_ELEMS = 64 * D;
constexpr int RAW_ONE = 2 * HKV * HEAD_ELEMS;
constexpr int RAW_TOTAL = 2 * RAW_ONE;
constexpr int CVT_ONE =
    HKV * (HEAD_ELEMS + V_HEAD_ELEMS) * sizeof(half);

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
    half* __restrict__ probe8,
    half* __restrict__ whole_probe,
    int pt_stride,
    unsigned char* storage) {
  const int tid = threadIdx.x;
  const int split = blockIdx.x % SPLITS;
  const int b = blockIdx.x / SPLITS;
  const int seq = seq_lens[b];
  const int nblk = (seq + BN - 1) / BN;
  const int per = (nblk + SPLITS - 1) / SPLITS;
  const int blk0 = split * per;
  const int blk1 = min(blk0 + per, nblk);
  const int niter = max(0, blk1 - blk0);

  for (int it = 0; it < niter; ++it) {
    const int buf = it & 1;
    unsigned char* raw = storage + buf * RAW_ONE;
    // 512 aligned segments: K/V x 2 heads x 32 tokens x 4 segments.
    // For each cache operand, eight neighboring lanes cover both heads of
    // one token, i.e. the complete aligned 128-byte cache row.
#pragma unroll
    for (int seg = tid; seg < 512; seg += THREADS) {
      const int which = seg >> 8;
      const int local = seg & 255;
      const int h = local >> 7;
      const int in_head = local & 127;
      const int n = in_head >> 2;
      const int d16 = (in_head & 3) * 16;
      const int token = (blk0 + it) * BN + n;
      const bool valid = token < seq;
      int row = 0;
      if (valid) row = page_table[b * pt_stride + token];
      const unsigned char* cache = which == 0 ? kc : vc;
      const long long off =
          static_cast<long long>(row) * HKV * D + h * D + d16;
      const int raw_off =
          which * HKV * HEAD_ELEMS + h * HEAD_ELEMS + n * D + d16;
      cp_async_16(raw + raw_off, cache + off, valid ? 16 : 0);
    }
    cp_commit_wait();
    __syncthreads();

    if constexpr (CONVERT) {
      volatile half* ks =
          reinterpret_cast<half*>(storage + RAW_TOTAL + buf * CVT_ONE);
      volatile half* vs = ks + HKV * HEAD_ELEMS;
#pragma unroll
      for (int x = tid; x < HKV * HEAD_ELEMS; x += THREADS) {
        const int h = x / HEAD_ELEMS;
        const int in_head = x - h * HEAD_ELEMS;
        const int n = in_head >> 6;
        const int d = in_head & 63;
        ks[h * HEAD_ELEMS + k_index(n, d)] =
            fp8_to_half(raw[h * HEAD_ELEMS + in_head]);
        vs[h * V_HEAD_ELEMS + v_index(n, d)] = fp8_to_half(
            raw[HKV * HEAD_ELEMS + h * HEAD_ELEMS + in_head]);
      }
      __threadfence_block();
      __syncthreads();
    }
  }

  if (niter <= 0) return;
  const int buf = (niter - 1) & 1;
  const unsigned char* raw = storage + buf * RAW_ONE;
  if (tid == 0) {
    raw_sink[blockIdx.x] =
        (u32)raw[0] | ((u32)raw[HEAD_ELEMS] << 8) |
        ((u32)raw[2 * HEAD_ELEMS] << 16) |
        ((u32)raw[3 * HEAD_ELEMS] << 24);
  }
  if constexpr (CONVERT) {
    volatile half* ks =
        reinterpret_cast<half*>(storage + RAW_TOTAL + buf * CVT_ONE);
    volatile half* vs = ks + HKV * HEAD_ELEMS;
    if (tid == 0) {
#pragma unroll
      for (int h = 0; h < HKV; ++h) {
        probe8[8 * blockIdx.x + 4 * h] =
            ks[h * HEAD_ELEMS + k_index(0, 0)];
        probe8[8 * blockIdx.x + 4 * h + 1] =
            vs[h * V_HEAD_ELEMS + v_index(0, 0)];
        probe8[8 * blockIdx.x + 4 * h + 2] =
            ks[h * HEAD_ELEMS + k_index(31, 63)];
        probe8[8 * blockIdx.x + 4 * h + 3] =
            vs[h * V_HEAD_ELEMS + v_index(31, 63)];
      }
    }
    if constexpr (VALIDATE) {
      int slot = -1;
      if (blockIdx.x == 3) slot = 0;
      if (blockIdx.x == 255) slot = 1;
      if (slot >= 0) {
        for (int x = tid; x < HKV * HEAD_ELEMS; x += THREADS) {
          const int h = x / HEAD_ELEMS;
          const int in_head = x - h * HEAD_ELEMS;
          const int n = in_head >> 6;
          const int d = in_head & 63;
          const int base = ((slot * 2) * HKV + h) * HEAD_ELEMS;
          whole_probe[base + in_head] =
              ks[h * HEAD_ELEMS + k_index(n, d)];
          whole_probe[base + HKV * HEAD_ELEMS + in_head] =
              vs[h * V_HEAD_ELEMS + v_index(n, d)];
        }
      }
    }
  }
}

extern "C" __global__ __launch_bounds__(THREADS) void producer_convert_hpc2(
    const unsigned char* kc, const unsigned char* vc, const int* page_table,
    const int* seq_lens, u32* raw_sink, half* probe8, half* whole_probe,
    int pt_stride) {
  extern __shared__ __align__(1024) unsigned char storage[];
  producer_body<1, 0>(kc, vc, page_table, seq_lens, raw_sink, probe8,
                      whole_probe, pt_stride, storage);
}

extern "C" __global__ __launch_bounds__(THREADS) void producer_gather_hpc2(
    const unsigned char* kc, const unsigned char* vc, const int* page_table,
    const int* seq_lens, u32* raw_sink, half* probe8, half* whole_probe,
    int pt_stride) {
  extern __shared__ __align__(1024) unsigned char storage[];
  producer_body<0, 0>(kc, vc, page_table, seq_lens, raw_sink, probe8,
                      whole_probe, pt_stride, storage);
}

extern "C" __global__ __launch_bounds__(THREADS) void producer_validate_hpc2(
    const unsigned char* kc, const unsigned char* vc, const int* page_table,
    const int* seq_lens, u32* raw_sink, half* probe8, half* whole_probe,
    int pt_stride) {
  extern __shared__ __align__(1024) unsigned char storage[];
  producer_body<1, 1>(kc, vc, page_table, seq_lens, raw_sink, probe8,
                      whole_probe, pt_stride, storage);
}
"""


class HPC2ProducerKernels:
    def __init__(self) -> None:
        module = cp.RawModule(
            code=CUDA_SRC,
            options=("--std=c++17", "-arch=sm_90a", "--use_fast_math"),
        )
        self.convert = module.get_function("producer_convert_hpc2")
        self.gather = module.get_function("producer_gather_hpc2")
        self.validate = module.get_function("producer_validate_hpc2")
        for fn in (self.convert, self.gather, self.validate):
            fn.max_dynamic_shared_size_bytes = SMEM_BYTES

    @staticmethod
    def launch(fn: cp.RawKernel, data: dict[str, object], raw_sink: torch.Tensor,
               probe8: torch.Tensor, whole_probe: torch.Tensor) -> None:
        args = (
            np.uint64(data["k_cache"].data_ptr()),
            np.uint64(data["v_cache"].data_ptr()),
            np.uint64(data["page_table"].data_ptr()),
            np.uint64(data["seq_lens"].data_ptr()),
            np.uint64(raw_sink.data_ptr()),
            np.uint64(probe8.data_ptr()),
            np.uint64(whole_probe.data_ptr()),
            np.int32(data["page_table"].stride(0)),
        )
        with cp.cuda.ExternalStream(torch.cuda.current_stream().cuda_stream):
            fn((BLOCKS,), (THREADS,), args, shared_mem=SMEM_BYTES)


def _last_tile_reference(data: dict[str, object], b: int,
                         split: int) -> torch.Tensor:
    seq = int(data["seq_lens"][b])
    nblk = math.ceil(seq / BN)
    per = math.ceil(nblk / SPLITS)
    blk1 = min((split + 1) * per, nblk)
    token0 = (blk1 - 1) * BN
    ref = torch.zeros((2, HKV, BN, D), dtype=torch.float16, device="cuda")
    tokens = torch.arange(token0, token0 + BN, device="cuda")
    valid = tokens < seq
    if bool(valid.any()):
        rows = data["page_table"][b, tokens[valid]].long()
        ref[0, :, valid] = data["k_cache"].reshape(-1, HKV, D)[rows].permute(1, 0, 2).half()
        ref[1, :, valid] = data["v_cache"].reshape(-1, HKV, D)[rows].permute(1, 0, 2).half()
    return ref


def validate(kernels: HPC2ProducerKernels, data: dict[str, object],
             buffers: tuple[torch.Tensor, ...]) -> bool:
    raw_sink, probe8, whole_probe = buffers
    kernels.launch(kernels.validate, data, raw_sink, probe8, whole_probe)
    torch.cuda.synchronize()
    ok = True
    for slot, (b, split, label) in enumerate(
        ((0, 3, "full"), (BATCH - 1, SPLITS - 1, "ragged"))
    ):
        ref = _last_tile_reference(data, b, split)
        exact = bool(torch.equal(whole_probe[slot], ref))
        mismatches = int((whole_probe[slot] != ref).sum())
        ok = ok and exact
        print(f"OKC| whole_tile_both_heads {label}: exact={exact} "
              f"mismatches={mismatches}")
    print(f"OKC| hpc2_producer_layout_check {'PASSED' if ok else 'FAILED'}")
    return ok


def median_mad(values: list[float]) -> tuple[float, float]:
    med = statistics.median(values)
    return med, statistics.median(abs(x - med) for x in values)


def timing(candidate: HPC2ProducerKernels, control: h18.WideProducerKernels,
           data: dict[str, object], candidate_buffers: tuple[torch.Tensor, ...],
           control_buffers: tuple[torch.Tensor, ...], reps: int
           ) -> dict[str, tuple[float, float]]:
    c_raw, c_probe, c_whole = candidate_buffers
    h_raw, h_probe, h_whole = control_buffers
    flush = torch.empty(512 * 1024 * 1024, dtype=torch.uint8, device="cuda")

    def hpc2_convert() -> None:
        candidate.launch(candidate.convert, data, c_raw, c_probe, c_whole)

    def hpc2_gather() -> None:
        candidate.launch(candidate.gather, data, c_raw, c_probe, c_whole)

    def h18_convert() -> None:
        control.launch(control.convert, data, h_raw, h_probe, h_whole)

    def h18_gather() -> None:
        control.launch(control.gather, data, h_raw, h_probe, h_whole)

    fns = {
        "hpc2_convert": hpc2_convert,
        "hpc2_gather": hpc2_gather,
        "h18_convert": h18_convert,
        "h18_gather": h18_gather,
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
    print(
        f"OKC| gather_speedup={stats['h18_gather'][0] / stats['hpc2_gather'][0]:.4f}x "
        f"convert_speedup={stats['h18_convert'][0] / stats['hpc2_convert'][0]:.4f}x "
        f"gather_gate={'PASSED' if stats['hpc2_gather'][0] <= GATHER_GATE_US else 'FAILED'} "
        f"convert_gate={'PASSED' if stats['hpc2_convert'][0] <= CONVERT_GATE_US else 'FAILED'}"
    )
    return stats


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reps", type=int, default=21)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required")
    torch.manual_seed(0)
    data, _ = h18.h15.h11.make_input()
    candidate = HPC2ProducerKernels()
    control = h18.WideProducerKernels()
    candidate_buffers = (
        torch.empty(BLOCKS, dtype=torch.int32, device="cuda"),
        torch.empty((BLOCKS, 8), dtype=torch.float16, device="cuda"),
        torch.empty((2, 2, HKV, BN, D), dtype=torch.float16, device="cuda"),
    )
    control_buffers = (
        torch.empty(h18.BLOCKS, dtype=torch.int32, device="cuda"),
        torch.empty((h18.BLOCKS, 4), dtype=torch.float16, device="cuda"),
        torch.empty((2, 2, BN, D), dtype=torch.float16, device="cuda"),
    )
    attrs = {
        "hpc2_convert": h18.h15._attrs(candidate.convert),
        "hpc2_gather": h18.h15._attrs(candidate.gather),
        "h18_convert": h18.h15._attrs(control.convert),
        "h18_gather": h18.h15._attrs(control.gather),
    }
    print(f"OKC| attrs {attrs}")
    if not validate(candidate, data, candidate_buffers):
        raise SystemExit(2)
    if any(attrs[name]["local_size_bytes"] != 0
           for name in ("hpc2_convert", "hpc2_gather")):
        print("OKC| zero_spill_gate FAILED")
        raise SystemExit(3)
    print("OKC| zero_spill_gate PASSED")
    stats = timing(
        candidate, control, data, candidate_buffers, control_buffers, args.reps
    )
    if stats["hpc2_gather"][0] > GATHER_GATE_US:
        raise SystemExit(4)
    if stats["hpc2_convert"][0] > CONVERT_GATE_US:
        raise SystemExit(5)


if __name__ == "__main__":
    main()
