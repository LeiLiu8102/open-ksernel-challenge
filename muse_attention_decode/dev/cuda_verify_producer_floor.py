"""H100 H15: isolate H14's page-table gather and FP8-to-FP16 producer floor.

The grid, split routing, 160-thread CTA allocation, 32 KiB shared allocation, raw ``cp.async``
loads, conversion, and WGMMA swizzles match H14.  Only warp 4 is active, giving the producer a
favorable occupancy lower bound with no consumer waits.  A gather-only kernel separates raw
page-table/cache traffic from scalar conversion plus swizzled shared stores.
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
import cuda_verify_wgmma_probe as h14  # noqa: E402


h11 = h14.h11
BATCH = h11.BATCH
HKV = h11.HKV
D = h11.D
SPLITS = h11.SPLITS
BN = h11.BN
THREADS = 160
BLOCKS = BATCH * HKV * SPLITS
H08_US = 191.47


CUDA_SRC = r"""
#include <cuda_fp8.h>
#include <cuda_fp16.h>

typedef unsigned int u32;

constexpr int HKV = 2;
constexpr int D = 64;
constexpr int SPLITS = 16;
constexpr int BN = 32;
constexpr int THREADS = 160;
constexpr int RAW_BYTES = 2 * BN * D;
constexpr int K_HALF = BN * D;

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

template <int CONVERT>
__device__ __forceinline__ void producer_body(
    const unsigned char* __restrict__ kc,
    const unsigned char* __restrict__ vc,
    const int* __restrict__ page_table,
    const int* __restrict__ seq_lens,
    u32* __restrict__ raw_sink,
    half* __restrict__ probe,
    int pt_stride,
    unsigned char* storage) {
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  if (warp != 4) return;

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

    if constexpr (CONVERT) {
      volatile half* ks = reinterpret_cast<half*>(storage + 8192 + buf * 12288);
      volatile half* vs = ks + K_HALF;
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
    }
  }

  if (lane == 0 && niter > 0) {
    const int buf = (niter - 1) & 1;
    const unsigned char* raw = storage + buf * RAW_BYTES;
    raw_sink[blockIdx.x] = (u32)raw[0] | ((u32)raw[BN * D] << 8) |
                           ((u32)raw[BN * D - 1] << 16) | ((u32)raw[2 * BN * D - 1] << 24);
    if constexpr (CONVERT) {
      volatile half* ks = reinterpret_cast<half*>(storage + 8192 + buf * 12288);
      volatile half* vs = ks + K_HALF;
      const int k00 = 0;
      const int v00 = 0;
      const int klast = 31 * D + (((7 ^ (31 & 7)) << 3) + 7);
      const int vlast = 63 * 64 + (((3 ^ (63 & 7)) << 3) + 7);
      probe[4 * blockIdx.x] = ks[k00];
      probe[4 * blockIdx.x + 1] = vs[v00];
      probe[4 * blockIdx.x + 2] = ks[klast];
      probe[4 * blockIdx.x + 3] = vs[vlast];
    }
  }
}

extern "C" __global__ __launch_bounds__(THREADS) void producer_convert(
    const unsigned char* kc, const unsigned char* vc, const int* page_table,
    const int* seq_lens, u32* raw_sink, half* probe, int pt_stride) {
  __shared__ __align__(1024) unsigned char storage[32768];
  producer_body<1>(kc, vc, page_table, seq_lens, raw_sink, probe, pt_stride, storage);
}

extern "C" __global__ __launch_bounds__(THREADS) void producer_gather(
    const unsigned char* kc, const unsigned char* vc, const int* page_table,
    const int* seq_lens, u32* raw_sink, half* probe, int pt_stride) {
  __shared__ __align__(1024) unsigned char storage[32768];
  producer_body<0>(kc, vc, page_table, seq_lens, raw_sink, probe, pt_stride, storage);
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


class ProducerKernels:
    def __init__(self) -> None:
        module = cp.RawModule(code=CUDA_SRC, options=("--std=c++17", "-arch=sm_90a", "--use_fast_math"))
        self.convert = module.get_function("producer_convert")
        self.gather = module.get_function("producer_gather")

    @staticmethod
    def launch(fn: cp.RawKernel, data: dict[str, object], raw_sink: torch.Tensor,
               probe: torch.Tensor) -> None:
        args = (
            np.uint64(data["k_cache"].data_ptr()),
            np.uint64(data["v_cache"].data_ptr()),
            np.uint64(data["page_table"].data_ptr()),
            np.uint64(data["seq_lens"].data_ptr()),
            np.uint64(raw_sink.data_ptr()),
            np.uint64(probe.data_ptr()),
            np.int32(data["page_table"].stride(0)),
        )
        with cp.cuda.ExternalStream(torch.cuda.current_stream().cuda_stream):
            fn((BLOCKS,), (THREADS,), args)


def last_tile_probe(data: dict[str, object], b: int, h: int, split: int) -> torch.Tensor:
    seq = int(data["seq_lens"][b])
    nblk = math.ceil(seq / BN)
    per = math.ceil(nblk / SPLITS)
    blk1 = min((split + 1) * per, nblk)
    token0 = (blk1 - 1) * BN
    kflat = data["k_cache"].reshape(-1, HKV, D)
    vflat = data["v_cache"].reshape(-1, HKV, D)
    values = []
    for n, d, cache in ((0, 0, kflat), (0, 0, vflat), (31, 63, kflat), (31, 63, vflat)):
        token = token0 + n
        if token < seq:
            row = data["page_table"][b, token].long()
            values.append(cache[row, h, d].half())
        else:
            values.append(torch.zeros((), dtype=torch.float16, device="cuda"))
    return torch.stack(values)


def validate(kernels: ProducerKernels, data: dict[str, object], raw_sink: torch.Tensor,
             probe: torch.Tensor) -> bool:
    kernels.launch(kernels.convert, data, raw_sink, probe)
    torch.cuda.synchronize()
    ok = True
    for b, h, split in ((0, 0, 3), (BATCH - 1, 1, SPLITS - 1)):
        block = (b * HKV + h) * SPLITS + split
        got = probe[block]
        ref = last_tile_probe(data, b, h, split)
        exact = bool(torch.equal(got, ref))
        ok = ok and exact
        print(f"OKC| check b={b} h={h} split={split}: exact={exact} got={got.tolist()} ref={ref.tolist()}")
    print(f"OKC| producer_layout_check {'PASSED' if ok else 'FAILED'}")
    return ok


def median_mad(values: list[float]) -> tuple[float, float]:
    med = statistics.median(values)
    return med, statistics.median(abs(x - med) for x in values)


def timing(kernels: ProducerKernels, h14_kernel: h14.WgmmaKernel, data: dict[str, object],
           q: torch.Tensor, outputs: tuple[torch.Tensor, ...], raw_sink: torch.Tensor,
           probe: torch.Tensor, reps: int) -> dict[str, tuple[float, float]]:
    flush = torch.empty(512 * 1024 * 1024, dtype=torch.uint8, device="cuda")

    def run_convert() -> None:
        kernels.launch(kernels.convert, data, raw_sink, probe)

    def run_gather() -> None:
        kernels.launch(kernels.gather, data, raw_sink, probe)

    def run_h14() -> None:
        h14_kernel.launch(q, data, outputs)

    fns = {"convert": run_convert, "gather": run_gather, "h14": run_h14}
    for fn in fns.values():
        fn()
        fn()
    torch.cuda.synchronize()
    samples = {name: [] for name in fns}
    orders = (("convert", "gather", "h14"), ("h14", "convert", "gather"),
              ("gather", "h14", "convert"))
    for rep in range(reps):
        for name in orders[rep % len(orders)]:
            flush.add_(1)
            begin = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            begin.record()
            fns[name]()
            end.record()
            end.synchronize()
            samples[name].append(begin.elapsed_time(end) * 1000.0)
    stats = {name: median_mad(values) for name, values in samples.items()}
    for name in ("convert", "gather", "h14"):
        med, mad = stats[name]
        print(f"OKC| timing {name}_us={med:.2f} mad={mad:.2f} samples={[round(v, 2) for v in samples[name]]}")
    floor, _ = stats["convert"]
    gather, _ = stats["gather"]
    whole, _ = stats["h14"]
    print(f"OKC| floor_over_h14={floor / whole:.4f} conversion_increment_us={floor - gather:.2f} "
          f"floor_over_h08={floor / H08_US:.4f} hypothesis={'CONFIRMED' if floor >= 400.0 and floor / whole >= 0.5 else 'REFUTED'}")
    return stats


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reps", type=int, default=21)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required")
    torch.manual_seed(0)
    data, q = h11.make_input()
    outputs = h11.alloc_outputs()
    raw_sink = torch.empty(BLOCKS, dtype=torch.int32, device="cuda")
    probe = torch.empty((BLOCKS, 4), dtype=torch.float16, device="cuda")
    kernels = ProducerKernels()
    h14_kernel = h14.WgmmaKernel()
    print(f"OKC| attrs convert={_attrs(kernels.convert)} gather={_attrs(kernels.gather)} h14={_attrs(h14_kernel.fn)}")
    ok = validate(kernels, data, raw_sink, probe)
    stats = timing(kernels, h14_kernel, data, q, outputs, raw_sink, probe, args.reps) if ok else {}
    if not ok:
        raise SystemExit(2)
    if any(_attrs(fn)["local_size_bytes"] != 0 for fn in (kernels.convert, kernels.gather)):
        raise SystemExit(3)
    floor = stats["convert"][0]
    whole = stats["h14"][0]
    if floor < 400.0 or floor / whole < 0.5:
        raise SystemExit(4)


if __name__ == "__main__":
    main()
