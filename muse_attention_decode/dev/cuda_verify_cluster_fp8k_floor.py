"""H100 H23 Stage A: two-CTA whole-row handoff with raw-FP8 K.

Each two-CTA cluster owns one ``(request, split)`` pair.  Rank 0 gathers both
KV heads' complete 128-byte K rows and rank 1 gathers both heads' complete
128-byte V rows.  The head CTAs exchange the missing operand through DSMEM;
K remains E4M3 for a future direct-FP8 QK core while V is converted into the
same FP16 swizzle consumed by the previous WGMMA probes.

This is deliberately only the traffic/synchronization floor.  It executes the
production grid, page-table walks, raw traffic, DSMEM handoffs, V conversion,
and two cluster barriers per tile, but no QK/softmax/PV or final merge.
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
CLUSTERS = BATCH * SPLITS
BLOCKS = CLUSTERS * HKV
THREADS = 128
SMEM_BYTES = 24576
STAGE_A_GATE_US = 148.0
GATHER_RATIO_GATE = 0.80


CUDA_SRC = r"""
#include <cuda_fp8.h>
#include <cuda_fp16.h>

typedef unsigned int u32;

constexpr int HKV = 2;
constexpr int D = 64;
constexpr int SPLITS = 16;
constexpr int BN = 32;
constexpr int THREADS = 128;
constexpr int HEAD_ELEMS = BN * D;
constexpr int RAW_ONE = HKV * HEAD_ELEMS;
constexpr int RAW_TOTAL = 2 * RAW_ONE;
constexpr int V_HALF = 64 * D;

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

__device__ __forceinline__ u32 smem_addr(const void* p) {
  u32 r;
  asm("{ .reg .u64 t; cvta.to.shared.u64 t, %1; cvt.u32.u64 %0, t; }"
      : "=r"(r) : "l"(p));
  return r;
}

__device__ __forceinline__ unsigned char ld_cluster_u8(
    const void* local_ptr, u32 rank) {
  u32 remote;
  unsigned short value;
  const u32 local = smem_addr(local_ptr);
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;"
               : "=r"(remote) : "r"(local), "r"(rank));
  asm volatile("ld.shared::cluster.u8 %0, [%1];"
               : "=h"(value) : "r"(remote) : "memory");
  return static_cast<unsigned char>(value);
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

__device__ __forceinline__ int v_index(int n, int d) {
  const int nc = n >> 3;
  return d * 64 + ((nc ^ (d & 7)) << 3) + (n & 7);
}

template <int VALIDATE>
__device__ __forceinline__ void stage_a_body(
    const unsigned char* __restrict__ kc,
    const unsigned char* __restrict__ vc,
    const int* __restrict__ page_table,
    const int* __restrict__ seq_lens,
    u32* __restrict__ sink,
    unsigned char* __restrict__ k_probe,
    half* __restrict__ v_probe,
    int pt_stride,
    unsigned char* storage) {
  const int tid = threadIdx.x;
  const u32 rank = cluster_rank();
  const int cluster = blockIdx.x >> 1;
  const int split = cluster & (SPLITS - 1);
  const int b = cluster >> 4;
  const int h = static_cast<int>(rank);
  const int seq = seq_lens[b];
  const int nblk = (seq + BN - 1) / BN;
  const int per = (nblk + SPLITS - 1) / SPLITS;
  const int blk0 = split * per;
  const int blk1 = min(blk0 + per, nblk);
  const int niter = max(0, blk1 - blk0);

  for (int it = 0; it < niter; ++it) {
    const int buf = it & 1;
    unsigned char* raw = storage + buf * RAW_ONE;
    // Rank 0 sources K, rank 1 sources V.  Each rank loads two aligned
    // segments per thread.  Groups of eight adjacent lanes cover both heads
    // of one token, i.e. one complete 128-byte cache row per instruction.
#pragma unroll
    for (int seg = tid; seg < 256; seg += THREADS) {
      const int n = seg >> 3;
      const int in_row = seg & 7;
      const int src_h = in_row >> 2;
      const int d16 = (in_row & 3) * 16;
      const int token = (blk0 + it) * BN + n;
      const bool valid = token < seq;
      int row = 0;
      if (valid) row = page_table[b * pt_stride + token];
      const unsigned char* cache = rank == 0 ? kc : vc;
      const long long off =
          static_cast<long long>(row) * HKV * D + src_h * D + d16;
      cp_async_16(raw + src_h * HEAD_ELEMS + n * D + d16,
                  cache + off, valid ? 16 : 0);
    }
    cp_commit_wait();
    // Publish both full-row operands before either head consumes the peer.
    cluster_sync();

    volatile half* vs = reinterpret_cast<half*>(
        storage + RAW_TOTAL + buf * V_HALF * sizeof(half));
#pragma unroll
    for (int x = tid; x < HEAD_ELEMS; x += THREADS) {
      const int n = x >> 6;
      const int d = x & 63;
      const unsigned char v = ld_cluster_u8(
          raw + h * HEAD_ELEMS + x, 1);
      vs[v_index(n, d)] = fp8_to_half(v);
    }
    __threadfence_block();

    // Touch every raw K byte through the intended local/remote path.  The
    // packed sink is not a correctness surrogate; full final tiles are copied
    // by the validation entry point.
    u32 packed = 0;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
      const int x = tid + j * THREADS;
      packed ^= static_cast<u32>(ld_cluster_u8(
          raw + h * HEAD_ELEMS + x, 0)) << (8 * (j & 3));
    }
    if (tid == 0) sink[blockIdx.x] = packed;

    if constexpr (VALIDATE) {
      if (it == niter - 1) {
        int slot = -1;
        if (blockIdx.x == 6) slot = 0;    // b=0, h=0, split=3
        if (blockIdx.x == 511) slot = 1;  // b=15, h=1, split=15
        if (slot >= 0) {
          for (int x = tid; x < HEAD_ELEMS; x += THREADS) {
            const int n = x >> 6;
            const int d = x & 63;
            k_probe[slot * HEAD_ELEMS + x] = ld_cluster_u8(
                raw + h * HEAD_ELEMS + x, 0);
            v_probe[slot * HEAD_ELEMS + x] = vs[v_index(n, d)];
          }
        }
      }
    }

    // A producer may not overwrite a ping-pong buffer until both head CTAs
    // have consumed its local and remote operands.  In validation mode this
    // also keeps the peer alive until any final-tile DSMEM copy is complete.
    cluster_sync();
  }
}

extern "C" __global__ void __launch_bounds__(THREADS) __cluster_dims__(2, 1, 1)
stage_a_cluster_fp8k(
    const unsigned char* kc, const unsigned char* vc, const int* page_table,
    const int* seq_lens, u32* sink, unsigned char* k_probe, half* v_probe,
    int pt_stride) {
  __shared__ __align__(1024) unsigned char storage[24576];
  stage_a_body<0>(kc, vc, page_table, seq_lens, sink, k_probe, v_probe,
                  pt_stride, storage);
}

extern "C" __global__ void __launch_bounds__(THREADS) __cluster_dims__(2, 1, 1)
stage_a_cluster_fp8k_validate(
    const unsigned char* kc, const unsigned char* vc, const int* page_table,
    const int* seq_lens, u32* sink, unsigned char* k_probe, half* v_probe,
    int pt_stride) {
  __shared__ __align__(1024) unsigned char storage[24576];
  stage_a_body<1>(kc, vc, page_table, seq_lens, sink, k_probe, v_probe,
                  pt_stride, storage);
}
"""


def _fptr(fn: cp.RawKernel) -> int:
    for obj in (fn, getattr(fn, "kernel", None)):
        ptr = getattr(obj, "ptr", None)
        if ptr is not None:
            return int(ptr)
    raise AttributeError("no CUfunction pointer")


class ClusterFP8Kernels:
    def __init__(self) -> None:
        module = cp.RawModule(
            code=CUDA_SRC,
            options=("--std=c++17", "-arch=sm_90", "--use_fast_math"),
        )
        self.stage_a = module.get_function("stage_a_cluster_fp8k")
        self.validate = module.get_function("stage_a_cluster_fp8k_validate")
        drv = cp.cuda.driver
        attr = getattr(drv, "CU_FUNC_ATTRIBUTE_NON_PORTABLE_CLUSTER_SIZE_ALLOWED", 14)
        for fn in (self.stage_a, self.validate):
            drv.funcSetAttribute(_fptr(fn), attr, 1)

    @staticmethod
    def launch(fn: cp.RawKernel, data: dict[str, object],
               buffers: tuple[torch.Tensor, ...]) -> None:
        sink, k_probe, v_probe = buffers
        args = (
            np.uint64(data["k_cache"].data_ptr()),
            np.uint64(data["v_cache"].data_ptr()),
            np.uint64(data["page_table"].data_ptr()),
            np.uint64(data["seq_lens"].data_ptr()),
            np.uint64(sink.data_ptr()),
            np.uint64(k_probe.data_ptr()),
            np.uint64(v_probe.data_ptr()),
            np.int32(data["page_table"].stride(0)),
        )
        with cp.cuda.ExternalStream(torch.cuda.current_stream().cuda_stream):
            fn((BLOCKS,), (THREADS,), args)


def _last_tile_reference(data: dict[str, object], b: int, h: int,
                         split: int) -> tuple[torch.Tensor, torch.Tensor]:
    seq = int(data["seq_lens"][b])
    nblk = math.ceil(seq / BN)
    per = math.ceil(nblk / SPLITS)
    blk1 = min((split + 1) * per, nblk)
    token0 = (blk1 - 1) * BN
    k_ref = torch.zeros((BN, D), dtype=torch.uint8, device="cuda")
    v_ref = torch.zeros((BN, D), dtype=torch.float16, device="cuda")
    tokens = torch.arange(token0, token0 + BN, device="cuda")
    valid = tokens < seq
    if bool(valid.any()):
        rows = data["page_table"][b, tokens[valid]].long()
        k_rows = data["k_cache"].reshape(-1, HKV, D)[rows, h]
        k_ref[valid] = k_rows.view(torch.uint8)
        v_ref[valid] = data["v_cache"].reshape(-1, HKV, D)[rows, h].half()
    return k_ref, v_ref


def validate(kernels: ClusterFP8Kernels, data: dict[str, object],
             buffers: tuple[torch.Tensor, ...]) -> bool:
    kernels.launch(kernels.validate, data, buffers)
    torch.cuda.synchronize()
    _, k_probe, v_probe = buffers
    k_first = k_probe.clone()
    v_first = v_probe.clone()
    kernels.launch(kernels.validate, data, buffers)
    torch.cuda.synchronize()
    repeat = bool(torch.equal(k_probe, k_first) and torch.equal(v_probe, v_first))
    ok = True
    for slot, (b, h, split, label) in enumerate(
        ((0, 0, 3, "full"), (BATCH - 1, 1, SPLITS - 1, "ragged"))
    ):
        k_ref, v_ref = _last_tile_reference(data, b, h, split)
        k_exact = bool(torch.equal(k_probe[slot], k_ref))
        v_exact = bool(torch.equal(v_probe[slot], v_ref))
        k_mismatch = int((k_probe[slot] != k_ref).sum())
        v_mismatch = int((v_probe[slot] != v_ref).sum())
        ok = ok and k_exact and v_exact
        print(f"OKC| whole_tile_check {label}: k_raw_exact={k_exact} "
              f"k_mismatches={k_mismatch} v_half_exact={v_exact} "
              f"v_mismatches={v_mismatch}")
    print(f"OKC| exact_repeat {'PASSED' if repeat else 'FAILED'}")
    print(f"OKC| cluster_fp8k_layout_check "
          f"{'PASSED' if ok and repeat else 'FAILED'}")
    return bool(ok and repeat)


def median_mad(values: list[float]) -> tuple[float, float]:
    med = statistics.median(values)
    return med, statistics.median(abs(x - med) for x in values)


def timing(candidate: ClusterFP8Kernels, baseline: h18.WideProducerKernels,
           data: dict[str, object], candidate_buffers: tuple[torch.Tensor, ...],
           baseline_buffers: tuple[torch.Tensor, ...], reps: int
           ) -> dict[str, tuple[float, float]]:
    b_raw, b_probe, b_whole = baseline_buffers
    flush = torch.empty(512 * 1024 * 1024, dtype=torch.uint8, device="cuda")

    def stage_a() -> None:
        candidate.launch(candidate.stage_a, data, candidate_buffers)

    def h18_convert() -> None:
        baseline.launch(baseline.convert, data, b_raw, b_probe, b_whole)

    def h18_gather() -> None:
        baseline.launch(baseline.gather, data, b_raw, b_probe, b_whole)

    fns = {
        "cluster_fp8k_vconvert": stage_a,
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
    candidate_us = stats["cluster_fp8k_vconvert"][0]
    gather_ratio = candidate_us / stats["h18_gather"][0]
    passed = candidate_us <= STAGE_A_GATE_US and gather_ratio <= GATHER_RATIO_GATE
    print(
        f"OKC| speedup_vs_h18_convert="
        f"{stats['h18_convert'][0] / candidate_us:.4f}x "
        f"ratio_vs_h18_gather={gather_ratio:.4f} "
        f"absolute_gate={'PASSED' if candidate_us <= STAGE_A_GATE_US else 'FAILED'} "
        f"paired_gate={'PASSED' if gather_ratio <= GATHER_RATIO_GATE else 'FAILED'} "
        f"stage_a_gate={'PASSED' if passed else 'FAILED'}"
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
    candidate = ClusterFP8Kernels()
    baseline = h18.WideProducerKernels()
    candidate_buffers = (
        torch.empty(BLOCKS, dtype=torch.int32, device="cuda"),
        torch.empty((2, BN, D), dtype=torch.uint8, device="cuda"),
        torch.empty((2, BN, D), dtype=torch.float16, device="cuda"),
    )
    baseline_buffers = (
        torch.empty(h18.BLOCKS, dtype=torch.int32, device="cuda"),
        torch.empty((h18.BLOCKS, 4), dtype=torch.float16, device="cuda"),
        torch.empty((2, 2, BN, D), dtype=torch.float16, device="cuda"),
    )
    attrs = {
        "cluster_fp8k": h18.h15._attrs(candidate.stage_a),
        "h18_convert": h18.h15._attrs(baseline.convert),
        "h18_gather": h18.h15._attrs(baseline.gather),
    }
    print(f"OKC| attrs {attrs}")
    if not validate(candidate, data, candidate_buffers):
        raise SystemExit(2)
    cattrs = attrs["cluster_fp8k"]
    resources_ok = (
        cattrs["local_size_bytes"] == 0
        and cattrs["num_regs"] <= 64
        and cattrs["shared_size_bytes"] <= SMEM_BYTES
    )
    print(f"OKC| resource_gate {'PASSED' if resources_ok else 'FAILED'}")
    if not resources_ok:
        raise SystemExit(3)
    stats = timing(
        candidate, baseline, data, candidate_buffers, baseline_buffers, args.reps
    )
    candidate_us = stats["cluster_fp8k_vconvert"][0]
    gather_us = stats["h18_gather"][0]
    if (candidate_us > STAGE_A_GATE_US
            or candidate_us / gather_us > GATHER_RATIO_GATE):
        raise SystemExit(4)


if __name__ == "__main__":
    main()
