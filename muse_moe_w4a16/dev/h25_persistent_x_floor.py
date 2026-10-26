"""H25 Stage A: persistent full-X CTA traffic/synchronization floor.

Run only after the H25 preregistration in EXPERIMENTS.md:

    OKC_H100_IDENTITY=/Users/cokeice/.ssh/nebius_personal \
      OKC_WS=moe-h25-persistent-x tools/h100/run.sh --lock \
      python muse_moe_w4a16/dev/h25_persistent_x_floor.py

This probe deliberately contains no weight decode or MMA.  It executes the
registered expert-major pack, full 128-KiB activation transfers, production
shared-read counts, disjoint intermediate stores, and cooperative G1/G2 grid
handoff.  Passing authorizes only a real-core Stage B.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch


HERE = Path(__file__).resolve().parent
PROBLEM = HERE.parent
ROOT = PROBLEM.parent
sys.path.insert(0, str(PROBLEM))
sys.path.insert(0, str(ROOT / "tools" / "h100"))
import reference  # noqa: E402
import submission as base  # noqa: E402
from bench import Timer  # noqa: E402


BS = 32
SEED = 505
BLOCK = 128
SHARDS = 8
CHUNK = 16
HIDDEN = 4096
ROW_BYTES = HIDDEN * 2
TILE_BYTES = CHUNK * ROW_BYTES
DYNAMIC_SMEM_BYTES = TILE_BYTES
REPS = 40
INCUMBENT_US = 157.568
INCUMBENT_TOL = 0.10
STAGE_CEILING_US = 40.996
STAGE_RATIO_CEILING = 0.26018
SMS = 132


CUDA_SRC = r"""
#include <cooperative_groups.h>

namespace cg = cooperative_groups;
typedef unsigned short u16;
typedef unsigned int u32;
typedef unsigned long long u64;
struct alignas(16) U4 { u32 x, y, z, w; };

extern __shared__ __align__(128) unsigned char dynamic_smem[];

__device__ __forceinline__ u32 smem_u32(const void* p) {
  u32 a;
  asm("{ .reg .u64 t; cvta.to.shared.u64 t, %1; cvt.u32.u64 %0, t; }"
      : "=r"(a) : "l"(p));
  return a;
}

__device__ __forceinline__ U4 lds128(const void* p) {
  U4 v;
  const u32 a = smem_u32(p);
  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "r"(a));
  return v;
}

__device__ __forceinline__ void mbar_wait(u32 bar, int phase) {
  asm volatile(
      "{ .reg .pred done; H25_WAIT: "
      "mbarrier.try_wait.parity.shared::cta.b64 done, [%0], %1; "
      "@!done bra H25_WAIT; }"
      :: "r"(bar), "r"(phase) : "memory");
}

__device__ __forceinline__ void bulk_16k(u32 dst, const void* src, u32 bar) {
  asm volatile(
      "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes "
      "[%0], [%1], %2, [%3];"
      :: "r"(dst), "l"(src), "r"(16384), "r"(bar) : "memory");
}

__device__ __forceinline__ void load_tile(
    const U4* src, u32 bar, int phase) {
  if (threadIdx.x == 0) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
                 :: "r"(bar), "r"(131072));
#pragma unroll
    for (int part = 0; part < 8; ++part)
      bulk_16k(smem_u32(dynamic_smem + part * 16384),
               src + part * 1024, bar);
    mbar_wait(bar, phase);
  }
  __syncthreads();
}

__device__ __forceinline__ U4 pattern(size_t q) {
  const u32 lo = (u32)q;
  const u32 hi = (u32)(q >> 32);
  return {lo ^ 0x243f6a88u, hi ^ 0x85a308d3u,
          lo * 1664525u + 1013904223u, ~lo ^ (hi * 2246822519u)};
}

__device__ __forceinline__ bool same(U4 a, U4 b) {
  return a.x == b.x && a.y == b.y && a.z == b.z && a.w == b.w;
}

// One block per expert.  Every real chunk is padded to sixteen contiguous
// rows by repeating its final valid row, which makes each 128-KiB bulk source
// contiguous without changing any valid route value.
extern "C" __global__ void __launch_bounds__(128)
h25_pack(const u16* __restrict__ x, const int* __restrict__ counts,
         const int* __restrict__ list, int M, U4* __restrict__ packed) {
  const int e = blockIdx.x;
  const int count = counts[e];
  const int padded = ((count + 15) / 16) * 16;
  for (int row = 0; row < padded; ++row) {
    const int source_row = min(row, count - 1);
    const int token = list[(size_t)e * M + source_row] >> 3;
    const U4* src = (const U4*)(x + (size_t)token * 4096);
    U4* dst = packed + ((size_t)e * M + row) * 512;
    for (int q = threadIdx.x; q < 512; q += blockDim.x)
      dst[q] = src[q];
  }
}

template <bool VALIDATE>
__device__ __forceinline__ void persistent_x(
    const int* __restrict__ counts, int M,
    const U4* __restrict__ packed_x, U4* __restrict__ packed_inter,
    u32* __restrict__ checksums, u32* __restrict__ mismatch) {
  __shared__ __align__(8) u64 barrier;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int shard = blockIdx.x & 7;
  const int chunk_id = blockIdx.x >> 3;

  const int count = counts[lane];
  const int chunks = (count + 15) / 16;
  int prefix = chunks;
#pragma unroll
  for (int offset = 1; offset < 32; offset <<= 1) {
    const int value = __shfl_up_sync(0xffffffffu, prefix, offset);
    if (lane >= offset) prefix += value;
  }
  const int expert = __popc(__ballot_sync(0xffffffffu, prefix <= chunk_id));
  const int local_chunk = chunk_id - __shfl_sync(
      0xffffffffu, prefix - chunks, expert);
  const int row0 = local_chunk * 16;
  const size_t tile_q = ((size_t)expert * M + row0) * 512;
  const U4* xsrc = packed_x + tile_q;
  U4* isrc = packed_inter + tile_q;
  const u32 bar = smem_u32(&barrier);
  u32 fold = 0x9e3779b9u ^ (u32)blockIdx.x ^ (u32)tid;
  u32 errors = 0;

  if (tid == 0)
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(bar));
  __syncthreads();

  load_tile(xsrc, bar, 0);
  if (VALIDATE) {
    for (int q = tid; q < 8192; q += 128)
      errors += !same(lds128(dynamic_smem + q * 16), xsrc[q]);
  }

  // Production G1 reads: each of four warps consumes the same 16-token X
  // fragment for every one of 16 owned four-output-tile groups.
#pragma unroll 1
  for (int tile_group = 0; tile_group < 16; ++tile_group) {
#pragma unroll 1
    for (int group = 0; group < 64; ++group) {
      const int g = lane >> 2;
      const int t = lane & 3;
      const int col = group * 64 + t * 16;
      const int q0 = (g * 4096 + col) >> 3;
      const int q1 = ((g + 8) * 4096 + col) >> 3;
      const U4 a = lds128(dynamic_smem + q0 * 16);
      const U4 b = lds128(dynamic_smem + (q0 + 1) * 16);
      const U4 c = lds128(dynamic_smem + q1 * 16);
      const U4 d = lds128(dynamic_smem + (q1 + 1) * 16);
      fold ^= a.x ^ b.y ^ c.z ^ d.w;
    }
  }

  // Each shard owns 512 disjoint intermediate columns for all sixteen rows.
  const int shard_q0 = shard * 64;
  for (int q = tid; q < 1024; q += 128) {
    const int row = q >> 6;
    const int col_q = q & 63;
    const size_t out_q = tile_q + row * 512 + shard_q0 + col_q;
    packed_inter[out_q] = pattern(out_q);
  }
  __threadfence();
  cg::this_grid().sync();

  load_tile(isrc, bar, 1);
  if (VALIDATE) {
    for (int q = tid; q < 8192; q += 128) {
      const U4 got = lds128(dynamic_smem + q * 16);
      errors += !same(got, pattern(tile_q + q));
    }
  }

  // Production G2 shared reads: eight owned four-output-tile groups.
#pragma unroll 1
  for (int tile_group = 0; tile_group < 8; ++tile_group) {
#pragma unroll 1
    for (int group = 0; group < 64; ++group) {
      const int g = lane >> 2;
      const int t = lane & 3;
      const int col = group * 64 + t * 16;
      const int q0 = (g * 4096 + col) >> 3;
      const int q1 = ((g + 8) * 4096 + col) >> 3;
      const U4 a = lds128(dynamic_smem + q0 * 16);
      const U4 b = lds128(dynamic_smem + (q0 + 1) * 16);
      const U4 c = lds128(dynamic_smem + q1 * 16);
      const U4 d = lds128(dynamic_smem + (q1 + 1) * 16);
      fold ^= a.w ^ b.z ^ c.y ^ d.x;
    }
  }

  checksums[(size_t)blockIdx.x * 128 + tid] = fold;
  if (VALIDATE && errors) atomicAdd(mismatch, errors);
  __syncthreads();
  if (tid == 0) asm volatile("mbarrier.inval.shared::cta.b64 [%0];" :: "r"(bar));
}

extern "C" __global__ void __launch_bounds__(128)
h25_validate(const int* counts, int M, const U4* packed_x,
             U4* packed_inter, u32* checksums, u32* mismatch) {
  persistent_x<true>(counts, M, packed_x, packed_inter, checksums, mismatch);
}

extern "C" __global__ void __launch_bounds__(128)
h25_timed(const int* counts, int M, const U4* packed_x,
          U4* packed_inter, u32* checksums, u32* mismatch) {
  persistent_x<false>(counts, M, packed_x, packed_inter, checksums, mismatch);
}
"""


def _fptr(fn) -> int:
    for obj in (fn, getattr(fn, "kernel", None)):
        ptr = getattr(obj, "ptr", None)
        if ptr is not None:
            return int(ptr)
    raise AttributeError("no CUfunction pointer")


def _launch(cp, fn, grid, args, shared=0):
    with cp.cuda.ExternalStream(torch.cuda.current_stream().cuda_stream):
        fn((grid,), (BLOCK,), args, shared_mem=shared)


def _pack_exact(data, counts, route_list, packed) -> bool:
    routes = route_list.view(base.N_LOCAL, BS)
    for expert, count in enumerate(counts):
        if count == 0:
            continue
        padded = ((count + CHUNK - 1) // CHUNK) * CHUNK
        for row in range(padded):
            token = int(routes[expert, min(row, count - 1)].item()) >> 3
            if not torch.equal(packed[expert, row], data["hidden_states"][token]):
                return False
    return True


def main() -> None:
    import cupy as cp

    script_hash = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    props = torch.cuda.get_device_properties(0)
    if props.multi_processor_count != SMS:
        raise RuntimeError(f"H25 requires the calibrated 132-SM H100, got {props.multi_processor_count}")

    weights = reference.generate_weights(reference.WEIGHTS_SEED)
    state = base.prepare(weights)
    if not state.get("mine") or not state.get("merged"):
        raise RuntimeError("exact E04 merged incumbent unavailable")
    state["pdl"] = False

    data = reference.generate_input(BS, "ep8", seed=SEED)
    inp = base._prep_inputs(data)
    route_bufs = base._alloc(BS, "cuda", base.N_LOCAL * 2)
    base._launch_route(state, inp, route_bufs)
    torch.cuda.synchronize()
    counts = tuple(int(v) for v in route_bufs["cnt"].cpu().tolist())
    chunks = tuple((v + CHUNK - 1) // CHUNK for v in counts)
    total_chunks = sum(chunks)
    grid = SHARDS * total_chunks
    padded_rows = CHUNK * total_chunks
    if grid > SMS:
        raise RuntimeError(f"cooperative capacity impossible before compile: grid {grid} > {SMS}")

    packed_x = torch.empty((base.N_LOCAL, BS, HIDDEN), dtype=torch.bfloat16, device="cuda")
    packed_inter = torch.empty_like(packed_x)
    checksums = torch.empty(grid * BLOCK, dtype=torch.int32, device="cuda")
    mismatch = torch.zeros(1, dtype=torch.int32, device="cuda")

    module = cp.RawModule(
        code=CUDA_SRC,
        options=("--std=c++17", "-arch=sm_90a"),
        enable_cooperative_groups=True,
    )
    pack_kernel = module.get_function("h25_pack")
    validate_kernel = module.get_function("h25_validate")
    timed_kernel = module.get_function("h25_timed")
    for fn in (validate_kernel, timed_kernel):
        fn.max_dynamic_shared_size_bytes = DYNAMIC_SMEM_BYTES

    attrs = timed_kernel.attributes
    occupancy = int(cp.cuda.driver.occupancyMaxActiveBlocksPerMultiprocessor(
        _fptr(timed_kernel), BLOCK, DYNAMIC_SMEM_BYTES))
    resources = {
        "registers": int(attrs.get("num_regs", -1)),
        "local_bytes": int(attrs.get("local_size_bytes", -1)),
        "static_shared_bytes": int(attrs.get("shared_size_bytes", -1)),
        "dynamic_shared_bytes": DYNAMIC_SMEM_BYTES,
        "occupancy_cta_per_sm": occupancy,
        "cooperative_capacity_ctas": occupancy * SMS,
    }

    pack_args = (
        np.uint64(inp[0].data_ptr()), np.uint64(route_bufs["cnt"].data_ptr()),
        np.uint64(route_bufs["lst"].data_ptr()), np.int32(BS),
        np.uint64(packed_x.data_ptr()),
    )
    floor_args = (
        np.uint64(route_bufs["cnt"].data_ptr()), np.int32(BS),
        np.uint64(packed_x.data_ptr()), np.uint64(packed_inter.data_ptr()),
        np.uint64(checksums.data_ptr()), np.uint64(mismatch.data_ptr()),
    )

    def pack_fn():
        _launch(cp, pack_kernel, base.N_LOCAL, pack_args)

    def validate_fn():
        pack_fn()
        _launch(cp, validate_kernel, grid, floor_args, DYNAMIC_SMEM_BYTES)
        return checksums

    def timed_fn():
        pack_fn()
        _launch(cp, timed_kernel, grid, floor_args, DYNAMIC_SMEM_BYTES)
        return checksums

    mismatch.zero_()
    validate_fn()
    torch.cuda.synchronize()
    pack_ok = _pack_exact(data, counts, route_bufs["lst"], packed_x)
    validation_mismatches = int(mismatch.item())
    first = timed_fn().clone()
    second = timed_fn().clone()
    torch.cuda.synchronize()
    repeat_exact = bool(torch.equal(first, second))

    mapping = {
        "bs": BS,
        "seed": SEED,
        "counts": counts,
        "routes": sum(counts),
        "active_experts": sum(v > 0 for v in counts),
        "chunks": chunks,
        "total_chunks": total_chunks,
        "padded_rows": padded_rows,
        "grid_ctas": grid,
        "global_bytes": 2_490_368 * total_chunks,
        "shared_read_bytes": 96 * (1 << 20) * total_chunks,
        "local_mbarrier_handoffs": 2 * grid,
        "cooperative_grid_handoffs": 1,
    }
    correctness_gate = (
        pack_ok
        and validation_mismatches == 0
        and repeat_exact
        and resources["local_bytes"] == 0
        and occupancy == 1
        and resources["cooperative_capacity_ctas"] >= grid
        and resources["static_shared_bytes"] + DYNAMIC_SMEM_BYTES <= 131_080
    )
    result = {
        "experiment": "H25 persistent full-X Stage A",
        "script_sha256": script_hash,
        "mapping": mapping,
        "resources": resources,
        "validation": {
            "pack_byte_exact": pack_ok,
            "bulk_load_mismatches": validation_mismatches,
            "checksum_repeat_exact": repeat_exact,
        },
        "correctness_resource_gate": correctness_gate,
        "budget": {
            "incumbent_h24_seed505_us": INCUMBENT_US,
            "affected_load_required_speedup": 1.02 ** (6.0 / 4.0),
            "complete_bs32_ceiling_us": INCUMBENT_US / (1.02 ** (6.0 / 4.0)),
            "reserved_omitted_us": 111.960,
            "stage_ceiling_us": STAGE_CEILING_US,
            "stage_ratio_ceiling": STAGE_RATIO_CEILING,
        },
    }
    output = ROOT / "h100_out" / "moe_h25_persistent_x_floor.json"
    output.parent.mkdir(exist_ok=True)
    if not correctness_gate:
        output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
        print(json.dumps(result, indent=2, sort_keys=True), flush=True)
        raise SystemExit("H25 correctness/resource/capacity gate failed")

    full_bufs = base._alloc(BS, "cuda", base.N_LOCAL * 2)
    incumbent_spec = state["plans"][base._bucket(BS)]["m"]

    def incumbent_fn():
        base._launch_route(state, inp, full_bufs)
        base._launch_merged(state, incumbent_spec, inp, full_bufs)
        base._launch_fin(state, inp, full_bufs)
        return full_bufs["out"]

    timer = Timer(REPS)
    stage_us, incumbent_us, _ = timer.paired(timed_fn, incumbent_fn)
    stage_ratio = stage_us / incumbent_us
    calibration_ok = (
        INCUMBENT_US * (1.0 - INCUMBENT_TOL)
        <= incumbent_us
        <= INCUMBENT_US * (1.0 + INCUMBENT_TOL)
    )
    performance_gate = (
        calibration_ok
        and stage_us <= STAGE_CEILING_US
        and stage_ratio <= STAGE_RATIO_CEILING
    )
    result["timing"] = {
        "method": f"bench.Timer({REPS}), alternating candidate/incumbent, cold L2",
        "stage_us": stage_us,
        "incumbent_us": incumbent_us,
        "stage_over_incumbent": stage_ratio,
        "calibration_ok": calibration_ok,
        "stage_ceiling_us": STAGE_CEILING_US,
        "ratio_ceiling": STAGE_RATIO_CEILING,
    }
    result["performance_gate"] = performance_gate
    output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, indent=2, sort_keys=True), flush=True)
    if not performance_gate:
        raise SystemExit("H25 Stage A gate failed; stop without Stage B or topology sweep")


if __name__ == "__main__":
    main()
