"""H24: fixed output-row-cluster TMA producer/handoff floor for pooler M=32."""

import json
import os
import statistics
import sys

import numpy as np
import torch
from cuda.bindings import driver as cu
from cuda.core import Device, LaunchConfig, Program, ProgramOptions, Stream, launch
from cuda.core.utils import StridedMemoryView

sys.path.insert(0, "tools/h100")
from bench import Timer


M = 32
K = 8192
CLUSTERS = 64
CLUSTER_CTA = 2
THREADS = 256
WARPS = 8
K_PER_WARP = K // WARPS
K_TILE = 128
ITERS = K_PER_WARP // K_TILE
TILE_BYTES = M * K_TILE * 2
STAGE_BYTES = WARPS * TILE_BYTES
STAGES = 2
SMEM_BYTES = STAGES * STAGE_BYTES
TX_BYTES = STAGE_BYTES
CEILING_US = 12.0


SRC = r"""
typedef unsigned short u16;
typedef unsigned int u32;
typedef unsigned long long u64;
struct alignas(16) U4 { u32 x, y, z, w; };
struct alignas(64) TensorMap { u64 opaque[16]; };

extern __shared__ __align__(128) unsigned char smem[];

__device__ __forceinline__ u32 smem_u32(const void* p) {
  u32 a;
  asm("{ .reg .u64 t; cvta.to.shared.u64 t, %1; cvt.u32.u64 %0, t; }"
      : "=r"(a) : "l"(p));
  return a;
}
__device__ __forceinline__ u32 cluster_rank() {
  u32 r;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
  return r;
}
__device__ __forceinline__ void cluster_sync() {
  asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;"
               ::: "memory");
}
__device__ __forceinline__ void mbar_wait(u32 bar, int phase) {
  asm volatile(
      "{ .reg .pred done; H24_WAIT: mbarrier.try_wait.parity.shared::cta.b64 "
      "done, [%0], %1; @!done bra H24_WAIT; }"
      :: "r"(bar), "r"(phase) : "memory");
}
__device__ __forceinline__ void tma_multicast_2d(
    u32 dst, const TensorMap* map, int k0, u32 bar) {
  const unsigned short mask = 0x3;
  const int m0 = 0;
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cluster.global.tile."
      "mbarrier::complete_tx::bytes.multicast::cluster "
      "[%0], [%1, {%2, %3}], [%4], %5;"
      :: "r"(dst), "l"(map), "r"(k0), "r"(m0), "r"(bar), "h"(mask)
      : "memory");
}
__device__ __forceinline__ U4 lds128(const void* p) {
  const u32 a = smem_u32(p);
  U4 r;
  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "r"(a));
  return r;
}

template <bool VALIDATE>
__device__ __forceinline__ void run_h24(
    const TensorMap* map, const u16* x, u32* checksums, u32* mismatch) {
  __shared__ __align__(8) u64 barriers[2];
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int rank = (int)cluster_rank();
  const u32 b0 = smem_u32(&barriers[0]);
  const u32 b1 = smem_u32(&barriers[1]);
  int phase[2] = {0, 0};
  u32 fold = 0;
  u32 errors = 0;

  if (tid < 2)
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::
                 "r"(tid == 0 ? b0 : b1));
  __syncthreads();
  cluster_sync();

  // Arm both local ring barriers before the cluster leader publishes either stage.
  if (tid < 2)
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::
                 "r"(tid == 0 ? b0 : b1), "r"(STAGE_BYTES));
  __syncthreads();
  cluster_sync();
  if (rank == 0 && tid == 0) {
#pragma unroll
    for (int kw = 0; kw < WARPS; ++kw) {
      tma_multicast_2d(smem_u32(smem + kw * TILE_BYTES), map,
                       kw * K_PER_WARP, b0);
      tma_multicast_2d(smem_u32(smem + STAGE_BYTES + kw * TILE_BYTES), map,
                       kw * K_PER_WARP + K_TILE, b1);
    }
  }

#pragma unroll
  for (int it = 0; it < ITERS; ++it) {
    const int slot = it & 1;
    const u32 bar = slot ? b1 : b0;
    mbar_wait(bar, phase[slot]);
    phase[slot] ^= 1;

    const unsigned char* tile = smem + slot * STAGE_BYTES + warp * TILE_BYTES;
#pragma unroll
    for (int q = lane; q < TILE_BYTES / 16; q += 32) {
      const U4 v = lds128(tile + q * 16);
      fold ^= v.x ^ v.y ^ v.z ^ v.w;
      if (VALIDATE) {
        const u16* got = (const u16*)&v;
        const int elem0 = q * 8;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          const int elem = elem0 + e;
          const int tok = elem / K_TILE;
          const int dk = elem - tok * K_TILE;
          const int k = warp * K_PER_WARP + it * K_TILE + dk;
          errors += got[e] != x[(size_t)tok * K + k];
        }
      }
    }

    // Both row CTAs must release the slot before rank 0 can multicast into it again.
    cluster_sync();
    if (it + 2 < ITERS) {
      if (tid == 0)
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::
                     "r"(bar), "r"(STAGE_BYTES));
      __syncthreads();
      cluster_sync();
      if (rank == 0 && tid == 0) {
#pragma unroll
        for (int kw = 0; kw < WARPS; ++kw)
          tma_multicast_2d(smem_u32(smem + slot * STAGE_BYTES + kw * TILE_BYTES),
                           map, kw * K_PER_WARP + (it + 2) * K_TILE, bar);
      }
    }
  }

#pragma unroll
  for (int delta = 16; delta; delta >>= 1)
    fold ^= __shfl_xor_sync(0xffffffffu, fold, delta);
  if (lane == 0) checksums[(size_t)blockIdx.x * WARPS + warp] = fold;
  if (VALIDATE && errors) atomicAdd(mismatch, errors);
  cluster_sync();
  if (tid < 2)
    asm volatile("mbarrier.inval.shared::cta.b64 [%0];" ::
                 "r"(tid == 0 ? b0 : b1));
}

extern "C" __global__ void h24_validate(
    const __grid_constant__ TensorMap map, const u16* x,
    u32* checksums, u32* mismatch) {
  run_h24<true>(&map, x, checksums, mismatch);
}
extern "C" __global__ void h24_timed(
    const __grid_constant__ TensorMap map, const u16* x,
    u32* checksums, u32* mismatch) {
  run_h24<false>(&map, x, checksums, mismatch);
}
extern "C" __global__ void h24_empty(u32* checksums) {
  if (threadIdx.x == 0) checksums[blockIdx.x * WARPS] ^= 0u;
}
""".replace("WARPS", str(WARPS)).replace("ITERS", str(ITERS)).replace(
    "K_PER_WARP", str(K_PER_WARP)
).replace("K_TILE", str(K_TILE)).replace("TILE_BYTES", str(TILE_BYTES)).replace(
    "STAGE_BYTES", str(STAGE_BYTES)
).replace(" K ", f" {K} ")


def _check(result, label):
    err = result[0] if isinstance(result, tuple) else result
    if err != cu.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"{label}: {err}")


device = Device()
device.set_current()
program = Program(
    SRC,
    code_type="c++",
    options=ProgramOptions(std="c++17", arch="sm_90a"),
)
module = program.compile("cubin")
validate_kernel = module.get_kernel("h24_validate")
timed_kernel = module.get_kernel("h24_timed")
empty_kernel = module.get_kernel("h24_empty")

for kernel in (validate_kernel, timed_kernel):
    _check(
        cu.cuKernelSetAttribute(
            cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
            SMEM_BYTES,
            cu.CUkernel(int(kernel.handle)),
            cu.CUdevice(device.device_id),
        ),
        "cuKernelSetAttribute(MAX_DYNAMIC_SHARED_SIZE_BYTES)",
    )

config = LaunchConfig(
    grid=CLUSTERS,
    cluster=CLUSTER_CTA,
    block=THREADS,
    shmem_size=SMEM_BYTES,
)
empty_config = LaunchConfig(grid=CLUSTERS, cluster=CLUSTER_CTA, block=THREADS)

gen = torch.Generator(device="cuda").manual_seed(2401)
x = torch.randn((M, K), generator=gen, device="cuda").to(torch.bfloat16).contiguous()
checksums = torch.zeros(CLUSTERS * CLUSTER_CTA * WARPS, dtype=torch.int32, device="cuda")
mismatch = torch.zeros(1, dtype=torch.int32, device="cuda")
stream_ptr = torch.cuda.current_stream().cuda_stream
tensor_map = StridedMemoryView.from_any_interface(x, stream_ptr=-1).as_tensor_map(
    box_dim=(M, K_TILE)
)


def _stream():
    return Stream.from_handle(torch.cuda.current_stream().cuda_stream)


def validate_fn():
    launch(
        _stream(), config, validate_kernel, tensor_map,
        x.data_ptr(), checksums.data_ptr(), mismatch.data_ptr(),
    )
    return checksums


def timed_fn():
    launch(
        _stream(), config, timed_kernel, tensor_map,
        x.data_ptr(), checksums.data_ptr(), mismatch.data_ptr(),
    )
    return checksums


def empty_fn():
    launch(_stream(), empty_config, empty_kernel, checksums.data_ptr())
    return checksums


mismatch.zero_()
validate_fn()
torch.cuda.synchronize()
validation_mismatches = int(mismatch.item())
first = timed_fn().clone()
second = timed_fn().clone()
torch.cuda.synchronize()
repeat_exact = bool(torch.equal(first, second))
nonzero_warps = int((second != 0).sum())

attrs = {
    "num_regs": timed_kernel.attributes.num_regs,
    "local_size_bytes": timed_kernel.attributes.local_size_bytes,
    "shared_size_bytes": timed_kernel.attributes.shared_size_bytes,
    "max_dynamic_shared_size_bytes": timed_kernel.attributes.max_dynamic_shared_size_bytes,
}
block_occupancy = timed_kernel.occupancy.max_active_blocks_per_multiprocessor(
    THREADS, SMEM_BYTES
)
try:
    active_clusters = timed_kernel.occupancy.max_active_clusters(
        config, stream=_stream()
    )
    cluster_occupancy_error = None
except Exception as exc:  # driver support is reported rather than guessed
    active_clusters = None
    cluster_occupancy_error = repr(exc)

correctness_gate = (
    validation_mismatches == 0
    and repeat_exact
    and nonzero_warps == checksums.numel()
    and attrs["local_size_bytes"] == 0
)

result = {
    "geometry": {
        "clusters": CLUSTERS,
        "ctas": CLUSTERS * CLUSTER_CTA,
        "cluster_ctas": CLUSTER_CTA,
        "threads_per_cta": THREADS,
        "warps_per_cta": WARPS,
        "iterations": ITERS,
        "k_per_tile": K_TILE,
        "tile_bytes": TILE_BYTES,
        "ring_stages": STAGES,
        "dynamic_smem_bytes": SMEM_BYTES,
        "source_bytes_per_cluster": ITERS * STAGE_BYTES,
        "source_bytes_launch": CLUSTERS * ITERS * STAGE_BYTES,
        "delivered_bytes_launch": CLUSTER_CTA * CLUSTERS * ITERS * STAGE_BYTES,
    },
    "validation_mismatches": validation_mismatches,
    "repeat_exact": repeat_exact,
    "nonzero_checksum_warps": nonzero_warps,
    "checksum_warps": checksums.numel(),
    "kernel_attributes": attrs,
    "block_occupancy_per_sm": block_occupancy,
    "cluster_aware_active_clusters": active_clusters,
    "cluster_occupancy_error": cluster_occupancy_error,
    "correctness_gate": correctness_gate,
}

os.makedirs("h100_out", exist_ok=True)
if not correctness_gate:
    with open("h100_out/bf16_h24_tma_row_cluster.json", "w") as f:
        json.dump(result, f, indent=2, sort_keys=True)
    print(json.dumps(result, indent=2, sort_keys=True), flush=True)
    raise SystemExit("H24 validation/repeat/resource gate failed")

timer = Timer(64)
candidate_us, empty_us, _ = timer.paired(timed_fn, empty_fn)
result["timing"] = {
    "method": "bench.Timer(64), alternating candidate/empty, cold L2",
    "producer_handoff_us": candidate_us,
    "empty_cluster_launch_us": empty_us,
    "ceiling_us": CEILING_US,
}
result["performance_gate"] = candidate_us <= CEILING_US

print(json.dumps(result, indent=2, sort_keys=True), flush=True)
with open("h100_out/bf16_h24_tma_row_cluster.json", "w") as f:
    json.dump(result, f, indent=2, sort_keys=True)
if not result["performance_gate"]:
    raise SystemExit(
        f"H24 producer/handoff {candidate_us:.3f} us exceeds {CEILING_US:.3f} us ceiling"
    )
