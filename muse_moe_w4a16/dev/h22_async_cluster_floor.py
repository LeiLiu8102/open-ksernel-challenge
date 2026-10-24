"""H22: fixed async cluster producer/handoff floor for MoE GEMM1.

This is deliberately not a GEMM candidate.  It preserves H19's exact seed-505
route/item mapping and four-rank multicast traffic, but replaces every hot-loop
``barrier.cluster`` rendezvous with a two-stage asynchronous mbarrier protocol.
The result answers one question only: can that distinct protocol move and hand
off the required packed-weight bytes inside the complete-GEMM1 budget?

Run only after the H22 preregistration lands in EXPERIMENTS.md:

    OKC_H100_IDENTITY=/Users/cokeice/.ssh/nebius_personal \
      OKC_WS=moe-h22-async-cluster tools/h100/run.sh --lock \
      python muse_moe_w4a16/dev/h22_async_cluster_floor.py
"""

import json
from pathlib import Path
import sys

import torch
from cuda.bindings import driver as cu
from cuda.core import Device, LaunchConfig, Program, ProgramOptions, Stream, launch


HERE = Path(__file__).resolve().parent
PROBLEM = HERE.parent
ROOT = PROBLEM.parent
sys.path.insert(0, str(PROBLEM))
sys.path.insert(0, str(ROOT / "tools" / "h100"))
import reference  # noqa: E402
from bench import Timer  # noqa: E402


BS = 256
SEED = 505
BLOCK = 128
WARPS = BLOCK // 32
CLUSTER_CTA = 4
CLUSTERS = 66
CTAS = CLUSTERS * CLUSTER_CTA
EXPERTS = 32
NTILES = 512
TILES_PER_ITEM = 4
CHUNK = 16
SUPERGROUPS = 8
SLICE_BYTES = 4096
STAGE_BYTES = TILES_PER_ITEM * SLICE_BYTES
STAGES = 2
X_RESERVATION_BYTES = 3 * (16 * 1040) + 16 * 4
DYNAMIC_SMEM_BYTES = X_RESERVATION_BYTES + STAGES * STAGE_BYTES
SOURCE_BYTES = EXPERTS * NTILES * 64 * 32 * 16
CEILING_US = 170.0
E04_US = 338.14
REQUIRED_PROBLEM_SPEEDUP = 1.02
COMPLETE_G1_CEILING_US = 238.0 - (E04_US - E04_US / (REQUIRED_PROBLEM_SPEEDUP**6))

EXPECTED_COUNTS = (
    15, 14, 1, 5, 2, 11, 30, 88,
    2, 13, 4, 20, 1, 1, 0, 58,
    0, 5, 2, 25, 1, 0, 0, 4,
    10, 20, 8, 22, 0, 11, 0, 4,
)


CUDA_SRC = r"""
typedef unsigned char u8;
typedef unsigned int u32;
typedef unsigned long long u64;
struct alignas(16) U4 { u32 x, y, z, w; };

extern __shared__ __align__(128) u8 dynamic_smem[];

__device__ __forceinline__ u32 smem_u32(const void* p) {
  u32 a;
  asm("{ .reg .u64 t; cvta.to.shared.u64 t, %1; cvt.u32.u64 %0, t; }"
      : "=r"(a) : "l"(p));
  return a;
}
__device__ __forceinline__ u32 cluster_rank() {
  u32 rank;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(rank));
  return rank;
}
__device__ __forceinline__ void cluster_sync() {
  asm volatile(
      "barrier.cluster.arrive.release.aligned;\n"
      "barrier.cluster.wait.acquire.aligned;"
      ::: "memory");
}
__device__ __forceinline__ u32 map_shared(u32 local, u32 rank) {
  u32 remote;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;"
               : "=r"(remote) : "r"(local), "r"(rank));
  return remote;
}
__device__ __forceinline__ void mbar_wait(u32 bar, int phase) {
  asm volatile(
      "{ .reg .pred done; H22_WAIT: "
      "mbarrier.try_wait.parity.shared::cta.b64 done, [%0], %1; "
      "@!done bra H22_WAIT; }"
      :: "r"(bar), "r"(phase) : "memory");
}
__device__ __forceinline__ void remote_expect(u32 remote_bar, int bytes) {
  asm volatile(
      "mbarrier.arrive.expect_tx.release.cluster.shared::cluster.b64 "
      "_, [%0], %1;"
      :: "r"(remote_bar), "r"(bytes) : "memory");
}
__device__ __forceinline__ void remote_arrive(u32 remote_bar) {
  asm volatile(
      "mbarrier.arrive.release.cluster.shared::cluster.b64 _, [%0];"
      :: "r"(remote_bar) : "memory");
}
__device__ __forceinline__ void multicast4k(
    u32 dst, const void* src, u32 full_bar) {
  const unsigned short mask = 0xf;
  asm volatile(
      "cp.async.bulk.shared::cluster.global."
      "mbarrier::complete_tx::bytes.multicast::cluster "
      "[%0], [%1], %2, [%3], %4;"
      :: "r"(dst), "l"(src), "r"(4096), "r"(full_bar), "h"(mask)
      : "memory");
}
__device__ __forceinline__ U4 lds128(const void* p) {
  const u32 a = smem_u32(p);
  U4 value;
  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(value.x), "=r"(value.y), "=r"(value.z), "=r"(value.w)
               : "r"(a));
  return value;
}

__device__ __forceinline__ void issue_stage(
    u8* weight_ring, const U4* source, int expert, int tile0, int supergroup,
    int slot, u32 full_bar) {
#pragma unroll
  for (u32 target = 0; target < 4; ++target)
    remote_expect(map_shared(full_bar, target), 16384);
#pragma unroll
  for (int tile = 0; tile < 4; ++tile) {
    const size_t wi = (size_t)expert * 512 + tile0 + tile;
    const U4* src = source + wi * (64 * 32) + supergroup * (8 * 32);
    multicast4k(
        smem_u32(weight_ring + slot * 16384 + tile * 4096), src, full_bar);
  }
}

template <bool VALIDATE>
__device__ __forceinline__ void run_h22(
    const int* __restrict__ counts, const U4* __restrict__ source,
    u64* __restrict__ checksums, u32* __restrict__ mismatch) {
  __shared__ __align__(8) u64 full[2];
  __shared__ __align__(8) u64 recycle[2];
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int rank = (int)cluster_rank();
  u8* weight_ring = dynamic_smem + 49984;
  const u32 full_bar[2] = {smem_u32(&full[0]), smem_u32(&full[1])};
  const u32 recycle_bar[2] = {smem_u32(&recycle[0]), smem_u32(&recycle[1])};
  int full_phase[2] = {0, 0};
  int recycle_phase[2] = {0, 0};
  u32 fold = 0;
  u32 errors = 0;
  int loops = 0;

  if (tid == 0) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(full_bar[0]));
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(full_bar[1]));
    if (rank == 0) {
      asm volatile("mbarrier.init.shared::cta.b64 [%0], 4;" :: "r"(recycle_bar[0]));
      asm volatile("mbarrier.init.shared::cta.b64 [%0], 4;" :: "r"(recycle_bar[1]));
    }
  }
  __syncthreads();
  cluster_sync();

  const int count = counts[lane];
  const int chunks = (count + 15) / 16;
  const int groups = (chunks + 3) / 4;
  const int items = groups * 128;
  int prefix = items;
#pragma unroll
  for (int offset = 1; offset < 32; offset <<= 1) {
    const int value = __shfl_up_sync(0xffffffffu, prefix, offset);
    if (lane >= offset) prefix += value;
  }
  const int total = __shfl_sync(0xffffffffu, prefix, 31);
  const int cluster = blockIdx.x >> 2;
  const int clusters = gridDim.x >> 2;

  for (int item = cluster; item < total; item += clusters) {
    const int expert = __popc(__ballot_sync(0xffffffffu, prefix <= item));
    const int local = item - __shfl_sync(
        0xffffffffu, prefix - items, expert);
    const int groups_for_expert = __shfl_sync(0xffffffffu, groups, expert);
    const int tile_group = local / groups_for_expert;
    const int tile0 = tile_group * 4;

    // Prime both slots.  Rank zero remotely arms all four local full barriers;
    // consumers never execute a cluster-wide rendezvous in this item loop.
    if (rank == 0 && tid == 0) {
      issue_stage(weight_ring, source, expert, tile0, 0, 0, full_bar[0]);
      issue_stage(weight_ring, source, expert, tile0, 1, 1, full_bar[1]);
    }

#pragma unroll
    for (int supergroup = 0; supergroup < 8; ++supergroup) {
      const int slot = supergroup & 1;
      mbar_wait(full_bar[slot], full_phase[slot]);
      full_phase[slot] ^= 1;
      __syncthreads();

#pragma unroll
      for (int q = tid; q < 1024; q += 128) {
        const U4 got = lds128(weight_ring + slot * 16384 + q * 16);
        fold = (fold * 1664525u) ^ got.x ^ got.y ^ got.z ^ got.w;
        if (VALIDATE) {
          const int tile = q >> 8;
          const int within = q & 255;
          const size_t wi = (size_t)expert * 512 + tile0 + tile;
          const U4 want = source[wi * (64 * 32) + supergroup * (8 * 32) + within];
          errors += got.x != want.x;
          errors += got.y != want.y;
          errors += got.z != want.z;
          errors += got.w != want.w;
        }
      }
      __syncthreads();

      // Each consumer releases its local read of this slot to the leader's
      // four-arrival recycle barrier.  Only the leader waits before overwrite.
      if (tid == 0)
        remote_arrive(map_shared(recycle_bar[slot], 0));
      __syncthreads();

      if (supergroup + 2 < 8 && rank == 0 && tid == 0) {
        mbar_wait(recycle_bar[slot], recycle_phase[slot]);
        recycle_phase[slot] ^= 1;
        issue_stage(weight_ring, source, expert, tile0, supergroup + 2,
                    slot, full_bar[slot]);
      }
    }

    // Complete the final use of both slots before the next item changes source
    // coordinates.  This is asynchronous per-slot handoff, not cluster sync.
    if (rank == 0 && tid == 0) {
#pragma unroll
      for (int slot = 0; slot < 2; ++slot) {
        mbar_wait(recycle_bar[slot], recycle_phase[slot]);
        recycle_phase[slot] ^= 1;
      }
    }
    __syncthreads();
    ++loops;
  }

#pragma unroll
  for (int delta = 16; delta; delta >>= 1)
    fold ^= __shfl_xor_sync(0xffffffffu, fold, delta);
  if (lane == 0)
    checksums[(size_t)blockIdx.x * 4 + warp] =
        ((u64)(u32)loops << 32) | fold;
  if (VALIDATE && errors) atomicAdd(mismatch, errors);

  cluster_sync();
  if (tid == 0) {
    asm volatile("mbarrier.inval.shared::cta.b64 [%0];" :: "r"(full_bar[0]));
    asm volatile("mbarrier.inval.shared::cta.b64 [%0];" :: "r"(full_bar[1]));
    if (rank == 0) {
      asm volatile("mbarrier.inval.shared::cta.b64 [%0];" :: "r"(recycle_bar[0]));
      asm volatile("mbarrier.inval.shared::cta.b64 [%0];" :: "r"(recycle_bar[1]));
    }
  }
}

extern "C" __global__ void __launch_bounds__(128) __cluster_dims__(4, 1, 1)
h22_validate(const int* counts, const U4* source, u64* checksums, u32* mismatch) {
  run_h22<true>(counts, source, checksums, mismatch);
}
extern "C" __global__ void __launch_bounds__(128) __cluster_dims__(4, 1, 1)
h22_timed(const int* counts, const U4* source, u64* checksums, u32* mismatch) {
  run_h22<false>(counts, source, checksums, mismatch);
}
extern "C" __global__ void __launch_bounds__(128) __cluster_dims__(4, 1, 1)
h22_empty(u64* checksums) {
  if (threadIdx.x == 0) checksums[(size_t)blockIdx.x * 4] ^= 0ull;
}
"""


def _check(result, label):
    err = result[0] if isinstance(result, tuple) else result
    if err != cu.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"{label}: {err}")


def _stream():
    return Stream.from_handle(torch.cuda.current_stream().cuda_stream)


def _kernel_attributes(kernel):
    attrs = kernel.attributes
    return {
        "num_regs": int(attrs.num_regs),
        "local_size_bytes": int(attrs.local_size_bytes),
        "static_shared_size_bytes": int(attrs.shared_size_bytes),
        "max_dynamic_shared_size_bytes": int(attrs.max_dynamic_shared_size_bytes),
    }


def main():
    props = torch.cuda.get_device_properties(0)
    if props.multi_processor_count != 132:
        raise RuntimeError(
            f"H22 fixed topology requires the 132-SM local H100; got "
            f"{props.multi_processor_count} SMs"
        )

    data = reference.generate_input(BS, "ep8", seed=SEED)
    ids = data["topk_ids"].long()
    local_ids = ids[(ids >= 0) & (ids < EXPERTS)]
    counts64 = torch.bincount(local_ids, minlength=EXPERTS)
    host_counts = tuple(int(value) for value in counts64.cpu().tolist())
    if host_counts != EXPECTED_COUNTS:
        raise RuntimeError(f"seed-{SEED} route drift: {host_counts} != {EXPECTED_COUNTS}")
    counts = counts64.to(torch.int32).contiguous()

    chunks = tuple((count + CHUNK - 1) // CHUNK for count in host_counts)
    groups = tuple((chunk + CLUSTER_CTA - 1) // CLUSTER_CTA for chunk in chunks)
    real_chunks = sum(chunks)
    cluster_groups = sum(groups)
    incumbent_items = real_chunks * (NTILES // TILES_PER_ITEM)
    cluster_items = cluster_groups * (NTILES // TILES_PER_ITEM)
    scheduled_cta_items = CLUSTER_CTA * cluster_items
    source_bytes_launch = cluster_items * SUPERGROUPS * STAGE_BYTES
    delivered_bytes_launch = CLUSTER_CTA * source_bytes_launch
    expected_loops_by_cluster = tuple(
        (cluster_items - cluster + CLUSTERS - 1) // CLUSTERS
        if cluster < cluster_items else 0
        for cluster in range(CLUSTERS)
    )
    expected_loops_by_cta = tuple(
        expected_loops_by_cluster[block // CLUSTER_CTA] for block in range(CTAS)
    )

    fixed_mapping = {
        "bs": BS,
        "seed": SEED,
        "counts": list(host_counts),
        "routes": sum(host_counts),
        "active_experts": sum(count > 0 for count in host_counts),
        "max_expert_count": max(host_counts),
        "real_16_token_chunks": real_chunks,
        "four_chunk_groups": cluster_groups,
        "incumbent_items": incumbent_items,
        "cluster_items": cluster_items,
        "scheduled_cta_items": scheduled_cta_items,
        "padding_factor": scheduled_cta_items / incumbent_items,
    }
    geometry = {
        "clusters": CLUSTERS,
        "ctas": CTAS,
        "cluster_ctas": CLUSTER_CTA,
        "threads_per_cta": BLOCK,
        "supergroups_per_item": SUPERGROUPS,
        "ring_stages": STAGES,
        "activation_reservation_bytes": X_RESERVATION_BYTES,
        "weight_stage_bytes": STAGE_BYTES,
        "dynamic_smem_bytes": DYNAMIC_SMEM_BYTES,
        "source_allocation_bytes": SOURCE_BYTES,
        "source_bytes_launch": source_bytes_launch,
        "delivered_bytes_launch": delivered_bytes_launch,
        "loops_per_cluster_min": min(expected_loops_by_cluster),
        "loops_per_cluster_max": max(expected_loops_by_cluster),
    }
    if source_bytes_launch != 432 * (1 << 20):
        raise RuntimeError(f"source-byte contract drift: {source_bytes_launch}")
    if delivered_bytes_launch != 1728 * (1 << 20):
        raise RuntimeError(f"delivery-byte contract drift: {delivered_bytes_launch}")

    print("FIXED_MAPPING " + json.dumps(fixed_mapping, sort_keys=True), flush=True)
    print("FIXED_GEOMETRY " + json.dumps(geometry, sort_keys=True), flush=True)

    device = Device()
    device.set_current()
    program = Program(
        CUDA_SRC,
        code_type="c++",
        options=ProgramOptions(std="c++17", arch="sm_90a"),
    )
    module = program.compile("cubin")
    validate_kernel = module.get_kernel("h22_validate")
    timed_kernel = module.get_kernel("h22_timed")
    empty_kernel = module.get_kernel("h22_empty")
    for kernel in (validate_kernel, timed_kernel):
        _check(
            cu.cuKernelSetAttribute(
                cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                DYNAMIC_SMEM_BYTES,
                cu.CUkernel(int(kernel.handle)),
                cu.CUdevice(device.device_id),
            ),
            "cuKernelSetAttribute(MAX_DYNAMIC_SHARED_SIZE_BYTES)",
        )

    config = LaunchConfig(
        grid=CLUSTERS,
        cluster=CLUSTER_CTA,
        block=BLOCK,
        shmem_size=DYNAMIC_SMEM_BYTES,
    )
    empty_config = LaunchConfig(grid=CLUSTERS, cluster=CLUSTER_CTA, block=BLOCK)

    generator = torch.Generator(device="cuda").manual_seed(220505)
    source = torch.empty(SOURCE_BYTES, dtype=torch.uint8, device="cuda")
    source.random_(0, 256, generator=generator)
    checksums = torch.zeros(CTAS * WARPS, dtype=torch.int64, device="cuda")
    mismatch = torch.zeros(1, dtype=torch.int32, device="cuda")

    def validate_fn():
        launch(
            _stream(), config, validate_kernel,
            counts.data_ptr(), source.data_ptr(), checksums.data_ptr(),
            mismatch.data_ptr(),
        )
        return checksums

    def timed_fn():
        launch(
            _stream(), config, timed_kernel,
            counts.data_ptr(), source.data_ptr(), checksums.data_ptr(),
            mismatch.data_ptr(),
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
    # The loop count occupies bits 32..63 and is far below the signed bit, so
    # ordinary int64 host values make this extraction portable across PyTorch
    # releases that do and do not expose torch.uint64.
    words = second.cpu().tolist()
    actual_loops = [int(value) >> 32 for value in words]
    schedule_exact = all(
        actual_loops[block * WARPS + warp] == expected_loops_by_cta[block]
        for block in range(CTAS)
        for warp in range(WARPS)
    )
    actual_scheduled_cta_items = sum(
        actual_loops[block * WARPS] for block in range(CTAS)
    )

    attrs = _kernel_attributes(timed_kernel)
    block_occupancy = int(
        timed_kernel.occupancy.max_active_blocks_per_multiprocessor(
            BLOCK, DYNAMIC_SMEM_BYTES
        )
    )
    try:
        active_clusters = int(
            timed_kernel.occupancy.max_active_clusters(config, stream=_stream())
        )
        cluster_occupancy_error = None
    except Exception as exc:  # driver/API absence is a hard reportable gate
        active_clusters = None
        cluster_occupancy_error = repr(exc)

    correctness_gate = (
        validation_mismatches == 0
        and repeat_exact
        and schedule_exact
        and actual_scheduled_cta_items == scheduled_cta_items
        and attrs["local_size_bytes"] == 0
        and block_occupancy >= 2
        and active_clusters is not None
        and active_clusters >= CLUSTERS
    )
    result = {
        "experiment": "H22 async cluster producer/handoff floor",
        "fixed_mapping": fixed_mapping,
        "geometry": geometry,
        "validation": {
            "byte_exact_mismatched_u32_words": validation_mismatches,
            "repeat_exact": repeat_exact,
            "schedule_exact": schedule_exact,
            "actual_scheduled_cta_items": actual_scheduled_cta_items,
            "expected_scheduled_cta_items": scheduled_cta_items,
        },
        "kernel_attributes": attrs,
        "block_occupancy_per_sm": block_occupancy,
        "cluster_aware_active_clusters": active_clusters,
        "cluster_occupancy_error": cluster_occupancy_error,
        "correctness_gate": correctness_gate,
        "score_math": {
            "e04_h100_us": E04_US,
            "one_of_six_required_problem_speedup": REQUIRED_PROBLEM_SPEEDUP,
            "full_call_ceiling_us": E04_US / (REQUIRED_PROBLEM_SPEEDUP**6),
            "required_full_call_savings_us": E04_US - E04_US / (REQUIRED_PROBLEM_SPEEDUP**6),
            "b214_gemm1_us": 238.0,
            "complete_gemm1_ceiling_us": COMPLETE_G1_CEILING_US,
            "producer_handoff_ceiling_us": CEILING_US,
            "remaining_complete_gemm1_budget_us": COMPLETE_G1_CEILING_US - CEILING_US,
        },
    }

    output_dir = ROOT / "h100_out"
    output_dir.mkdir(exist_ok=True)
    output_path = output_dir / "moe_h22_async_cluster_floor.json"
    if not correctness_gate:
        output_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
        print(json.dumps(result, indent=2, sort_keys=True), flush=True)
        raise SystemExit("H22 validation/repeat/resource gate failed")

    timer = Timer(64)
    candidate_us, empty_us, _ = timer.paired(timed_fn, empty_fn)
    result["timing"] = {
        "method": "bench.Timer(64), alternating candidate/empty, cold L2",
        "producer_handoff_us": candidate_us,
        "empty_cluster_launch_us": empty_us,
        "ceiling_us": CEILING_US,
        "source_tb_per_s": source_bytes_launch / candidate_us / 1.0e6,
        "delivered_tb_per_s": delivered_bytes_launch / candidate_us / 1.0e6,
    }
    result["performance_gate"] = candidate_us <= CEILING_US
    output_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, indent=2, sort_keys=True), flush=True)
    if not result["performance_gate"]:
        raise SystemExit(
            f"H22 producer/handoff {candidate_us:.3f} us exceeds "
            f"{CEILING_US:.3f} us ceiling"
        )


if __name__ == "__main__":
    main()
