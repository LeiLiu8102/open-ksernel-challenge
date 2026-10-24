"""H20: synchronization-only lower bound for H19's exact cluster cadence.

One fixed kernel preserves H19's real-route item mapping, launch resources, and
16 cluster rendezvous per item.  It deliberately removes every data-movement and
math stage so the result is an optimistic lower bound, not a candidate.
"""

import os
import statistics
import sys

import numpy as np
import torch


HERE = os.path.dirname(os.path.abspath(__file__))
PROBLEM = os.path.dirname(HERE)
sys.path.insert(0, PROBLEM)
import reference  # noqa: E402


BS = 256
SEED = 505
BLOCK = 128
CLUSTER = 4
CTAS_PER_SM = 3
NTILES = 512
TILES_PER_CTA = 4
CHUNK = 16
SUPERGROUPS = 8
H19_SMEM = 3 * (16 * 1040) + 16 * 4 + 16 * 1024
H19_US = 1738.160
TARGET_US = 200.0


CUDA_SRC = r"""
__device__ __forceinline__ unsigned h20_cluster_rank() {
  unsigned rank;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(rank));
  return rank;
}

__device__ __forceinline__ void h20_cluster_sync() {
  asm volatile(
      "barrier.cluster.arrive.release.aligned;\n"
      "barrier.cluster.wait.acquire.aligned;"
      ::: "memory");
}

extern "C" __global__ void __launch_bounds__(128) __cluster_dims__(4, 1, 1)
h20_cluster_cadence(const int* __restrict__ counts,
                    unsigned long long* __restrict__ sink) {
  extern __shared__ volatile unsigned char dynamic_smem[];
  __shared__ volatile unsigned long long static_barrier_footprint;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const unsigned rank = h20_cluster_rank();
  const int c = counts[lane];
  const int nch = (c + 15) / 16;
  const int ncg = (nch + 3) / 4;
  const int items = ncg * 128;
  int pre = items;
#pragma unroll
  for (int offset = 1; offset < 32; offset <<= 1) {
    const int value = __shfl_up_sync(0xffffffffu, pre, offset);
    if (lane >= offset) pre += value;
  }
  const int total = __shfl_sync(0xffffffffu, pre, 31);
  const int cluster = blockIdx.x >> 2;
  const int clusters = gridDim.x >> 2;

  // Make the launch retain H19's dynamic plus static shared-memory reservation.
  if (tid == 0) {
    dynamic_smem[0] = (unsigned char)rank;
    static_barrier_footprint = rank;
  }
  h20_cluster_sync();

  unsigned checksum = 0;
  int loops = 0;
  for (int item = cluster; item < total; item += clusters) {
    // Decode the same (expert, tile group, four-chunk group, cluster rank) item.
    const int expert = __popc(__ballot_sync(0xffffffffu, pre <= item));
    const int local = item - __shfl_sync(0xffffffffu, pre - items, expert);
    const int groups_for_expert = __shfl_sync(0xffffffffu, ncg, expert);
    const int tile_group = local / groups_for_expert;
    const int chunk_group = local - tile_group * groups_for_expert;
    const int col0 = (chunk_group * 4 + (int)rank) * 16;
    checksum = checksum * 1664525u + (unsigned)(expert * 521 + tile_group * 17 + col0 + tid);

#pragma unroll 1
    for (int supergroup = 0; supergroup < 8; ++supergroup) {
      h20_cluster_sync();
      h20_cluster_sync();
    }
    ++loops;
  }

  // H19 also rendezvouses once after the persistent item loop.
  h20_cluster_sync();
  asm volatile("" :: "r"(checksum), "r"(loops) : "memory");
  if (tid == 0) {
    sink[blockIdx.x] = ((unsigned long long)(unsigned)loops << 32) | checksum;
  }
}
"""


def _function_pointer(function):
    for obj in (function, getattr(function, "kernel", None)):
        pointer = getattr(obj, "ptr", None)
        if pointer is not None:
            return int(pointer)
    raise AttributeError("no CUfunction pointer")


class Timer:
    """The same cold-L2 CUDA-graph timing contract used by H19."""

    def __init__(self, reps=40):
        self.reps = reps
        props = torch.cuda.get_device_properties(0)
        l2 = getattr(props, "L2_cache_size", 50 << 20)
        self.flush = torch.ones(
            max(4 * l2, 256 << 20) // 4, dtype=torch.int32, device="cuda"
        )
        self.flush_out = torch.empty((), dtype=torch.int64, device="cuda")
        tiny = torch.zeros(1, device="cuda")
        one = self.graph(lambda: tiny.add_(1))
        two = self.graph(lambda: (tiny.add_(1), tiny.add_(1)))
        t1 = statistics.median(self.replay(one, 100))
        t2 = statistics.median(self.replay(two, 100))
        self.overhead = 2 * t1 - t2
        print(f"replay overhead {self.overhead:.3f} us", flush=True)

    @staticmethod
    def graph(function):
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            function()
            function()
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            function()
        torch.cuda.synchronize()
        return graph

    def replay(self, graph, reps):
        events = [
            (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
            for _ in range(reps)
        ]
        for start, end in events:
            torch.sum(self.flush, 0, out=self.flush_out)
            start.record()
            graph.replay()
            end.record()
        torch.cuda.synchronize()
        return [1000.0 * start.elapsed_time(end) for start, end in events]


def _set_dynamic_shared(cupy, function, size):
    try:
        function.max_dynamic_shared_size_bytes = size
    except Exception:  # noqa: BLE001
        driver = cupy.cuda.driver
        attribute = getattr(driver, "CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES", 8)
        driver.funcSetAttribute(_function_pointer(function), attribute, size)


def main():
    import cupy as cp

    props = torch.cuda.get_device_properties(0)
    sms = props.multi_processor_count
    grid = sms * CTAS_PER_SM
    if grid % CLUSTER:
        raise RuntimeError(f"grid {grid} is not divisible by cluster size {CLUSTER}")
    clusters = grid // CLUSTER

    data = reference.generate_input(BS, "ep8", seed=SEED)
    ids = data["topk_ids"].long()
    local_ids = ids[(ids >= 0) & (ids < 32)]
    counts64 = torch.bincount(local_ids, minlength=32)
    counts = counts64.to(torch.int32).contiguous()
    host_counts = [int(value) for value in counts64.cpu().tolist()]
    chunks = [(count + CHUNK - 1) // CHUNK for count in host_counts]
    groups = [(count + CLUSTER - 1) // CLUSTER for count in chunks]
    real_chunks = sum(chunks)
    cluster_groups = sum(groups)
    incumbent_items = real_chunks * (NTILES // TILES_PER_CTA)
    cluster_items = cluster_groups * (NTILES // TILES_PER_CTA)
    scheduled_cta_items = CLUSTER * cluster_items
    padding = scheduled_cta_items / incumbent_items
    cluster_loops = [
        (cluster_items - cluster + clusters - 1) // clusters
        if cluster < cluster_items else 0
        for cluster in range(clusters)
    ]
    print(
        f"ROUTE bs{BS} seed{SEED}: routes={sum(host_counts)} "
        f"active={sum(count > 0 for count in host_counts)} max={max(host_counts)}",
        flush=True,
    )
    print(f"COUNTS {host_counts}", flush=True)
    print(
        f"MAPPING chunks={real_chunks} groups={cluster_groups} "
        f"b_items={incumbent_items} cluster_items={cluster_items} "
        f"scheduled_cta_items={scheduled_cta_items} padding={padding:.4f}x "
        f"grid={grid} clusters={clusters} loops_per_cluster="
        f"{min(cluster_loops)}..{max(cluster_loops)}",
        flush=True,
    )

    module = cp.RawModule(code=CUDA_SRC, options=("--std=c++17", "-arch=sm_90a"))
    function = module.get_function("h20_cluster_cadence")
    _set_dynamic_shared(cp, function, H19_SMEM)
    sink = torch.empty(grid, dtype=torch.int64, device="cuda")

    def launch():
        stream = torch.cuda.current_stream().cuda_stream
        with cp.cuda.ExternalStream(stream):
            function(
                (grid,),
                (BLOCK,),
                (np.uint64(counts.data_ptr()), np.uint64(sink.data_ptr())),
                shared_mem=H19_SMEM,
            )

    launch()
    torch.cuda.synchronize()
    sink_values = [int(value) for value in sink.cpu().tolist()]
    actual_loops = [value >> 32 for value in sink_values]
    expected_loops = [cluster_loops[block // CLUSTER] for block in range(grid)]
    if actual_loops != expected_loops:
        raise RuntimeError(
            f"device item schedule mismatch: actual={actual_loops[:16]} "
            f"expected={expected_loops[:16]}"
        )
    if sum(actual_loops) != scheduled_cta_items:
        raise RuntimeError(
            f"scheduled CTA-item mismatch: {sum(actual_loops)} != {scheduled_cta_items}"
        )
    print(
        f"SCHEDULE PASS blocks={len(actual_loops)} total_cta_items={sum(actual_loops)} "
        f"per_block={min(actual_loops)}..{max(actual_loops)}",
        flush=True,
    )
    print(
        f"RESOURCE smem={H19_SMEM} regs={function.num_regs} "
        f"local={function.local_size_bytes}",
        flush=True,
    )

    timer = Timer(reps=40)
    graph = timer.graph(launch)
    samples = [sample - timer.overhead for sample in timer.replay(graph, timer.reps)]
    ordered = sorted(samples)
    median_us = statistics.median(samples)
    p10_us = ordered[len(ordered) // 10]
    p90_us = ordered[(9 * len(ordered)) // 10]
    print(
        f"FLOOR sync_only={median_us:.3f}us p10={p10_us:.3f}us "
        f"p90={p90_us:.3f}us min={ordered[0]:.3f}us max={ordered[-1]:.3f}us",
        flush=True,
    )
    if median_us >= TARGET_US:
        print(
            f"GATE CLOSE_SAME_CADENCE floor={median_us:.3f}us "
            f">= threshold={TARGET_US:.3f}us",
            flush=True,
        )
    else:
        print(
            f"GATE BELOW_THRESHOLD floor={median_us:.3f}us "
            f"remaining_to_200={TARGET_US - median_us:.3f}us "
            f"h19_non_floor_excess={H19_US - median_us:.3f}us; no candidate follows",
            flush=True,
        )


if __name__ == "__main__":
    main()
