"""H27: M32 runtime X-fragment packing traffic/synchronization floor.

This is deliberately only a Stage-A economics probe.  It includes the serialized
pack launch and the exact 64 MiB X-consumer traffic/reduction shape of the proposed
pooler kernel, but omits W/decode/MMA.  Do not promote it without the registered
functional, resource, absolute-time, and matched-control gates in EXPERIMENTS.md.
"""

import json
import os
import sys

import torch
from cuda.bindings import driver as cu
from cuda.core import Device, LaunchConfig, Program, ProgramOptions, Stream, launch

sys.path.insert(0, "tools/h100")
from bench import Timer


M = 32
N = 4096
K = 8192
CLUSTERS = N // 32
CLUSTER_CTA = 2
THREADS = 128
WARPS = THREADS // 32
TOKEN_TILES = M // 8
K_PAIRS = K // 32
PAIRS_PER_WARP = (K // CLUSTER_CTA // WARPS) // 32
PACK_CHUNKS = K_PAIRS * TOKEN_TILES * 32
RED_ELEMS = 32 * M
SMEM_BYTES = WARPS * RED_ELEMS * 4
PACK_BYTES = M * K * 2
CONSUMER_REQUEST_BYTES = (
    CLUSTERS
    * CLUSTER_CTA
    * WARPS
    * PAIRS_PER_WARP
    * TOKEN_TILES
    * 32
    * 16
)
CEILING_US = 5.271
CONTROL_RATIO_CEILING = 0.80


SRC = r"""
typedef unsigned short u16;
typedef unsigned int u32;
typedef unsigned long long u64;
struct alignas(16) U4 { u32 x, y, z, w; };

extern __shared__ __align__(128) float red[];

__device__ __forceinline__ U4 ldg128(const void* p) {
  U4 r;
  asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p)
               : "memory");
  return r;
}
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
  asm volatile("barrier.cluster.arrive.release.aligned;\n"
               "barrier.cluster.wait.acquire.aligned;" ::: "memory");
}
__device__ __forceinline__ float ld_cluster(const float* p, u32 rank) {
  const u32 local = smem_u32(p);
  u32 remote;
  float v;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;"
               : "=r"(remote) : "r"(local), "r"(rank));
  asm volatile("ld.shared::cluster.f32 %0, [%1];"
               : "=f"(v) : "r"(remote) : "memory");
  return v;
}
__device__ __forceinline__ u16 f2bf(float x) {
  u16 h;
  asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(h) : "f"(x));
  return h;
}

extern "C" __global__ void h27_pack(const u16* x, u16* xp) {
  const int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
  if (idx >= @PACK_CHUNKS@) return;
  const int lane = idx & 31;
  const int tile = (idx >> 5) & (@TOKEN_TILES@ - 1);
  const int pair = idx / (@TOKEN_TILES@ * 32);
  const int g = lane >> 2;
  const int t = lane & 3;
  const int token = tile * 8 + g;
  const u16* src = x + (u64)token * @K@ + pair * 32 + t * 8;
  ((U4*)xp)[idx] = ldg128(src);
}

template <bool PACKED>
__device__ __forceinline__ void run_consumer(
    const u16* x, const u16* xp, u16* out) {
  const int tid = (int)threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int rank = (int)cluster_rank();
  const int group = (int)blockIdx.x / @CLUSTER_CTA@;
  const int pair0 = rank * (@K_PAIRS@ / @CLUSTER_CTA@)
                  + warp * @PAIRS_PER_WARP@;
  u32 fold = 0x9e3779b9u ^ (u32)(tid + 131 * rank);

#pragma unroll
  for (int p = 0; p < @PAIRS_PER_WARP@; ++p) {
    const int pair = pair0 + p;
#pragma unroll
    for (int tile = 0; tile < @TOKEN_TILES@; ++tile) {
      const int g = lane >> 2;
      const int t = lane & 3;
      const u16* addr = PACKED
          ? xp + (((pair * @TOKEN_TILES@ + tile) * 32 + lane) * 8)
          : x + (u64)(tile * 8 + g) * @K@ + pair * 32 + t * 8;
      const U4 v = ldg128(addr);
      fold = (fold << 5) | (fold >> 27);
      fold ^= v.x + 0x85ebca6bu;
      fold ^= v.y * 0xc2b2ae35u;
      fold ^= v.z + v.w;
    }
  }

  // Match the proposed kernel's four K-owner partial tiles and CTA reduction.
#pragma unroll
  for (int e = lane; e < @RED_ELEMS@; e += 32)
    red[warp * @RED_ELEMS@ + e] =
        (float)(((fold ^ (u32)(e * 0x45d9f3bu)) & 1023u) + 1u);
  __syncthreads();

  for (int e = tid; e < @RED_ELEMS@; e += @THREADS@) {
    float sum = 0.0f;
#pragma unroll
    for (int q = 0; q < @WARPS@; ++q)
      sum += red[q * @RED_ELEMS@ + e];
    red[e] = sum;
  }
  __syncthreads();
  cluster_sync();

  // The ranks publish disjoint halves after a fixed-order two-rank DSMEM sum.
  for (int e = rank * (@RED_ELEMS@ / @CLUSTER_CTA@) + tid;
       e < (rank + 1) * (@RED_ELEMS@ / @CLUSTER_CTA@);
       e += @THREADS@) {
    const float sum = ld_cluster(red + e, 0) + ld_cluster(red + e, 1);
    out[(u64)group * @RED_ELEMS@ + e] = f2bf(sum);
  }
  cluster_sync();
}

extern "C" __global__ void h27_packed(
    const u16* x, const u16* xp, u16* out) {
  run_consumer<true>(x, xp, out);
}
extern "C" __global__ void h27_rowmajor(
    const u16* x, const u16* xp, u16* out) {
  run_consumer<false>(x, xp, out);
}
"""

for key, value in {
    "PACK_CHUNKS": PACK_CHUNKS,
    "TOKEN_TILES": TOKEN_TILES,
    "K": K,
    "CLUSTER_CTA": CLUSTER_CTA,
    "K_PAIRS": K_PAIRS,
    "PAIRS_PER_WARP": PAIRS_PER_WARP,
    "RED_ELEMS": RED_ELEMS,
    "THREADS": THREADS,
    "WARPS": WARPS,
}.items():
    SRC = SRC.replace(f"@{key}@", str(value))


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
pack_kernel = module.get_kernel("h27_pack")
packed_kernel = module.get_kernel("h27_packed")
rowmajor_kernel = module.get_kernel("h27_rowmajor")

for kernel in (packed_kernel, rowmajor_kernel):
    _check(
        cu.cuKernelSetAttribute(
            cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
            SMEM_BYTES,
            cu.CUkernel(int(kernel.handle)),
            cu.CUdevice(device.device_id),
        ),
        "cuKernelSetAttribute(MAX_DYNAMIC_SHARED_SIZE_BYTES)",
    )

pack_config = LaunchConfig(
    grid=(PACK_CHUNKS + 255) // 256,
    block=256,
)
consumer_config = LaunchConfig(
    grid=CLUSTERS,
    cluster=CLUSTER_CTA,
    block=THREADS,
    shmem_size=SMEM_BYTES,
)

gen = torch.Generator(device="cuda").manual_seed(2701)
x = torch.randn((M, K), generator=gen, device="cuda").to(torch.bfloat16).contiguous()
xp = torch.empty((K_PAIRS, TOKEN_TILES, 32, 8), dtype=torch.bfloat16, device="cuda")
out_packed = torch.empty(CLUSTERS * RED_ELEMS, dtype=torch.int16, device="cuda")
out_rowmajor = torch.empty_like(out_packed)


def _stream():
    return Stream.from_handle(torch.cuda.current_stream().cuda_stream)


def pack_fn():
    launch(_stream(), pack_config, pack_kernel, x.data_ptr(), xp.data_ptr())
    return xp


def packed_consumer_fn():
    launch(
        _stream(), consumer_config, packed_kernel,
        x.data_ptr(), xp.data_ptr(), out_packed.data_ptr(),
    )
    return out_packed


def candidate_fn():
    pack_fn()
    packed_consumer_fn()
    return out_packed


def control_fn():
    launch(
        _stream(), consumer_config, rowmajor_kernel,
        x.data_ptr(), xp.data_ptr(), out_rowmajor.data_ptr(),
    )
    return out_rowmajor


pack_fn()
torch.cuda.synchronize()
expected = (
    x.view(TOKEN_TILES, 8, K_PAIRS, 4, 8)
    .permute(2, 0, 1, 3, 4)
    .contiguous()
    .view(K_PAIRS, TOKEN_TILES, 32, 8)
)
pack_exact = bool(torch.equal(xp, expected))

candidate_fn()
first = out_packed.clone()
candidate_fn()
second = out_packed.clone()
control_fn()
torch.cuda.synchronize()
repeat_exact = bool(torch.equal(first, second))
matched_output = bool(torch.equal(second, out_rowmajor))
nonzero_outputs = int((second != 0).sum())


def attrs(kernel):
    return {
        "num_regs": kernel.attributes.num_regs,
        "local_size_bytes": kernel.attributes.local_size_bytes,
        "shared_size_bytes": kernel.attributes.shared_size_bytes,
        "max_dynamic_shared_size_bytes": kernel.attributes.max_dynamic_shared_size_bytes,
    }


kernel_attributes = {
    "pack": attrs(pack_kernel),
    "packed_consumer": attrs(packed_kernel),
    "rowmajor_control": attrs(rowmajor_kernel),
}
block_occupancy = packed_kernel.occupancy.max_active_blocks_per_multiprocessor(
    THREADS, SMEM_BYTES
)
try:
    active_clusters = packed_kernel.occupancy.max_active_clusters(
        consumer_config, stream=_stream()
    )
    cluster_occupancy_error = None
except Exception as exc:
    active_clusters = None
    cluster_occupancy_error = repr(exc)

correctness_gate = (
    pack_exact
    and repeat_exact
    and matched_output
    and nonzero_outputs == out_packed.numel()
    and all(a["local_size_bytes"] == 0 for a in kernel_attributes.values())
    and block_occupancy >= 1
)
result = {
    "geometry": {
        "m": M,
        "n": N,
        "k": K,
        "clusters": CLUSTERS,
        "ctas": CLUSTERS * CLUSTER_CTA,
        "cluster_ctas": CLUSTER_CTA,
        "threads_per_cta": THREADS,
        "warps_per_cta": WARPS,
        "pairs_per_warp": PAIRS_PER_WARP,
        "token_tiles": TOKEN_TILES,
        "pack_bytes_read": PACK_BYTES,
        "pack_bytes_written": PACK_BYTES,
        "consumer_request_bytes": CONSUMER_REQUEST_BYTES,
        "dynamic_smem_bytes": SMEM_BYTES,
    },
    "pack_exact": pack_exact,
    "repeat_exact": repeat_exact,
    "matched_control_output": matched_output,
    "nonzero_outputs": nonzero_outputs,
    "outputs": out_packed.numel(),
    "kernel_attributes": kernel_attributes,
    "block_occupancy_per_sm": block_occupancy,
    "cluster_aware_active_clusters": active_clusters,
    "cluster_occupancy_error": cluster_occupancy_error,
    "correctness_gate": correctness_gate,
}

os.makedirs("h100_out", exist_ok=True)
output_path = "h100_out/bf16_h27_xpack.json"
if not correctness_gate:
    with open(output_path, "w") as f:
        json.dump(result, f, indent=2, sort_keys=True)
    print(json.dumps(result, indent=2, sort_keys=True), flush=True)
    raise SystemExit("H27 validation/repeat/resource gate failed")

timer = Timer(64)
candidate_us, control_us, paired_speedup = timer.paired(candidate_fn, control_fn)
candidate_control_ratio = candidate_us / max(control_us, 1e-3)
result["timing"] = {
    "method": "bench.Timer(64), alternating candidate/control, cold L2",
    "candidate_pack_plus_packed_consumer_us": candidate_us,
    "rowmajor_consumer_control_us": control_us,
    "paired_control_over_candidate": paired_speedup,
    "candidate_over_control_ratio": candidate_control_ratio,
    "absolute_ceiling_us": CEILING_US,
    "ratio_ceiling": CONTROL_RATIO_CEILING,
}
result["performance_gate"] = (
    candidate_us <= CEILING_US
    and candidate_control_ratio <= CONTROL_RATIO_CEILING
)

print(json.dumps(result, indent=2, sort_keys=True), flush=True)
with open(output_path, "w") as f:
    json.dump(result, f, indent=2, sort_keys=True)
if not result["performance_gate"]:
    raise SystemExit(
        "H27 misses Stage-A gate: "
        f"candidate {candidate_us:.3f} us (ceiling {CEILING_US:.3f}), "
        f"ratio {candidate_control_ratio:.4f} (ceiling {CONTROL_RATIO_CEILING:.4f})"
    )
