"""H20: four row warps share X with pair-scoped barriers, pooler M=32.

Unlike H18, one copied X stage feeds four independently owned 16-row blocks.  The two K-slice
groups use separate 128-thread named barriers in the hot loop, so neither group waits for the
other.  The strict raw control has the same 64 rows/CTA, two K groups, eight warps, split-K and
cluster reduction, but every row warp loads X independently.
"""
import json
import os
import sys

import cupy as cp
import numpy as np
import torch

sys.path.insert(0, "tools/h100")
sys.path.insert(0, "muse_bf16_proj")
sys.path.insert(0, "muse_bf16_proj/dev")
from bench import Timer
import mma_gemv as mg
import reference
from sglang.srt.layers.quantization.unquant import _bf16_gemm_dispatch_impl


M = 32
N = 4096
K = 8192
SPLIT_K = 2
ROWS_PER_CTA = 64
ROW_WARPS = 4
KW = 2
STAGES = 2
X_STAGE_BYTES = M * 32 * 2
X_RING_BYTES = KW * STAGES * X_STAGE_BYTES
RED_BYTES = KW * ROWS_PER_CTA * M * 4
SMEM_BYTES = X_RING_BYTES + RED_BYTES


SRC = r"""
typedef unsigned short u16;
typedef unsigned int u32;
typedef unsigned long long u64;
struct alignas(16) U4 { u32 x, y, z, w; };

extern __shared__ __align__(1024) unsigned char smem[];

__device__ __forceinline__ u32 smem_u32(const void* p) {
  u32 a;
  asm("{ .reg .u64 t; cvta.to.shared.u64 t, %1; cvt.u32.u64 %0, t; }"
      : "=r"(a) : "l"(p));
  return a;
}

__device__ __forceinline__ U4 ldg128(const U4* p) {
  U4 r;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
  return r;
}

__device__ __forceinline__ U4 lds128(const void* p) {
  const u32 a = smem_u32(p);
  U4 r;
  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "r"(a));
  return r;
}

__device__ __forceinline__ void cp_async16(u32 dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(src));
}
__device__ __forceinline__ void cp_commit() {
  asm volatile("cp.async.commit_group;" ::: "memory");
}
template <int NWAIT> __device__ __forceinline__ void cp_wait() {
  asm volatile("cp.async.wait_group %0;" :: "n"(NWAIT) : "memory");
}

// Each K group has four warps.  Named barriers keep their pipelines independent.
__device__ __forceinline__ void group_sync(int kw) {
  if (kw == 0) asm volatile("bar.sync 1, 128;" ::: "memory");
  else asm volatile("bar.sync 2, 128;" ::: "memory");
}

__device__ __forceinline__ void issue_x(u32 dst, const u16* X, int K, int k0,
                                        int group_tid) {
  // The 128 group threads issue exactly one 16-byte copy each.  Shared entry
  // [token-group j][lane] is the k-permuted uint4 consumed by every row warp.
  const int i = group_tid;
  const int j = i >> 5;
  const int lane = i & 31;
  const int token = 8 * j + (lane >> 2);
  const int kt = 8 * (lane & 3);
  cp_async16(dst + i * 16, X + (size_t)token * K + k0 + kt);
}

__device__ __forceinline__ void mma16816(float* c, const U4& a, u32 b0, u32 b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void store_bf16(void* out, size_t idx, float v) {
  u16 h;
  asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(h) : "f"(v));
  ((u16*)out)[idx] = h;
}

__device__ __forceinline__ float ld_cluster(u32 local_addr, u32 rank) {
  u32 remote;
  float v;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;"
               : "=r"(remote) : "r"(local_addr), "r"(rank));
  asm volatile("ld.shared::cluster.f32 %0, [%1];"
               : "=f"(v) : "r"(remote) : "memory");
  return v;
}
__device__ __forceinline__ void cluster_sync() {
  asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;"
               ::: "memory");
}
__device__ __forceinline__ u32 cluster_rank() {
  u32 r;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
  return r;
}

extern "C" __global__ void __launch_bounds__(256) __cluster_dims__(1, 2, 1)
mma_shared_x4(const U4* __restrict__ W, const u16* __restrict__ X,
              void* __restrict__ out, int n, int K) {
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int kw = warp >> 2;
  const int row_warp = warp & 3;
  const int group_tid = row_warp * 32 + lane;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int split = blockIdx.y;
  const int k_per_split = K / 2;
  const int k_per_group = k_per_split / 2;
  const int k_begin = split * k_per_split + kw * k_per_group;
  const int npair = k_per_group / 32;
  const int KB = K / 16;
  const int rb = blockIdx.x * 4 + row_warp;
  const size_t f0 = ((size_t)rb * KB + k_begin / 16) * 32 + lane;
  const u32 xbase = smem_u32(smem + kw * 2 * X_STAGE_BYTES);
  float* red = (float*)(smem + X_RING_BYTES);

  float acc[4][4];
#pragma unroll
  for (int j = 0; j < 4; ++j)
#pragma unroll
    for (int q = 0; q < 4; ++q) acc[j][q] = 0.f;

  issue_x(xbase, X, K, k_begin, group_tid);
  cp_commit();
  issue_x(xbase + X_STAGE_BYTES, X, K, k_begin + 32, group_tid);
  cp_commit();

  for (int p = 0; p < npair; ++p) {
    if (p == npair - 1) cp_wait<0>();
    else cp_wait<1>();
    group_sync(kw);

    const int stage = p & 1;
    U4 q[4];
#pragma unroll
    for (int j = 0; j < 4; ++j)
      q[j] = lds128(smem + (kw * 2 + stage) * X_STAGE_BYTES + (j * 32 + lane) * 16);

    // Every row warp has captured the stage before its quarter is recycled.
    group_sync(kw);
    if (p + 2 < npair) {
      issue_x(xbase + stage * X_STAGE_BYTES, X, K, k_begin + 32 * (p + 2), group_tid);
      cp_commit();
    }

    const U4 a0 = ldg128(W + f0 + (size_t)(2 * p) * 32);
    const U4 a1 = ldg128(W + f0 + (size_t)(2 * p + 1) * 32);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      mma16816(acc[j], a0, q[j].x, q[j].y);
      mma16816(acc[j], a1, q[j].z, q[j].w);
    }
  }

  // Partial layout: [KW=2][64 rows][32 tokens].
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    float* p = red + (kw * 64 + row_warp * 16 + g) * 32 + 8 * j + 2 * t;
    p[0] = acc[j][0];
    p[1] = acc[j][1];
    p[8 * 32] = acc[j][2];
    p[8 * 32 + 1] = acc[j][3];
  }
  __syncthreads();

  const int total = 64 * 32;
  for (int e = tid; e < total; e += blockDim.x)
    red[e] += red[total + e];
  __syncthreads();

  cluster_sync();
  const u32 red_base = smem_u32(red);
  const u32 rank = cluster_rank();
  const int n0 = blockIdx.x * 64;
  for (int e = rank + 2 * tid; e < total; e += 2 * blockDim.x) {
    const int row = e % 64;
    const int token = e / 64;
    const u32 addr = red_base + 4 * (row * 32 + token);
    const float v = ld_cluster(addr, 0) + ld_cluster(addr, 1);
    store_bf16(out, (size_t)token * n + n0 + row, v);
  }
  cluster_sync();
}
""".replace("X_STAGE_BYTES", str(X_STAGE_BYTES)).replace("X_RING_BYTES", str(X_RING_BYTES))


module = cp.RawModule(code=SRC, options=("--std=c++17", "-arch=sm_90a"))
shared_kernel = module.get_function("mma_shared_x4")

generator = torch.Generator(device="cuda").manual_seed(2001)
w = (torch.randn((N, K), generator=generator, device="cuda") / (K**0.5)).to(torch.bfloat16)
data = reference.generate_input(M, "pooler", seed=2001)
x = data["x"]
packed = mg.Packed(w, comp=False, kperm=True)

out_candidate = torch.empty((M, N), dtype=torch.bfloat16, device="cuda")
out_strict = torch.empty_like(out_candidate)
out_incumbent = torch.empty_like(out_candidate)
ws_strict = torch.zeros(N * M, dtype=torch.float32, device="cuda")
ws_incumbent = torch.zeros_like(ws_strict)
cnt_strict = torch.zeros(N // 16, dtype=torch.int32, device="cuda")
cnt_incumbent = torch.zeros_like(cnt_strict)

STRICT_CFG = (32, 4, 1, 2, 4, 2)
INCUMBENT_CFG = (32, 1, 2, 4, 4, 2)


def candidate_fn():
    stream = cp.cuda.ExternalStream(torch.cuda.current_stream().cuda_stream)
    shared_kernel((N // ROWS_PER_CTA, SPLIT_K), (256,),
                  (np.uint64(packed.a.data_ptr()), np.uint64(x.data_ptr()),
                   np.uint64(out_candidate.data_ptr()), np.int32(N), np.int32(K)),
                  shared_mem=SMEM_BYTES, stream=stream)
    return out_candidate


def strict_fn():
    return mg.launch(x, packed, out_strict, ws_strict, cnt_strict, STRICT_CFG, cluster=True)


def incumbent_fn():
    return mg.launch(x, packed, out_incumbent, ws_incumbent, cnt_incumbent,
                     INCUMBENT_CFG, cluster=True)


def cublas_fn():
    return _bf16_gemm_dispatch_impl(x, w, None)


first = candidate_fn().clone()
second = candidate_fn().clone()
strict = strict_fn().clone()
incumbent = incumbent_fn().clone()
torch.cuda.synchronize()

candidate_ok, candidate_msg = reference.check_implementation(data, second, {"pooler": w})
strict_ok, strict_msg = reference.check_implementation(data, strict, {"pooler": w})
incumbent_ok, incumbent_msg = reference.check_implementation(data, incumbent, {"pooler": w})
repeat_exact = bool(torch.equal(first, second))
attrs = {
    name: getattr(shared_kernel, name, None)
    for name in ("num_regs", "local_size_bytes", "shared_size_bytes", "max_dynamic_shared_size_bytes")
}
no_spill = attrs["local_size_bytes"] == 0
correctness_gate = bool(candidate_ok and strict_ok and incumbent_ok and repeat_exact and no_spill)

result = {
    "shape": {"m": M, "n": N, "k": K},
    "candidate": {
        "rows_per_cta": ROWS_PER_CTA,
        "row_warps_per_k_group": ROW_WARPS,
        "k_groups": KW,
        "x_ring_stages": STAGES,
        "split_k": SPLIT_K,
        "named_barrier_threads": 128,
        "dynamic_smem_bytes": SMEM_BYTES,
    },
    "strict_raw_cfg": list(STRICT_CFG),
    "incumbent_raw_cfg": list(INCUMBENT_CFG),
    "official_checks": {
        "candidate_ok": bool(candidate_ok),
        "candidate": candidate_msg,
        "strict_ok": bool(strict_ok),
        "strict": strict_msg,
        "incumbent_ok": bool(incumbent_ok),
        "incumbent": incumbent_msg,
    },
    "repeat_exact": repeat_exact,
    "no_spill": no_spill,
    "kernel_attributes": attrs,
    "correctness_gate": correctness_gate,
    "traffic_model_bytes": {
        "weights": N * K * 2,
        "logical_x": M * K * 2,
        "candidate_replicated_x": (N // ROWS_PER_CTA) * M * K * 2,
        "strict_raw_replicated_x": ROW_WARPS * (N // ROWS_PER_CTA) * M * K * 2,
        "incumbent_replicated_x": (N // 32) * M * K * 2,
        "output": M * N * 2,
    },
}

os.makedirs("h100_out", exist_ok=True)
if not correctness_gate:
    with open("h100_out/bf16_h20_shared_x4.json", "w") as f:
        json.dump(result, f, indent=2, sort_keys=True)
    print(json.dumps(result, indent=2, sort_keys=True), flush=True)
    raise SystemExit("H20 correctness/repeat/spill gate failed")

timer = Timer(48)
candidate_strict_us, strict_us, strict_speedup = timer.paired(candidate_fn, strict_fn)
candidate_incumbent_us, incumbent_us, incumbent_speedup = timer.paired(candidate_fn, incumbent_fn)
candidate_cublas_us, cublas_us, cublas_speedup = timer.paired(candidate_fn, cublas_fn)
strict_margin_pct = 100.0 * (strict_us - candidate_strict_us) / strict_us
incumbent_margin_pct = 100.0 * (incumbent_us - candidate_incumbent_us) / incumbent_us
cublas_margin_pct = 100.0 * (cublas_us - candidate_cublas_us) / cublas_us

result["timing"] = {
    "method": "bench.Timer(48), paired alternating order, cold L2",
    "candidate_vs_strict_us": candidate_strict_us,
    "strict_us": strict_us,
    "strict_pair_speedup": strict_speedup,
    "strict_margin_pct": strict_margin_pct,
    "candidate_vs_incumbent_us": candidate_incumbent_us,
    "incumbent_us": incumbent_us,
    "incumbent_pair_speedup": incumbent_speedup,
    "incumbent_margin_pct": incumbent_margin_pct,
    "candidate_vs_cublas_us": candidate_cublas_us,
    "cublas_us": cublas_us,
    "cublas_pair_speedup": cublas_speedup,
    "cublas_margin_pct": cublas_margin_pct,
}
result["performance_gates"] = {
    "strict_margin_ge_15pct": strict_margin_pct >= 15.0,
    "incumbent_margin_ge_3pct": incumbent_margin_pct >= 3.0,
    "within_2pct_of_cublas": candidate_cublas_us <= 1.02 * cublas_us,
}
result["performance_gate"] = all(result["performance_gates"].values())

print(json.dumps(result, indent=2, sort_keys=True), flush=True)
with open("h100_out/bf16_h20_shared_x4.json", "w") as f:
    json.dump(result, f, indent=2, sort_keys=True)
