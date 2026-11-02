"""H137: what is the best this harness can do for a 28.3 MB (qkv-sized) weight stream? Pure bulk-copy ring (no compute) with
G CTAs x ring depth D x stage bytes B, one producer thread, consumer = the same thread releasing the slot after the copy lands;
cold L2, CUDA-graph replay net of the empty-graph floor. Compared with production qkv (B1) and sk2 qkv at T=1 on the same GPU."""
import statistics
import sys

import cupy as cp
import numpy as np
import torch

SRC = r"""
typedef unsigned int u32;
__device__ __forceinline__ u32 smem_u32(const void* p) {
  u32 a; asm("{ .reg .u64 t; cvta.to.shared.u64 t, %1; cvt.u32.u64 %0, t; }" : "=r"(a) : "l"(p)); return a; }
extern "C" __global__ void stream(const char* __restrict__ src, int* sink, int stages, int STAGE, int D) {
  extern __shared__ __align__(1024) char smem[];
  __shared__ unsigned long long bars[32];
  const u32 ring = smem_u32(smem), bar0 = smem_u32(bars);
  if (threadIdx.x == 0) {
    for (int i = 0; i < D; ++i) asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(bar0 + 8 * i));
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  if (threadIdx.x != 0) return;
  const char* base = src + (size_t)blockIdx.x * stages * STAGE;
  for (int s = 0; s < stages + D - 1; ++s) {
    if (s < stages) {
      const int slot = s % D;
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar0 + 8 * slot), "r"(STAGE) : "memory");
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                   :: "r"(ring + slot * STAGE), "l"(base + (size_t)s * STAGE), "r"(STAGE), "r"(bar0 + 8 * slot) : "memory");
    }
    const int w = s - D + 1;                       // wait for the oldest stage once D are in flight
    if (w >= 0) {
      const int slot = w % D;
      asm volatile("{\n.reg .pred P1;\nLW:\nmbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n@P1 bra DN;\nbra LW;\nDN:\n}\n"
                   :: "r"(bar0 + 8 * slot), "r"((w / D) & 1) : "memory");
    }
  }
  if (smem[0] == 77) sink[0] = 1;
}
"""
dev = torch.device("cuda")
mod = cp.RawModule(code=SRC, options=("--std=c++17", "-arch=sm_90"))
fn = mod.get_function("stream")
fn.max_dynamic_shared_size_bytes = 200 * 1024
TOTAL = int(28.3e6) // 4096 * 4096
src = torch.randint(0, 255, (TOTAL * 2,), dtype=torch.uint8, device=dev)
sink = torch.zeros(1, dtype=torch.int32, device=dev)
flush = torch.ones(128 << 20, dtype=torch.int32, device=dev)
fo = torch.empty((), dtype=torch.int64, device=dev)


def graph(f):
    st = torch.cuda.Stream(); st.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(st):
        f(); f()
    torch.cuda.current_stream().wait_stream(st)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        f()
    torch.cuda.synchronize()
    return g


def replay(g):
    torch.sum(flush, 0, out=fo)
    a, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record(); g.replay(); e.record(); torch.cuda.synchronize()
    return 1000 * a.elapsed_time(e)


empty = statistics.median(replay(graph(lambda: flush[:1].add_(0))) for _ in range(20))
rows = []
for G in (66, 96, 132, 144, 264, 528):
    for STAGE in (8192, 16384, 24576):
        for D in (2, 4, 8):
            if D * STAGE > 200 * 1024:
                continue
            stages = TOTAL // (G * STAGE)
            if stages < 1:
                continue
            g = graph(lambda G=G, STAGE=STAGE, D=D, stages=stages: fn((G,), (32,), (np.uint64(src.data_ptr()), np.uint64(sink.data_ptr()), np.int32(stages), np.int32(STAGE), np.int32(D)),
                                                                      shared_mem=D * STAGE + 64,
                                                                      stream=cp.cuda.ExternalStream(torch.cuda.current_stream().cuda_stream)))
            t = statistics.median(replay(g) for _ in range(25)) - empty
            mb = G * stages * STAGE / 1e6
            rows.append((t, G, STAGE, D, mb))
rows.sort()
print(f"stream floor, replay floor {empty:.2f} us; best: " + " | ".join(f"{t:.1f}us {mb:.1f}MB G{G} B{S // 1024}K D{D}" for t, G, S, D, mb in rows[:8]), flush=True)
