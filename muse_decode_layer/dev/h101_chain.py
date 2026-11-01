"""H101: bound for a persistent post-attention megakernel at T<=8. The d1 chain after attention streams
o 12.6 MB -> pooler + router 58.4 MB -> MoE G1 39.7 MB -> G2 20.0 MB -> unpooler 4.2 MB with a dependency between
phases. Times (CUDA graph, cold L2): (a) one streaming kernel per phase, back to back; (b) one persistent kernel with a
grid barrier between phases; (c) (b) with the next phase's first lines prefetched to L2 before each barrier;
(d) one stream of the total bytes. Pure transport (checksum), no math.
    OKC_WS=decode-h101 tools/h100/run.sh --lock python muse_decode_layer/dev/h101_chain.py
Also importable: run_chain(log) is called from the check file's prepare() on the H200."""
import statistics

import numpy as np
import torch

SRC = r"""
typedef unsigned int u32;
struct alignas(16) U4 { u32 x, y, z, w; };
__device__ __forceinline__ U4 ldnc(const U4* p) {
  U4 r;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
  return r;
}
__device__ __forceinline__ void pf(const void* p) { asm volatile("prefetch.global.L2 [%0];" :: "l"(p)); }
template <int U>
__device__ __forceinline__ u32 stream(const U4* p, long n16, long tid, long nth) {
  u32 acc = 0;
  long i = tid;
  for (; i + (U - 1) * nth < n16; i += U * nth) {
    U4 v[U];
#pragma unroll
    for (int u = 0; u < U; ++u) v[u] = ldnc(p + i + u * nth);
#pragma unroll
    for (int u = 0; u < U; ++u) acc ^= v[u].x ^ v[u].y ^ v[u].z ^ v[u].w;
  }
  for (; i < n16; i += nth) { U4 v = ldnc(p + i); acc ^= v.x ^ v.w; }
  return acc;
}
__device__ __forceinline__ void grid_barrier(int* bar, int target) {
  __syncthreads();
  if (threadIdx.x == 0) {
    __threadfence();
    atomicAdd(bar, 1);
    int v;
    do { asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(bar) : "memory"); } while (v < target);
  }
  __syncthreads();
}
extern "C" __global__ void __launch_bounds__(256) phase1(const U4* p, long n16, u32* out) {
  const u32 a = stream<8>(p, n16, (long)blockIdx.x * blockDim.x + threadIdx.x, (long)gridDim.x * blockDim.x);
  if (a == 0x12345678u) out[0] = a;
}
// all phases in one persistent grid; PF: prefetch the next phase's first lines (PFB bytes per CTA) before the barrier
extern "C" __global__ void __launch_bounds__(256) chain(const U4* const* ps, const long* n16s, int nph, int* bar, int pfb,
                                                        u32* out) {
  const long tid = (long)blockIdx.x * blockDim.x + threadIdx.x, nth = (long)gridDim.x * blockDim.x;
  u32 a = 0;
  for (int ph = 0; ph < nph; ++ph) {
    a ^= stream<8>(ps[ph], n16s[ph], tid, nth);
    if (ph + 1 < nph) {
      if (pfb > 0) {
        const char* q = (const char*)ps[ph + 1] + (long)blockIdx.x * pfb;
        for (int o = threadIdx.x * 128; o < pfb; o += blockDim.x * 128) pf(q + o);
      }
      grid_barrier(bar, (ph + 1) * gridDim.x);
    }
  }
  if (a == 0x12345678u) out[0] = a;
}
"""
PHASES_MB = [12.6, 58.4, 39.7, 20.0, 4.2]


def run_chain(log=print, dev="cuda"):
    import cupy as cp
    mod = cp.RawModule(code=SRC, options=("--std=c++17",))
    f1, fc = mod.get_function("phase1"), mod.get_function("chain")
    sms = torch.cuda.get_device_properties(0).multi_processor_count
    bufs = [torch.empty(int(mb * 1e6) // 16 * 16, dtype=torch.uint8, device=dev) for mb in PHASES_MB]
    total = torch.empty(sum(b.numel() for b in bufs), dtype=torch.uint8, device=dev)
    out = torch.zeros(4, dtype=torch.int32, device=dev)
    bar = torch.zeros(1, dtype=torch.int32, device=dev)
    ptrs = torch.tensor([b.data_ptr() for b in bufs], dtype=torch.int64, device=dev)
    n16s = torch.tensor([b.numel() // 16 for b in bufs], dtype=torch.int64, device=dev)
    flush = torch.empty(512 << 20, dtype=torch.uint8, device=dev)
    p = lambda t: np.uint64(t.data_ptr())  # noqa: E731

    def launch(fn, grid, args):
        with cp.cuda.ExternalStream(torch.cuda.current_stream().cuda_stream):
            fn((grid,), (256,), args)

    def timed(fn, reps=20):
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            fn(); fn()
        torch.cuda.current_stream().wait_stream(s)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            fn()
        ts = []
        for _ in range(reps):
            flush.zero_()
            a, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record(); g.replay(); e.record()
            torch.cuda.synchronize()
            ts.append(1000 * a.elapsed_time(e))
        return statistics.median(ts)
    empty = timed(lambda: torch.cuda._sleep(0))
    cells = []
    for cps in (2, 4, 8):
        grid = sms * cps
        sep = timed(lambda: [launch(f1, grid, (p(b), np.int64(b.numel() // 16), p(out))) for b in bufs]) - empty
        one = timed(lambda: launch(f1, grid, (p(total), np.int64(total.numel() // 16), p(out)))) - empty
        res = [f"{cps}/SM: separate {sep:.1f}", f"one stream {one:.1f}"]
        for pfb in (0,):
            def ch(pfb=pfb):
                bar.zero_()
                launch(fc, grid, (p(ptrs), p(n16s), np.int32(len(bufs)), p(bar), np.int32(pfb // cps), p(out)))
            res.append(f"chain pf{pfb // 1024}K {timed(ch) - empty:.1f}")
        cells.append(" ".join(res))
    log(f"H101 phases MB {PHASES_MB} (total {sum(PHASES_MB):.0f}): " + " | ".join(cells) + " us")


if __name__ == "__main__":
    run_chain()
