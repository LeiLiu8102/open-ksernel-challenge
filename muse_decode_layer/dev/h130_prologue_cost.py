"""H130 gate 0: cost bound of folding the attention boundary into the pooler GEMV prologue by redundant per-CTA
recompute (no inter-CTA barrier). Every one of G CTAs reads, for each of T rows, the o-projection branch (bf16
16 KB) and the fp32 stream (32 KB) plus the per-channel constants (bf16 gate and pre-FFN norm weight, 32 KB, T-
independent), recomputes the two 8192-wide RMS norms (branch bf16 rounding, gated residual, pre-FFN norm) and
leaves the bf16 x row in shared memory; CTA 0 additionally writes stream and x. Timing only (the formula is
H60's, bit-exact vs the vendor there): this kernel is the *prologue alone*, a lower bound of what the fold adds
to the pooler GEMV before any weight overlap, against the vendor boundary kernel it would replace.
Isolated, 512 MB L2 flush before every graph replay, both sides CUDA-graph replayed.
    OKC_WS=decode-h130 tools/h100/run.sh --lock python muse_decode_layer/dev/h130_prologue_cost.py
"""
import importlib.util
import statistics
import sys

import cupy as cp
import numpy as np
import torch

sys.path.insert(0, "muse_decode_layer")

SRC = r"""
#include <cuda_bf16.h>
typedef unsigned int u32;
extern "C" __global__ void __launch_bounds__(256) prologue(
    int T, const __nv_bfloat16* __restrict__ a_in, const float* __restrict__ s_in,
    const __nv_bfloat16* __restrict__ gate, const __nv_bfloat16* __restrict__ wn,
    float* __restrict__ out_s, __nv_bfloat16* __restrict__ out_h, float* __restrict__ sink) {
  extern __shared__ float4 smem_x[];            // T * 16 KB of bf16 x rows (bf16x8 per slot)
  __shared__ float red[2][8];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  float alpha[32], beta[32], w1[32];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    uint4 g4 = *(const uint4*)(gate + j * 2048 + tid * 8);
    uint4 w4 = *(const uint4*)(wn + j * 2048 + tid * 8);
    const __nv_bfloat16* gp = (const __nv_bfloat16*)&g4;
    const __nv_bfloat16* wp = (const __nv_bfloat16*)&w4;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      float w = __bfloat162float(gp[e]) * 0.5f;                     // gate / temperature (stand-in constant)
      float sg = 1.f / (1.f + __expf(-w));
      beta[j * 8 + e] = sg;
      alpha[j * 8 + e] = sqrtf(fmaxf((1.f - sg) * (1.f + sg), 1e-6f));
      w1[j * 8 + e] = 1.f + __bfloat162float(wp[e]);
    }
  }
  float sink_acc = 0.f;
  for (int t = 0; t < T; ++t) {
    float a[32];
    float ss = 0.f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      uint4 v = *(const uint4*)(a_in + (size_t)t * 8192 + j * 2048 + tid * 8);
      const __nv_bfloat16* p = (const __nv_bfloat16*)&v;
#pragma unroll
      for (int e = 0; e < 8; ++e) { a[j * 8 + e] = __bfloat162float(p[e]); ss = fmaf(a[j * 8 + e], a[j * 8 + e], ss); }
    }
    float s[32];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float4 v0 = *(const float4*)(s_in + (size_t)t * 8192 + j * 2048 + tid * 8);
      float4 v1 = *(const float4*)(s_in + (size_t)t * 8192 + j * 2048 + tid * 8 + 4);
      s[j * 8 + 0] = v0.x; s[j * 8 + 1] = v0.y; s[j * 8 + 2] = v0.z; s[j * 8 + 3] = v0.w;
      s[j * 8 + 4] = v1.x; s[j * 8 + 5] = v1.y; s[j * 8 + 6] = v1.z; s[j * 8 + 7] = v1.w;
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, o);
    if (lane == 0) red[0][warp] = ss;
    __syncthreads();
    float tot = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) tot += red[0][i];
    const float rf = rsqrtf(tot * (1.f / 8192.f) + 1e-8f);
    float ss2 = 0.f;
#pragma unroll
    for (int i = 0; i < 32; ++i) {
      const float nb = __bfloat162float(__float2bfloat16(a[i] * rf));
      s[i] = alpha[i] * s[i] + beta[i] * nb;
      ss2 = fmaf(s[i], s[i], ss2);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss2 += __shfl_xor_sync(0xffffffff, ss2, o);
    if (lane == 0) red[1][warp] = ss2;
    __syncthreads();
    float tot2 = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) tot2 += red[1][i];
    const float rs = rsqrtf(tot2 * (1.f / 8192.f) + 1e-5f);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      __nv_bfloat162 h2[4];
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        h2[e] = __floats2bfloat162_rn(s[j * 8 + 2 * e] * rs * w1[j * 8 + 2 * e], s[j * 8 + 2 * e + 1] * rs * w1[j * 8 + 2 * e + 1]);
      }
      smem_x[(size_t)(t % 12) * 1024 + j * 256 + tid] = *(float4*)h2;
      if (blockIdx.x == 0) {
        *(uint4*)(out_h + (size_t)t * 8192 + j * 2048 + tid * 8) = *(uint4*)h2;
        float4 o0 = make_float4(s[j * 8 + 0], s[j * 8 + 1], s[j * 8 + 2], s[j * 8 + 3]);
        float4 o1 = make_float4(s[j * 8 + 4], s[j * 8 + 5], s[j * 8 + 6], s[j * 8 + 7]);
        *(float4*)(out_s + (size_t)t * 8192 + j * 2048 + tid * 8) = o0;
        *(float4*)(out_s + (size_t)t * 8192 + j * 2048 + tid * 8 + 4) = o1;
      }
    }
    __syncthreads();
  }
  sink_acc = ((float*)smem_x)[tid];
  if (sink_acc == 123456.f) sink[0] = sink_acc;
}
"""


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


def main():
    ref = load("muse_decode_layer/reference.py", "reference")
    sub = load("muse_decode_layer/submission.py", "submission")
    sub.TUNE_DENSE = False
    weights = ref.generate_weights(ref.WEIGHTS_SEED)
    state = sub.prepare(weights)
    dev = torch.device("cuda")
    vendor = state["attn_boundary"]
    mod = cp.RawModule(code=SRC, options=("--std=c++17",))
    kern = mod.get_function("prologue")
    flush = torch.ones(128 << 20, dtype=torch.int32, device=dev)
    fo = torch.empty((), dtype=torch.int64, device=dev)

    def graph(fn):
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            fn(); fn()
        torch.cuda.current_stream().wait_stream(s)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            fn()
        torch.cuda.synchronize()
        return g

    def replay(g):
        torch.sum(flush, 0, out=fo)
        a, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record(); g.replay(); e.record()
        torch.cuda.synchronize()
        return 1000 * a.elapsed_time(e)

    def med(g, n=30):
        return statistics.median(replay(g) for _ in range(n))

    empty = med(graph(lambda: flush[:1].add_(0)))
    gen = torch.Generator(device=dev).manual_seed(5)
    gate = (torch.randn(8192, generator=gen, device=dev)).to(torch.bfloat16)
    wn = (torch.randn(8192, generator=gen, device=dev) * 0.1).to(torch.bfloat16)
    print(f"graph-replay floor (one tiny kernel + flush): {empty:.2f} us", flush=True)
    for T in (1, 8, 16):
        stream = (torch.randn((T, 8192), generator=gen, device=dev) * 2 + 0.3).contiguous()
        branch = (torch.randn((T, 8192), generator=gen, device=dev) * 3).to(torch.bfloat16)
        out_s = torch.empty_like(stream)
        out_h = torch.empty((T, 8192), dtype=torch.bfloat16, device=dev)
        sink = torch.zeros(1, dtype=torch.float32, device=dev)
        router = torch.float32 if T <= 8 else None
        gv = graph(lambda: vendor(stream, branch, branch_dtype=torch.bfloat16, router_dtype=router))
        tv = med(gv) - empty
        row = [f"T={T}: vendor boundary {tv:.2f} us (net of the {empty:.1f} us replay floor)"]
        smem = min(T, 12) * 16384   # rows beyond 12 wrap (timing probe only)
        if True:
            kern.max_dynamic_shared_size_bytes = smem
            for G in (66, 132, 264, 528):
                def launch(G=G):
                  with cp.cuda.ExternalStream(torch.cuda.current_stream().cuda_stream):
                      kern((G,), (256,), (np.int32(T), *[np.uint64(x.data_ptr()) for x in (branch, stream, gate, wn, out_s, out_h, sink)]), shared_mem=smem)
                gp = graph(launch)
                tp = med(gp) - empty
                row.append(f"G={G}: {tp:.2f}")
        print(" | ".join(row), flush=True)


main()
