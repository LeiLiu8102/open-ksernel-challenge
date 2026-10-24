#!/usr/bin/env python3
"""Standalone Hopper NVFP4 WGMMA gate.

This intentionally does not import or modify the layer submission.  It validates one fixed
family-W shape (MODE1/TM64/R1/STAGES2) against a matched four-warp mma.sync kernel.  Both kernels
consume the same natural-K packed NVFP4 codes/scales and the same 128-byte-swizzled shared-memory
X stages.  Run correctness first, then timing only after correctness passes.
"""

from __future__ import annotations

import argparse
import statistics

import cupy as cp
import numpy as np
import torch


K = 4096
TM = 64
STEPS = K // 16
THREADS = 128
ATOM_BYTES = TM * 128
STAGE_BYTES = 8 * ATOM_BYTES
STAGES = 2
SMEM_BYTES = STAGES * STAGE_BYTES
SCALE_BIAS = float(2**22)


def _as_i32(x: torch.Tensor) -> torch.Tensor:
    """Losslessly reinterpret uint32 values held in int64 as signed int32."""
    return (x - ((x >> 31) & 1) * (1 << 32)).to(torch.int32)


def pack_codes_natural(codes: torch.Tensor) -> torch.Tensor:
    """Pack E2M1 codes for WGMMA's register-A layout.

    codes is uint8 [tiles, 64 rows, 4096 K], one 0..15 E2M1 code per element.  The output is
    int32 [tiles, 256 k16 steps, 128 threads].  Thread (warp, lane=(g,t)) receives four BF16x2
    A registers covering rows 16*warp+g and +8 at natural K positions (2*t, 2*t+1) and
    (2*t+8, 2*t+9).  The bit slots are the same inexpensive shift/mask decode used by family B.
    """
    if codes.dtype != torch.uint8 or codes.ndim != 3 or tuple(codes.shape[1:]) != (TM, K):
        raise ValueError(f"expected uint8 [tiles,{TM},{K}], got {codes.dtype} {tuple(codes.shape)}")
    dev = codes.device
    step = torch.arange(STEPS, device=dev, dtype=torch.long).view(STEPS, 1)
    tid = torch.arange(THREADS, device=dev, dtype=torch.long).view(1, THREADS)
    warp, lane = tid >> 5, tid & 31
    g, t = lane >> 2, lane & 3
    row0 = 16 * warp + g
    row1 = row0 + 8
    k0 = 16 * step
    q = torch.zeros((codes.shape[0], STEPS, THREADS), dtype=torch.int64, device=dev)

    # (row index, natural-K offset, low-half bit, high-half bit).
    slots = (
        (row0, k0 + 2 * t, 6, 15),
        (row0, k0 + 2 * t + 1, 22, 31),
        (row1, k0 + 2 * t, 3, 12),
        (row1, k0 + 2 * t + 1, 19, 28),
        (row0, k0 + 2 * t + 8, 0, 13),
        (row0, k0 + 2 * t + 9, 16, 29),
        (row1, k0 + 2 * t + 8, 9, 14),
        (row1, k0 + 2 * t + 9, 25, 30),
    )
    for rows, ks, value_bit, sign_bit in slots:
        c = codes[:, rows, ks].to(torch.int64)
        q |= ((c & 7) << value_bit) | ((c >> 3) << sign_bit)
    return _as_i32(q).contiguous()


def make_inputs(tiles: int, chunks: int, seed: int) -> tuple[torch.Tensor, ...]:
    """Create synthetic natural-order NVFP4 data with positive-normal E4M3 scales."""
    gen = torch.Generator(device="cuda")
    gen.manual_seed(seed)
    codes = torch.randint(0, 16, (tiles, TM, K), dtype=torch.uint8, device="cuda", generator=gen)
    choices = torch.tensor((0.25, 0.5, 1.0, 2.0), dtype=torch.float32, device="cuda")
    pick = torch.randint(0, choices.numel(), (tiles, TM, STEPS), dtype=torch.long,
                         device="cuda", generator=gen)
    scale_f = choices[pick]
    scale_u8 = scale_f.to(torch.float8_e4m3fn).view(torch.uint8).contiguous()
    q = pack_codes_natural(codes)
    gs = torch.linspace(0.75, 1.25, tiles, dtype=torch.float32, device="cuda")
    x = (torch.randn((chunks, TM, K), dtype=torch.float32, device="cuda", generator=gen) / 8).to(
        torch.bfloat16
    )
    return codes, scale_u8, q, gs, x


def wgmma_asm() -> str:
    nacc = TM // 2
    d = ",".join(f"%{i}" for i in range(nacc))
    a = ",".join(f"%{nacc + i}" for i in range(4))
    outputs = ",".join(f'"+f"(acc[{i}])' for i in range(nacc))
    return (
        f'asm volatile("{{\\n.reg .pred p;\\nsetp.ne.b32 p, %{nacc + 5}, 0;\\n'
        f'wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {{{d}}}, {{{a}}}, '
        f'%{nacc + 4}, p, 1, 1, 0;\\n}}\\n" : {outputs} : '
        f'"r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc), "r"(scale_d) : "memory");'
    )


CUDA_SRC = r"""
typedef unsigned int u32;
typedef unsigned long long u64;
typedef unsigned short u16;
struct alignas(16) U4 { u32 x, y, z, w; };
extern __shared__ __align__(1024) unsigned char smem[];

#define KDIM 4096
#define NVAL 64
#define NSTEPS 256
#define ATOM 8192
#define STAGE 65536
#define SCALE_BIAS_F 4194304.0f

__device__ __forceinline__ u32 smem_u32(const void* p) {
  u32 a;
  asm("{ .reg .u64 t; cvta.to.shared.u64 t, %1; cvt.u32.u64 %0, t; }" : "=r"(a) : "l"(p));
  return a;
}
__device__ __forceinline__ void cp_async16(u32 s, const void* g) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" :: "r"(s), "l"(g) : "memory");
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N>
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory"); }
__device__ __forceinline__ u32 prmt0(u32 a, u32 sel) {
  u32 d;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(0u), "r"(sel));
  return d;
}
__device__ __forceinline__ u32 bmul(u32 a, u32 b) {
  u32 d;
  asm("fma.rn.bf16x2 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(0x80008000u));
  return d;
}
__device__ __forceinline__ void mma16816(float* c, u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
               "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ u64 desc_sw128(u32 saddr) {
  return (u64)((saddr & 0x3FFFF) >> 4) | ((u64)1 << 16) |
         ((u64)(1024 >> 4) << 32) | ((u64)1 << 62);
}
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N>
__device__ __forceinline__ void wg_wait() {
  asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory");
}
__device__ __forceinline__ void wgmma64(float* acc, u32 a0, u32 a1, u32 a2, u32 a3, u64 desc) {
  const u32 scale_d = 1u;
  WGMMA
}
__device__ __forceinline__ void dq(u32 q, u32 s_lo, u32 s_hi,
                                    u32& a0, u32& a1, u32& a2, u32& a3) {
  a0 = bmul(q & 0x81C081C0u, s_lo);
  a1 = bmul((q << 3) & 0x81C081C0u, s_hi);
  a2 = bmul(((q << 6) & 0x01C001C0u) | ((q << 2) & 0x80008000u), s_lo);
  a3 = bmul(((q >> 3) & 0x01C001C0u) | ((q << 1) & 0x80008000u), s_hi);
}
__device__ __forceinline__ void scales_for(const unsigned char* sf, int tile, int warp,
                                            int g, int step, u32& s_lo, u32& s_hi) {
  const int row = 16 * warp + g;
  const u32 sw = (u32)sf[((tile * NVAL + row) * NSTEPS) + step] |
                 ((u32)sf[((tile * NVAL + row + 8) * NSTEPS) + step] << 8);
  s_lo = prmt0(sw, 0x4040u) * 16u + 0x70007000u;
  s_hi = prmt0(sw, 0x4141u) * 16u + 0x70007000u;
}
__device__ __forceinline__ void stage_x(const u16* x, u32 sb, int tid, int stage,
                                         int chunk, int sg) {
  const u16* xb = x + (size_t)chunk * NVAL * KDIM;
  for (int ci = tid; ci < NVAL * 64; ci += 128) {
    const int row = ci >> 6;
    const int c16 = ci & 63;
    const int atom = c16 >> 3;
    const int ch = c16 & 7;
    const u32 dst = sb + stage * STAGE + atom * ATOM + row * 128 + ((ch ^ (row & 7)) << 4);
    cp_async16(dst, xb + (size_t)row * KDIM + sg * 512 + c16 * 8);
  }
}
__device__ __forceinline__ void store_fragment(float* out, const float* acc, float mul,
                                                int warp, int g, int t) {
#pragma unroll
  for (int n = 0; n < 8; ++n) {
    const int c = 8 * n + 2 * t;
    out[(16 * warp + g) * NVAL + c] = acc[4 * n] * mul;
    out[(16 * warp + g) * NVAL + c + 1] = acc[4 * n + 1] * mul;
    out[(16 * warp + g + 8) * NVAL + c] = acc[4 * n + 2] * mul;
    out[(16 * warp + g + 8) * NVAL + c + 1] = acc[4 * n + 3] * mul;
  }
}

extern "C" __global__ void __launch_bounds__(128) wgmma_nvfp4(
    const u32* __restrict__ wq, const unsigned char* __restrict__ sf,
    const float* __restrict__ gs, const u16* __restrict__ x, float* __restrict__ out,
    int tiles, int chunks) {
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int g = lane >> 2, t = lane & 3;
  const int tile = blockIdx.x % tiles;
  const int chunk = (blockIdx.x / tiles) % chunks;
  const u32 sb = smem_u32(smem);
  float acc[32];
#pragma unroll
  for (int i = 0; i < 32; ++i) acc[i] = 0.f;

  stage_x(x, sb, tid, 0, chunk, 0);
  cp_commit();
#pragma unroll 1
  for (int sg = 0; sg < 8; ++sg) {
    cp_wait<0>();
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    __syncthreads();
    if (sg + 1 < 8) {
      stage_x(x, sb, tid, (sg + 1) & 1, chunk, sg + 1);
      cp_commit();
    }
#pragma unroll
    for (int d = 0; d < 8; ++d) {
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int step = sg * 32 + d * 4 + j;
        const u32 q = wq[((size_t)tile * NSTEPS + step) * 128 + tid];
        u32 s_lo, s_hi, a0, a1, a2, a3;
        scales_for(sf, tile, warp, g, step, s_lo, s_hi);
        dq(q, s_lo, s_hi, a0, a1, a2, a3);
        wg_wait<1>();
        wg_fence();
        const u64 desc = desc_sw128(sb + (sg & 1) * STAGE + d * ATOM + 32 * j);
        wgmma64(acc, a0, a1, a2, a3, desc);
        wg_commit();
      }
    }
    wg_wait<0>();
    __syncthreads();
  }
  store_fragment(out + (size_t)blockIdx.x * NVAL * NVAL, acc, gs[tile] * SCALE_BIAS_F,
                 warp, g, t);
}

extern "C" __global__ void __launch_bounds__(128) mma_nvfp4(
    const u32* __restrict__ wq, const unsigned char* __restrict__ sf,
    const float* __restrict__ gs, const u16* __restrict__ x, float* __restrict__ out,
    int tiles, int chunks) {
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int g = lane >> 2, t = lane & 3;
  const int tile = blockIdx.x % tiles;
  const int chunk = (blockIdx.x / tiles) % chunks;
  const u32 sb = smem_u32(smem);
  float acc[32];
#pragma unroll
  for (int i = 0; i < 32; ++i) acc[i] = 0.f;

  stage_x(x, sb, tid, 0, chunk, 0);
  cp_commit();
#pragma unroll 1
  for (int sg = 0; sg < 8; ++sg) {
    cp_wait<0>();
    __syncthreads();
    if (sg + 1 < 8) {
      stage_x(x, sb, tid, (sg + 1) & 1, chunk, sg + 1);
      cp_commit();
    }
#pragma unroll
    for (int d = 0; d < 8; ++d) {
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int step = sg * 32 + d * 4 + j;
        const u32 q = wq[((size_t)tile * NSTEPS + step) * 128 + tid];
        u32 s_lo, s_hi, a0, a1, a2, a3;
        scales_for(sf, tile, warp, g, step, s_lo, s_hi);
        dq(q, s_lo, s_hi, a0, a1, a2, a3);
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
          const int row = 8 * nt + g;
          const unsigned char* rb = smem + (sg & 1) * STAGE + d * ATOM + row * 128;
          const u32 b0 = *(const u32*)(rb + (((2 * j) ^ (row & 7)) << 4) + 4 * t);
          const u32 b1 = *(const u32*)(rb + (((2 * j + 1) ^ (row & 7)) << 4) + 4 * t);
          mma16816(acc + 4 * nt, a0, a1, a2, a3, b0, b1);
        }
      }
    }
    __syncthreads();
  }
  store_fragment(out + (size_t)blockIdx.x * NVAL * NVAL, acc, gs[tile] * SCALE_BIAS_F,
                 warp, g, t);
}
"""


class Kernels:
    def __init__(self) -> None:
        src = CUDA_SRC.replace("WGMMA", wgmma_asm())
        self.mod = cp.RawModule(code=src, options=("--std=c++17", "-arch=sm_90a"))
        self.wgmma = self.mod.get_function("wgmma_nvfp4")
        self.mma = self.mod.get_function("mma_nvfp4")
        for fn in (self.wgmma, self.mma):
            fn.max_dynamic_shared_size_bytes = SMEM_BYTES

    @staticmethod
    def attrs(fn: cp.RawKernel) -> dict[str, int]:
        attrs = fn.attributes
        return {
            "num_regs": int(attrs.get("num_regs", fn.num_regs)),
            "local_size_bytes": int(attrs.get("local_size_bytes", -1)),
            "shared_size_bytes": int(attrs.get("shared_size_bytes", -1)),
            "max_dynamic_shared_size_bytes": int(attrs.get("max_dynamic_shared_size_bytes", -1)),
        }

    @staticmethod
    def launch(fn: cp.RawKernel, q: torch.Tensor, sf: torch.Tensor, gs: torch.Tensor,
               x: torch.Tensor, out: torch.Tensor, items: int) -> None:
        args = (
            np.uint64(q.data_ptr()), np.uint64(sf.data_ptr()), np.uint64(gs.data_ptr()),
            np.uint64(x.data_ptr()), np.uint64(out.data_ptr()), np.int32(q.shape[0]),
            np.int32(x.shape[0]),
        )
        with cp.cuda.ExternalStream(torch.cuda.current_stream().cuda_stream):
            fn((items,), (THREADS,), args, shared_mem=SMEM_BYTES)


def relative_l2(got: torch.Tensor, ref: torch.Tensor) -> float:
    return float((got.float() - ref.float()).norm() / ref.float().norm())


def correctness(kernels: Kernels) -> None:
    codes, sf, q, gs, x = make_inputs(1, 1, seed=20261024)
    out_w = torch.empty((1, TM, TM), dtype=torch.float32, device="cuda")
    out_m = torch.empty_like(out_w)
    kernels.launch(kernels.wgmma, q, sf, gs, x, out_w, 1)
    kernels.launch(kernels.mma, q, sf, gs, x, out_m, 1)
    torch.cuda.synchronize()

    e2m1 = torch.tensor((0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
                         -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0),
                        dtype=torch.float32, device="cuda")
    scales = sf.view(torch.float8_e4m3fn).float().repeat_interleave(16, dim=-1)
    w_bf16 = (e2m1[codes.long()] * scales).to(torch.bfloat16)
    ref = (w_bf16[0].float() @ x[0].float().T) * gs[0]
    err_w = relative_l2(out_w[0], ref)
    err_m = relative_l2(out_m[0], ref)
    err_pair = relative_l2(out_w, out_m)
    aw, am = kernels.attrs(kernels.wgmma), kernels.attrs(kernels.mma)
    print(f"OKC| attrs wgmma={aw} mma={am}")
    print(f"OKC| correctness wgmma={err_w:.3e} mma={err_m:.3e} pair={err_pair:.3e}")
    ok = (err_w <= 3e-3 and err_m <= 3e-3 and err_pair <= 1e-5 and
          aw["local_size_bytes"] == 0 and am["local_size_bytes"] == 0)
    if not ok:
        print("OKC| correctness FAILED")
        print("OKC| wgmma[:2,:8]", out_w[0, :2, :8].tolist())
        print("OKC| mma[:2,:8]", out_m[0, :2, :8].tolist())
        print("OKC| ref[:2,:8]", ref[:2, :8].tolist())
        raise SystemExit(2)
    print("OKC| correctness PASSED")


def timing(kernels: Kernels, tiles: int, chunks: int, items: int, reps: int) -> None:
    _, sf, q, gs, x = make_inputs(tiles, chunks, seed=20261025)
    out_w = torch.empty((items, TM, TM), dtype=torch.float32, device="cuda")
    out_m = torch.empty_like(out_w)
    flush = torch.empty(512 * 1024 * 1024, dtype=torch.uint8, device="cuda")

    for _ in range(2):
        kernels.launch(kernels.wgmma, q, sf, gs, x, out_w, items)
        kernels.launch(kernels.mma, q, sf, gs, x, out_m, items)
    torch.cuda.synchronize()
    err_pair = relative_l2(out_w, out_m)

    samples: dict[str, list[float]] = {"wgmma": [], "mma": []}
    fns = {"wgmma": (kernels.wgmma, out_w), "mma": (kernels.mma, out_m)}
    for rep in range(reps):
        order = ("wgmma", "mma") if rep % 2 == 0 else ("mma", "wgmma")
        for name in order:
            fn, out = fns[name]
            flush.add_(1)
            begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            begin.record()
            kernels.launch(fn, q, sf, gs, x, out, items)
            end.record()
            end.synchronize()
            samples[name].append(begin.elapsed_time(end) * 1000.0)
    med_w = statistics.median(samples["wgmma"])
    med_m = statistics.median(samples["mma"])
    speedup = med_m / med_w
    aw, am = kernels.attrs(kernels.wgmma), kernels.attrs(kernels.mma)
    print(f"OKC| timing tiles={tiles} chunks={chunks} items={items} reps={reps} pair={err_pair:.3e}")
    print(f"OKC| wgmma_us={med_w:.2f} samples={[round(v, 2) for v in samples['wgmma']]}")
    print(f"OKC| mma_us={med_m:.2f} samples={[round(v, 2) for v in samples['mma']]}")
    print(f"OKC| speedup={speedup:.4f}x attrs wgmma={aw} mma={am}")
    ok = (err_pair <= 1e-5 and speedup >= 1.10 and aw["local_size_bytes"] == 0 and
          am["local_size_bytes"] == 0)
    print(f"OKC| timing {'PASSED' if ok else 'FAILED'}")
    if not ok:
        raise SystemExit(3)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("correctness", "timing"), required=True)
    parser.add_argument("--tiles", type=int, default=512)
    parser.add_argument("--chunks", type=int, default=18)
    parser.add_argument("--items", type=int, default=2304)
    parser.add_argument("--reps", type=int, default=9)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required")
    torch.manual_seed(0)
    kernels = Kernels()
    if args.phase == "correctness":
        correctness(kernels)
    else:
        timing(kernels, args.tiles, args.chunks, args.items, args.reps)


if __name__ == "__main__":
    main()
