"""H23 lossless five-bit scale stream for the incumbent family-M kernels.

This is a development-only overlay: the active submission stays byte-identical to E04.  It compiles
the incumbent CUDA translation unit plus two additional merged kernels, and it packs the already
permuted E4M3 scale packets without changing the E2M1 code layout or any arithmetic.
"""

from __future__ import annotations

import os
import sys
import time

import torch


PROBLEM = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if PROBLEM not in sys.path:
    sys.path.insert(0, PROBLEM)
import submission as base  # noqa: E402


EXTRA_CUDA = r"""
__device__ __forceinline__ u32 s5_ld32(const void* p) {
  u32 v;
  asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
}
__device__ __forceinline__ u16 s5_ld16(const void* p) {
  u16 v;
  asm volatile("ld.global.nc.u16 %0, [%1];" : "=h"(v) : "l"(p));
  return v;
}

// A group has 32 lane packets.  Bytes [0,256) contain two aligned u32 per lane and bytes
// [256,320) contain one aligned u16 per lane.  The warp reads one exception mask.  A flagged
// packet is loaded verbatim from the sparse side stream; all other bytes are low-five-bit E4M3
// codes whose high bits are 0b011.
__device__ __forceinline__ U4 s5_packet(
    const unsigned char* __restrict__ blob, int ntiles, size_t group_idx, int lane) {
  const size_t ngroups = (size_t)32 * ntiles * 8;
  const unsigned char* group = blob + group_idx * 320;
  const u32* masks = (const u32*)(blob + ngroups * 320);
  const u32* offsets = masks + ngroups;
  const U4* exceptions = (const U4*)(offsets + ngroups);
  const unsigned char* p = group + lane * 8;
  const u32 a = s5_ld32(p);
  const u32 b = s5_ld32(p + 4);
  const u32 c = (u32)s5_ld16(group + 256 + lane * 2);
  u32 mask = lane == 0 ? s5_ld32(masks + group_idx) : 0u;
  mask = __shfl_sync(FULL, mask, 0);
  if (mask & (1u << lane)) {
    const u32 rank = __popc(mask & ((1u << lane) - 1u));
    const u32 off = s5_ld32(offsets + group_idx);
    return ld_nc(exceptions + off + rank);
  }

  const u32 i0  = (a >>  0) & 31u;
  const u32 i1  = (a >>  5) & 31u;
  const u32 i2  = (a >> 10) & 31u;
  const u32 i3  = (a >> 15) & 31u;
  const u32 i4  = (a >> 20) & 31u;
  const u32 i5  = (a >> 25) & 31u;
  const u32 i6  = ((a >> 30) | (b << 2)) & 31u;
  const u32 i7  = (b >>  3) & 31u;
  const u32 i8  = (b >>  8) & 31u;
  const u32 i9  = (b >> 13) & 31u;
  const u32 i10 = (b >> 18) & 31u;
  const u32 i11 = (b >> 23) & 31u;
  const u32 i12 = ((b >> 28) | (c << 4)) & 31u;
  const u32 i13 = (c >>  1) & 31u;
  const u32 i14 = (c >>  6) & 31u;
  const u32 i15 = (c >> 11) & 31u;
  U4 out;
  out.x = (i0 | (i1 << 8) | (i2 << 16) | (i3 << 24)) + 0x60606060u;
  out.y = (i4 | (i5 << 8) | (i6 << 16) | (i7 << 24)) + 0x60606060u;
  out.z = (i8 | (i9 << 8) | (i10 << 16) | (i11 << 24)) + 0x60606060u;
  out.w = (i12 | (i13 << 8) | (i14 << 16) | (i15 << 24)) + 0x60606060u;
  return out;
}

template <int MODE, int NT, int R>
__device__ __forceinline__ void s5_item(
    const U4* __restrict__ wq, const unsigned char* __restrict__ wsf, float gs,
    const u16* __restrict__ src, int ntiles,
    int e, int tgi, int col0, int ce, const int* __restrict__ lst,
    u16* __restrict__ inter, float* __restrict__ yout, float* __restrict__ ss,
    const float* __restrict__ nw1, const int* dep, int need) {
  constexpr int TM = NT * 8;
  constexpr int TPC = 4 * R;
  constexpr int RS = 1040;
  constexpr int STAGE = TM * RS;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int g = lane >> 2, t = lane & 3;
  char* smem = (char*)dsmem;
  int* rowoff = (int*)(smem + 3 * STAGE);
  const u32 sb = smem_u32(smem);
  const int ntl = min(NT, (ce - col0 + 7) >> 3);

  const int tile0 = tgi * TPC + warp * R;
  const U4* wp[R];
  size_t sgi[R];
  const char* wbase[R];
#pragma unroll
  for (int r = 0; r < R; ++r) {
    const size_t tix = (size_t)e * ntiles + tile0 + r;
    wp[r] = wq + tix * (64 * 32) + lane;
    sgi[r] = tix * 8;
    wbase[r] = (const char*)(wq + tix * (64 * 32));
    if (lane < 20) prefetch_l2(wsf + sgi[r] * 320 + lane * 128);
    prefetch_l2(wbase[r] + 4096 + lane * 128);
  }
  U4 wb[8][R];
#pragma unroll
  for (int d = 0; d < 8; ++d) {
#pragma unroll
    for (int r = 0; r < R; ++r) wb[d][r] = ld_stream(wp[r] + d * 32);
  }
  if (dep != nullptr) {
    if (tid == 0) {
      while (ld_acquire(dep) < need) asm volatile("nanosleep.u32 128;");
    }
  }
  if (tid < TM) {
    const int idx = min(col0 + tid, ce - 1);
    const int pidx = lst[idx];
    rowoff[tid] = (MODE == 1) ? (pidx >> 3) : pidx;
  }
  __syncthreads();
  u32 goff[4 * NT];
#pragma unroll
  for (int j = 0; j < 4 * NT; ++j) {
    if (j < 4 * ntl) goff[j] = (u32)rowoff[(tid >> 6) + 2 * j] * 4096u + (tid & 63) * 8;
  }
  const u32 sdst = sb + (tid >> 6) * RS + (tid & 63) * 16;
#pragma unroll
  for (int j = 0; j < 4 * NT; ++j) {
    if (j < 4 * ntl) cp_async16(sdst + 2 * j * RS, src + goff[j]);
  }
  cp_commit();
#pragma unroll
  for (int j = 0; j < 4 * NT; ++j) {
    if (j < 4 * ntl) cp_async16(sdst + STAGE + 2 * j * RS, src + goff[j] + 512);
  }
  cp_commit();

  U4 sc[R];
#pragma unroll
  for (int r = 0; r < R; ++r) sc[r] = s5_packet(wsf, ntiles, sgi[r], lane);
  float acc[R][NT][4];
#pragma unroll
  for (int r = 0; r < R; ++r) {
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
      acc[r][nt][0] = 0.f; acc[r][nt][1] = 0.f; acc[r][nt][2] = 0.f; acc[r][nt][3] = 0.f;
    }
  }

#pragma unroll 1
  for (int sg = 0; sg < 8; ++sg) {
    cp_wait<1>();
    __syncthreads();
    if (sg + 2 < 8) {
      const u32 sd = sdst + ((sg + 2) % 3) * STAGE;
#pragma unroll
      for (int j = 0; j < 4 * NT; ++j) {
        if (j < 4 * ntl) cp_async16(sd + 2 * j * RS, src + goff[j] + (sg + 2) * 512);
      }
#pragma unroll
      for (int r = 0; r < R; ++r) prefetch_l2(wbase[r] + (sg + 2) * 4096 + lane * 128);
    }
    cp_commit();
    U4 scn[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
      scn[r] = sc[r];
      if (sg + 1 < 8)
        scn[r] = s5_packet(wsf, ntiles, sgi[r] + sg + 1, lane);
    }
    const char* xst = smem + (sg % 3) * STAGE + g * RS + 32 * t;
#pragma unroll
    for (int d = 0; d < 8; ++d) {
      const int grp = sg * 8 + d;
      U4 xc[NT][2];
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) {
        if (nt < ntl) {
          const char* rp = xst + nt * 8 * RS + d * 128;
          xc[nt][0] = *(const U4*)rp;
          xc[nt][1] = *(const U4*)(rp + 16);
        }
      }
#pragma unroll
      for (int r = 0; r < R; ++r) {
        const U4 w = wb[d][r];
        if (sg < 7) wb[d][r] = ld_stream(wp[r] + (grp + 8) * 32);
        u32 s_lo, s_hi;
        group_scales(sc[r], d, s_lo, s_hi);
        group_mma<NT>(acc[r], w, s_lo, s_hi, xc, ntl);
      }
    }
#pragma unroll
    for (int r = 0; r < R; ++r) sc[r] = scn[r];
  }
  __syncthreads();
#pragma unroll
  for (int r = 0; r < R; ++r)
    epilogue<MODE, NT>(acc[r], ntl, col0, ce, lst, tile0 + r, gs, g, t, inter, yout, ss, nw1);
}

template <int NT, int R>
__device__ __forceinline__ void gemm_s5(
    const U4* __restrict__ w1q, const unsigned char* __restrict__ w1s, const float* __restrict__ g1s,
    const U4* __restrict__ w2q, const unsigned char* __restrict__ w2s, const float* __restrict__ g2s,
    const u16* __restrict__ x, const int* __restrict__ cnt, const int* __restrict__ list,
    int M, u16* __restrict__ inter, float* __restrict__ yout, float* __restrict__ ss,
    const float* __restrict__ nw1, int* __restrict__ done, int maxch) {
  constexpr int TM = NT * 8;
  constexpr int TPC = 4 * R;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  griddep_wait();
  griddep_launch();
  const int c = ld_cg(cnt + lane);
  int nch, items1, pre1, total1, items2, pre2, total2;
  item_prefix(c, TM, 512 / TPC, lane, nch, items1, pre1, total1);
  item_prefix(c, TM, 256 / TPC, lane, nch, items2, pre2, total2);
  for (int item = blockIdx.x; item < total1 + total2; item += gridDim.x) {
    const bool first = item < total1;
    const int it = first ? item : item - total1;
    const int pre = first ? pre1 : pre2;
    const int items = first ? items1 : items2;
    const int e = __popc(__ballot_sync(FULL, pre <= it));
    const int local = it - __shfl_sync(FULL, pre - items, e);
    const int ne = __shfl_sync(FULL, nch, e);
    const int ce = __shfl_sync(FULL, c, e);
    const int tgi = local / ne;
    const int chunk = local - tgi * ne;
    const int col0 = chunk * TM;
    const int* lst = list + (size_t)e * M;
    int* dp = done + e * maxch + chunk;
    if (first) {
      s5_item<1, NT, R>(w1q, w1s, g1s[e], x, 512, e, tgi, col0, ce, lst,
                         inter, yout, ss, nw1, nullptr, 0);
      __threadfence();
      __syncthreads();
      if (tid == 0) atomicAdd(dp, 1);
    } else {
      s5_item<2, NT, R>(w2q, w2s, g2s[e], inter, 256, e, tgi, col0, ce, lst,
                         inter, yout, ss, nw1, dp, 512 / TPC);
    }
  }
  cp_wait<0>();
}

#define DEF_S5(NT, R) \
  extern "C" __global__ void __launch_bounds__(128) s5_n##NT##_r##R( \
      const U4* __restrict__ w1q, const unsigned char* __restrict__ w1s, const float* __restrict__ g1s, \
      const U4* __restrict__ w2q, const unsigned char* __restrict__ w2s, const float* __restrict__ g2s, \
      const u16* __restrict__ x, const int* __restrict__ cnt, \
      const int* __restrict__ list, int M, u16* __restrict__ inter, float* __restrict__ yout, \
      float* __restrict__ ss, const float* __restrict__ nw1, int* __restrict__ done, int maxch) { \
    gemm_s5<NT, R>(w1q, w1s, g1s, w2q, w2s, g2s, \
                    x, cnt, list, M, inter, yout, ss, nw1, done, maxch); }
DEF_S5(1, 1)
DEF_S5(2, 1)
"""


def pack_scale5(scales: torch.Tensor) -> dict[str, torch.Tensor | int]:
    """Losslessly pack [E,T,8,32,16] uint8 scale packets into the fixed H23 layout."""
    if scales.dtype != torch.uint8 or scales.ndim != 5 or scales.shape[-2:] != (32, 16):
        raise ValueError(f"unexpected scale layout: {scales.dtype} {tuple(scales.shape)}")
    low = scales & 31
    packet = torch.zeros((*scales.shape[:-1], 10), dtype=torch.uint8, device=scales.device)
    for i in range(16):
        bit = 5 * i
        byte = bit >> 3
        shift = bit & 7
        packet[..., byte] |= low[..., i] << shift
        if shift > 3:
            packet[..., byte + 1] |= low[..., i] >> (8 - shift)

    prefix = scales.shape[:-3]
    first = packet[..., :8].reshape(*prefix, 8, 32 * 8)
    last = packet[..., 8:].reshape(*prefix, 8, 32 * 2)
    main = torch.cat((first, last), dim=-1).contiguous()

    bad = ((scales < 96) | (scales > 126)).any(dim=-1)
    powers = (torch.ones(32, dtype=torch.int64, device=scales.device)
              << torch.arange(32, dtype=torch.int64, device=scales.device))
    masks = (bad.to(torch.int64) * powers).sum(dim=-1).to(torch.int32).contiguous()
    counts = bad.sum(dim=-1, dtype=torch.int64)
    flat_counts = counts.reshape(-1)
    offsets = (flat_counts.cumsum(0) - flat_counts).to(torch.int32).reshape_as(counts).contiguous()
    exceptions = scales[bad].contiguous()
    nex = int(exceptions.shape[0])
    if nex == 0:
        exceptions = torch.zeros((1, 16), dtype=torch.uint8, device=scales.device)
    blob = torch.cat((main.reshape(-1), masks.view(torch.uint8).reshape(-1),
                      offsets.view(torch.uint8).reshape(-1), exceptions.reshape(-1))).contiguous()
    return {"main": main, "masks": masks, "offsets": offsets, "exceptions": exceptions,
            "blob": blob, "exception_packets": nex}


def unpack_scale5(codec: dict[str, torch.Tensor | int]) -> torch.Tensor:
    """Reference decoder used only by the probe's byte-exact preparation gate."""
    main = codec["main"]
    masks = codec["masks"]
    exceptions = codec["exceptions"]
    assert isinstance(main, torch.Tensor) and isinstance(masks, torch.Tensor)
    assert isinstance(exceptions, torch.Tensor)
    prefix = main.shape[:-1]
    packet = torch.cat((main[..., :256].reshape(*prefix, 32, 8),
                        main[..., 256:].reshape(*prefix, 32, 2)), dim=-1)
    out = torch.empty((*packet.shape[:-1], 16), dtype=torch.uint8, device=packet.device)
    p = packet.to(torch.int32)
    for i in range(16):
        bit = 5 * i
        byte = bit >> 3
        shift = bit & 7
        value = p[..., byte] >> shift
        if shift > 3:
            value |= p[..., byte + 1] << (8 - shift)
        out[..., i] = ((value & 31) + 96).to(torch.uint8)
    bad = torch.stack([((masks.to(torch.int64) >> lane) & 1).bool() for lane in range(32)], dim=-1)
    nex = int(codec["exception_packets"])
    if nex:
        out[bad] = exceptions[:nex]
    return out


class Kernels5:
    def __init__(self):
        import cupy as cp

        self.cp = cp
        t0 = time.time()
        self.mod = cp.RawModule(code=base.CUDA_SRC + EXTRA_CUDA, options=("--std=c++17",))
        self.fn = {name: self.mod.get_function(name) for name in ("s5_n1_r1", "s5_n2_r1")}
        for nt in (1, 2):
            smem = base._smem_bytes(("b", nt, 1, 1))
            if smem > 48 * 1024:
                self.fn[f"s5_n{nt}_r1"].max_dynamic_shared_size_bytes = smem
        self.compile_s = time.time() - t0

    def occupancy(self, name: str, smem: int) -> int:
        try:
            return int(self.cp.cuda.driver.occupancyMaxActiveBlocksPerMultiprocessor(
                base._fptr(self.fn[name]), 128, smem))
        except Exception:  # noqa: BLE001
            return -1

    def launch(self, name: str, grid: int, args: tuple, smem: int) -> None:
        stream = torch.cuda.current_stream().cuda_stream
        with self.cp.cuda.ExternalStream(stream):
            self.fn[name]((grid,), (128,), args, shared_mem=smem)


def launch_merged5(state: dict, kernels: Kernels5, codecs: dict, spec: tuple, inp: tuple, bufs: dict) -> None:
    _, nt, r, bps = spec
    if r != 1 or nt not in (1, 2):
        raise ValueError(f"H23 is fixed to NT=1/2,R=1: {spec}")
    m = inp[0].shape[0]
    smem = base._smem_bytes(("b", nt, r, 1))
    grid = base._merged_grid(state, nt, r, bps)
    c1, c2 = codecs["w13"], codecs["w2"]
    args = (
        base._p(state["w13q"]), base._p(c1["blob"]), base._p(state["g13"]),
        base._p(state["w2q"]), base._p(c2["blob"]), base._p(state["g2"]),
        base._p(inp[0]), base._p(bufs["cnt"]), base._p(bufs["lst"]), base._i(m), base._p(bufs["inter"]),
        base._p(bufs["y"]), base._p(bufs["ss"]), base._p(state["nw1"]), base._p(bufs["done"]),
        base._i(bufs["ndone"] // base.N_LOCAL),
    )
    kernels.launch(f"s5_n{nt}_r{r}", grid, args, smem)


def resource(kernels: Kernels5, nt: int) -> dict[str, int]:
    name = f"s5_n{nt}_r1"
    fn = kernels.fn[name]
    attrs = fn.attributes
    smem = base._smem_bytes(("b", nt, 1, 1))
    return {
        "registers": int(attrs.get("num_regs", -1)),
        "local": int(attrs.get("local_size_bytes", -1)),
        "static_shared": int(attrs.get("shared_size_bytes", -1)),
        "dynamic_shared": smem,
        "occupancy": kernels.occupancy(name, smem),
    }


def allocation_bytes(codec: dict[str, torch.Tensor | int]) -> dict[str, int]:
    def nbytes(name: str) -> int:
        value = codec[name]
        assert isinstance(value, torch.Tensor)
        return value.numel() * value.element_size()

    return {name: nbytes(name) for name in ("main", "masks", "offsets", "exceptions")}
