"""H21 fixed hot-expert m64n32 WGMMA GEMM1 extension.

This is a development-only stage gate layered over the immutable E04 implementation.  Cold
experts (route count <= 16) retain exact b214 math; hot experts use two aligned warpgroups per
CTA and share a two-stage 32-token X ring.  Nothing in this module is wired into submission.py.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import torch


HERE = Path(__file__).resolve().parent
E04_PATH = HERE / "submission_e04.py"
_spec = importlib.util.spec_from_file_location("moe_h21_e04", E04_PATH)
base = importlib.util.module_from_spec(_spec)
assert _spec.loader is not None
_spec.loader.exec_module(base)
base.TUNE = False

N_RAW_TILES = 128
N_STEPS = 256
WG_THREADS = 128
THREADS = 256
HOT_THRESHOLD = 16
HOT_TM = 32
X_STAGE_BYTES = HOT_TM * 512 * 2
X_STAGES = 2
ROWOFF_BYTES = HOT_TM * 4
HOT_SMEM_BYTES = X_STAGES * X_STAGE_BYTES + ROWOFF_BYTES
COLD_SMEM_BYTES = base._smem_bytes(("b", 2, 1, 1))


def _wgmma32_asm() -> str:
    nacc = HOT_TM // 2
    dst = ",".join(f"%{i}" for i in range(nacc))
    areg = ",".join(f"%{nacc + i}" for i in range(4))
    outputs = ",".join(f'"+f"(acc[{i}])' for i in range(nacc))
    return (
        f'asm volatile("{{\\n.reg .pred p;\\nsetp.ne.b32 p, %{nacc + 5}, 0;\\n'
        f'wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 '
        f'{{{dst}}}, {{{areg}}}, %{nacc + 4}, p, 1, 1, 0;\\n}}\\n" '
        f': {outputs} : "r"(a0), "r"(a1), "r"(a2), "r"(a3), '
        '"l"(desc), "r"(scale_d) : "memory");'
    )


EXTRA_CUDA = r"""
typedef unsigned long long h21_u64;

#define H21_RAW_TILES 128
#define H21_STEPS 256
#define H21_HOT_TM 32
#define H21_X_ATOM 4096
#define H21_X_STAGE 32768
#define H21_X_BYTES 65536

__device__ __forceinline__ h21_u64 h21_desc_sw128(u32 saddr) {
  return (h21_u64)((saddr & 0x3FFFF) >> 4) | ((h21_u64)1 << 16) |
         ((h21_u64)(1024 >> 4) << 32) | ((h21_u64)1 << 62);
}
template <int N> __device__ __forceinline__ void h21_wg_wait() {
  asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory");
}
__device__ __forceinline__ void h21_wgmma32(
    float* acc, u32 a0, u32 a1, u32 a2, u32 a3, h21_u64 desc) {
  const u32 scale_d = 1u;
  H21_WGMMA32
}
__device__ __forceinline__ void h21_decode(
    u32 q, u32 s_lo, u32 s_hi, u32& a0, u32& a1, u32& a2, u32& a3) {
  a0 = bmul(q & 0x81C081C0u, s_lo);
  a1 = bmul((q << 3) & 0x81C081C0u, s_hi);
  a2 = bmul(((q << 6) & 0x01C001C0u) | ((q << 2) & 0x80008000u), s_lo);
  a3 = bmul(((q >> 3) & 0x01C001C0u) | ((q << 1) & 0x80008000u), s_hi);
}
__device__ __forceinline__ void h21_scales(
    const unsigned char* sf, int e, int tile, int warp, int g, int step,
    u32& s_lo, u32& s_hi) {
  const int row = 16 * warp + g;
  const size_t b = (((size_t)e * H21_RAW_TILES + tile) * 64 + row) * H21_STEPS + step;
  const u32 sw = (u32)sf[b] | ((u32)sf[b + 8 * H21_STEPS] << 8);
  s_lo = prmt0(sw, 0x4040u) * 16u + 0x70007000u;
  s_hi = prmt0(sw, 0x4141u) * 16u + 0x70007000u;
}
__device__ __forceinline__ void h21_issue_x(
    const u16* src, const int* rowoff, u32 sb, int tid, int stage, int sg) {
  for (int ci = tid; ci < H21_HOT_TM * 64; ci += 256) {
    const int row = ci >> 6;
    const int c16 = ci & 63;
    const int atom = c16 >> 3;
    const int ch = c16 & 7;
    const int token = rowoff[row];
    const u32 dst = sb + stage * H21_X_STAGE + atom * H21_X_ATOM +
                    row * 128 + ((ch ^ (row & 7)) << 4);
    cp_async16(dst, src + (size_t)token * 4096 + sg * 512 + c16 * 8);
  }
}

// Exact family-B n2/r1 for cold experts only.  The math and epilogue are inherited from E04;
// only the per-expert item prefix masks counts above the fixed threshold.
extern "C" __global__ void __launch_bounds__(128) h21_cold_b214(GEMM_PARAMS) {
  const int lane = threadIdx.x & 31;
  griddep_wait();
  griddep_launch();
  const int raw_c = ld_cg(cnt + lane);
  const int c = raw_c <= 16 ? raw_c : 0;
  int nch, items, pre, total;
  item_prefix(c, 16, ntiles / 4, lane, nch, items, pre, total);
  for (int item = blockIdx.x; item < total; item += gridDim.x) {
    const int e = __popc(__ballot_sync(FULL, pre <= item));
    const int local = item - __shfl_sync(FULL, pre - items, e);
    const int ne = __shfl_sync(FULL, nch, e);
    const int ce = __shfl_sync(FULL, c, e);
    const int tgi = local / ne;
    const int col0 = (local - tgi * ne) * 16;
    b_item<1, 2, 1>(wq, wsf, gsc[e], src, ntiles, e, tgi, col0, ce,
                    list + (size_t)e * M, inter, yout, ss, nw1, nullptr, 0);
  }
  cp_wait<0>();
}

extern "C" __global__ void __launch_bounds__(256) h21_hot_wgmma(
    const u32* __restrict__ wq, const unsigned char* __restrict__ wsf,
    const float* __restrict__ gsc, const u16* __restrict__ src,
    const int* __restrict__ cnt, const int* __restrict__ list, int M,
    u16* __restrict__ inter) {
  const int tid = threadIdx.x;
  const int wg = tid >> 7;
  const int wtid = tid & 127;
  const int lane = wtid & 31;
  const int warp = wtid >> 5;
  const int g = lane >> 2;
  const int t = lane & 3;

  const int raw_c = ld_cg(cnt + (tid & 31));
  const int c = raw_c > 16 ? raw_c : 0;
  int nch = (c + 31) / 32;
  int items = nch * 64;
  int pre = items;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const int v = __shfl_up_sync(FULL, pre, o);
    if ((tid & 31) >= o) pre += v;
  }
  const int total = __shfl_sync(FULL, pre, 31);
  char* smem = (char*)dsmem;
  int* rowoff = (int*)(smem + H21_X_BYTES);
  const u32 sb = smem_u32(smem);

  for (int item = blockIdx.x; item < total; item += gridDim.x) {
    const int e = __popc(__ballot_sync(FULL, pre <= item));
    const int local = item - __shfl_sync(FULL, pre - items, e);
    const int ne = __shfl_sync(FULL, nch, e);
    const int ce = __shfl_sync(FULL, c, e);
    const int tgi = local / ne;
    const int chunk = local - tgi * ne;
    const int col0 = chunk * 32;
    const int tile = 2 * tgi + wg;
    const int* lst = list + (size_t)e * M;

    if (tid < 32) {
      const int idx = min(col0 + tid, ce - 1);
      rowoff[tid] = lst[idx] >> 3;
    }
    __syncthreads();

    float acc[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) acc[i] = 0.f;

    h21_issue_x(src, rowoff, sb, tid, 0, 0);
    cp_commit();
#pragma unroll 1
    for (int sg = 0; sg < 8; ++sg) {
      cp_wait<0>();
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      __syncthreads();
      if (sg + 1 < 8) {
        h21_issue_x(src, rowoff, sb, tid, (sg + 1) & 1, sg + 1);
        cp_commit();
      }
#pragma unroll
      for (int d = 0; d < 8; ++d) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const int step = sg * 32 + d * 4 + j;
          const size_t qi = (((size_t)e * H21_RAW_TILES + tile) * H21_STEPS + step) * 128 + wtid;
          const u32 q = wq[qi];
          u32 s_lo, s_hi, a0, a1, a2, a3;
          h21_scales(wsf, e, tile, warp, g, step, s_lo, s_hi);
          h21_decode(q, s_lo, s_hi, a0, a1, a2, a3);
          asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
          const h21_u64 desc = h21_desc_sw128(
              sb + (sg & 1) * H21_X_STAGE + d * H21_X_ATOM + 32 * j);
          h21_wgmma32(acc, a0, a1, a2, a3, desc);
        }
        asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
        h21_wg_wait<1>();
      }
      h21_wg_wait<0>();
      __syncthreads();
    }

    const float gs = gsc[e];
    const int channel = tile * 32 + warp * 8 + g;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const int c0 = 8 * q + 2 * t;
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int ri = col0 + c0 + h;
        if (ri < ce) {
          const int p = lst[ri];
          const float gate = acc[4 * q + h] * gs;
          const float up = acc[4 * q + 2 + h] * gs;
          inter[(size_t)p * 4096 + channel] = f2bf(gate / (1.f + __expf(-gate)) * up);
        }
      }
    }
    __syncthreads();
  }
}

extern "C" __global__ void __launch_bounds__(256) h21_residency(
    int* __restrict__ active, int* __restrict__ peak) {
  unsigned sm;
  asm("mov.u32 %0, %%smid;" : "=r"(sm));
  if (threadIdx.x == 0) {
    const int n = atomicAdd(active + sm, 1) + 1;
    atomicMax(peak + sm, n);
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    const unsigned long long begin = clock64();
    while (clock64() - begin < 2500000ull) asm volatile("nanosleep.u32 256;");
  }
  __syncthreads();
  if (threadIdx.x == 0) atomicSub(active + sm, 1);
}
"""


def _codes(packed: torch.Tensor) -> torch.Tensor:
    p = packed.to(torch.int64)
    return torch.stack((p & 15, p >> 4), dim=-1).reshape(p.shape[0], -1)


def _as_i32(x: torch.Tensor) -> torch.Tensor:
    return (x - ((x >> 31) & 1) * (1 << 32)).to(torch.int32)


def _pack_one_expert(w: torch.Tensor, sf: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Natural-K register-A pack with paired gate/up rows inside every warp fragment."""
    codes = _codes(w)
    dev = codes.device
    tau = torch.arange(N_RAW_TILES, device=dev, dtype=torch.long).view(-1, 1, 1)
    step = torch.arange(N_STEPS, device=dev, dtype=torch.long).view(1, -1, 1)
    tid = torch.arange(WG_THREADS, device=dev, dtype=torch.long).view(1, 1, -1)
    warp = tid >> 5
    lane = tid & 31
    g, t = lane >> 2, lane & 3
    channel = 32 * tau + 8 * warp + g
    gate = channel
    up = 4096 + channel
    k0 = 16 * step
    word = torch.zeros((N_RAW_TILES, N_STEPS, WG_THREADS), dtype=torch.int64, device=dev)
    slots = (
        (gate, k0 + 2 * t, 6, 15),
        (gate, k0 + 2 * t + 1, 22, 31),
        (up, k0 + 2 * t, 3, 12),
        (up, k0 + 2 * t + 1, 19, 28),
        (gate, k0 + 2 * t + 8, 0, 13),
        (gate, k0 + 2 * t + 9, 16, 29),
        (up, k0 + 2 * t + 8, 9, 14),
        (up, k0 + 2 * t + 9, 25, 30),
    )
    for rows, ks, value_bit, sign_bit in slots:
        code = codes[rows, ks]
        word |= ((code & 7) << value_bit) | ((code >> 3) << sign_bit)

    raw_row = torch.arange(64, device=dev, dtype=torch.long).view(1, 64)
    warp_r = raw_row >> 4
    local_r = raw_row & 15
    ch_r = 32 * torch.arange(N_RAW_TILES, device=dev, dtype=torch.long).view(-1, 1)
    ch_r = ch_r + 8 * warp_r + (local_r & 7)
    rows = ch_r + torch.where((local_r & 8) != 0, 4096, 0)
    natural_sf = sf.view(torch.uint8)[rows].contiguous()
    return _as_i32(word).contiguous(), natural_sf


def pack_w13(weights: dict) -> tuple[torch.Tensor, torch.Tensor]:
    dev = weights["w13"].device
    q = torch.empty((base.N_LOCAL, N_RAW_TILES, N_STEPS, WG_THREADS), dtype=torch.int32, device=dev)
    sf = torch.empty((base.N_LOCAL, N_RAW_TILES, 64, N_STEPS), dtype=torch.uint8, device=dev)
    for e in range(base.N_LOCAL):
        qe, se = _pack_one_expert(weights["w13"][e], weights["w13_sf"][e])
        q[e].copy_(qe)
        sf[e].copy_(se)
    return q, sf


def _fptr(fn) -> int:
    for obj in (fn, getattr(fn, "kernel", None)):
        ptr = getattr(obj, "ptr", None)
        if ptr is not None:
            return int(ptr)
    raise AttributeError("no CUfunction pointer")


class H21Kernels:
    def __init__(self) -> None:
        import cupy as cp

        self.cp = cp
        base_source = base.CUDA_SRC.replace(
            "extern __shared__ U4 dsmem[];",
            "extern __shared__ __align__(1024) U4 dsmem[];",
        )
        source = base_source + EXTRA_CUDA.replace("H21_WGMMA32", _wgmma32_asm())
        self.mod = cp.RawModule(code=source, options=("--std=c++17", "-arch=sm_90a"))
        self.cold = self.mod.get_function("h21_cold_b214")
        self.hot = self.mod.get_function("h21_hot_wgmma")
        self.residency = self.mod.get_function("h21_residency")
        self.cold.max_dynamic_shared_size_bytes = COLD_SMEM_BYTES
        self.hot.max_dynamic_shared_size_bytes = HOT_SMEM_BYTES
        self.residency.max_dynamic_shared_size_bytes = HOT_SMEM_BYTES

    @staticmethod
    def attrs(fn) -> dict[str, int]:
        attrs = fn.attributes
        return {
            "num_regs": int(attrs.get("num_regs", fn.num_regs)),
            "local_size_bytes": int(attrs.get("local_size_bytes", -1)),
            "shared_size_bytes": int(attrs.get("shared_size_bytes", -1)),
            "max_dynamic_shared_size_bytes": int(attrs.get("max_dynamic_shared_size_bytes", -1)),
        }

    def occupancy(self, fn, threads: int, smem: int) -> int:
        return int(self.cp.cuda.driver.occupancyMaxActiveBlocksPerMultiprocessor(
            _fptr(fn), threads, smem
        ))

    def _launch(self, fn, grid: int, block: int, args: tuple, smem: int) -> None:
        with self.cp.cuda.ExternalStream(torch.cuda.current_stream().cuda_stream):
            fn((grid,), (block,), args, shared_mem=smem)

    def launch_cold(self, state: dict, inp: tuple, bufs: dict) -> None:
        x = inp[0]
        args = (
            base._p(state["w13q"]), base._p(state["w13s"]), base._p(state["g13"]),
            base._p(x), base._p(bufs["cnt"]), base._p(bufs["lst"]), base._i(x.shape[0]),
            base._i(512), base._p(bufs["inter"]), base._p(bufs["y"]), base._p(bufs["ss"]),
            base._p(state["nw1"]),
        )
        self._launch(self.cold, state["sms"] * 4, 128, args, COLD_SMEM_BYTES)

    def launch_hot(self, state: dict, natural_q: torch.Tensor, natural_sf: torch.Tensor,
                   inp: tuple, bufs: dict) -> None:
        x = inp[0]
        args = (
            base._p(natural_q), base._p(natural_sf), base._p(state["g13"]), base._p(x),
            base._p(bufs["cnt"]), base._p(bufs["lst"]), base._i(x.shape[0]),
            base._p(bufs["inter"]),
        )
        self._launch(self.hot, state["sms"] * 2, THREADS, args, HOT_SMEM_BYTES)

    def launch_candidate(self, state: dict, natural_q: torch.Tensor, natural_sf: torch.Tensor,
                         inp: tuple, bufs: dict) -> None:
        self.launch_cold(state, inp, bufs)
        self.launch_hot(state, natural_q, natural_sf, inp, bufs)

    def actual_residency(self, sms: int) -> tuple[int, list[int]]:
        active = torch.zeros(sms, dtype=torch.int32, device="cuda")
        peak = torch.zeros_like(active)
        self._launch(
            self.residency, sms * 2, THREADS,
            (np.uint64(active.data_ptr()), np.uint64(peak.data_ptr())), HOT_SMEM_BYTES,
        )
        torch.cuda.synchronize()
        values = peak.cpu().tolist()
        return min(values), values


def prepare(weights: dict) -> tuple[dict, H21Kernels, torch.Tensor, torch.Tensor]:
    state = base.prepare(weights)
    if not state.get("mine"):
        raise RuntimeError("E04 fast path unavailable")
    state["pdl"] = False
    kernels = H21Kernels()
    q, sf = pack_w13(weights)
    torch.cuda.synchronize()
    return state, kernels, q, sf
