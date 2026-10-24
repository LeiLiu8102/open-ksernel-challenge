# okc: problem=muse_moe_w4a16
"""H19 version-only NT=2 GEMM1 cluster/TMA multicast gate."""

import importlib.util
from pathlib import Path
import time

import torch


_BASE_PATH = Path(__file__).with_name("h17_contiguous_l1.py")
_SPEC = importlib.util.spec_from_file_location("h19_base", _BASE_PATH)
_base = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_base)

H19_KERNEL = r"""
__device__ __forceinline__ u32 h19_cluster_rank() {
  u32 r;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
  return r;
}
__device__ __forceinline__ void h19_cluster_sync() {
  asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;" ::: "memory");
}
__device__ __forceinline__ void h19_wait(u32 bar, int phase) {
  asm volatile(
      "{ .reg .pred done; H19_WAIT: mbarrier.try_wait.parity.shared::cta.b64 done, [%0], %1; "
      "@!done bra H19_WAIT; }" :: "r"(bar), "r"(phase) : "memory");
}
__device__ __forceinline__ void h19_multicast4(u32 dst, const void* src, u32 bar) {
  const unsigned short mask = 0xf;
  asm volatile(
      "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster "
      "[%0], [%1], %2, [%3], %4;"
      :: "r"(dst), "l"(src), "r"(4096), "r"(bar), "h"(mask) : "memory");
}

extern "C" __global__ void __launch_bounds__(128) __cluster_dims__(4, 1, 1)
gmc1_n2_r1(GEMM_PARAMS) {
  constexpr int NT = 2;
  constexpr int TM = 16;
  constexpr int TPC = 4;
  constexpr int RS = 1040;
  constexpr int STAGE = TM * RS;
  constexpr int XBYTES = 3 * STAGE + TM * 4;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int g = lane >> 2, t = lane & 3;
  const int rank = (int)h19_cluster_rank();
  char* smem = (char*)dsmem;
  int* rowoff = (int*)(smem + 3 * STAGE);
  char* wstage = smem + XBYTES;
  const u32 sb = smem_u32(smem);
  const u32 wb = smem_u32(wstage);
  __shared__ __align__(8) unsigned long long barrier;
  const u32 bar = smem_u32(&barrier);

  griddep_wait();
  griddep_launch();
  const int c = ld_cg(cnt + lane);
  const int nch = (c + TM - 1) / TM;
  const int ncg = (nch + 3) / 4;
  const int items = ncg * (ntiles / TPC);
  int pre = items;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const int v = __shfl_up_sync(FULL, pre, o);
    if (lane >= o) pre += v;
  }
  const int total = __shfl_sync(FULL, pre, 31);
  const int cluster = blockIdx.x >> 2;
  const int clusters = gridDim.x >> 2;
  if (tid == 0) asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(bar));
  __syncthreads();
  h19_cluster_sync();
  int phase = 0;

  for (int item = cluster; item < total; item += clusters) {
    const int e = __popc(__ballot_sync(FULL, pre <= item));
    const int local = item - __shfl_sync(FULL, pre - items, e);
    const int ne = __shfl_sync(FULL, ncg, e);
    const int ce = __shfl_sync(FULL, c, e);
    const int tgi = local / ne;
    const int chunk_group = local - tgi * ne;
    const int col0 = (chunk_group * 4 + rank) * TM;
    const int ntl = max(0, min(NT, (ce - col0 + 7) >> 3));
    const int* lst = list + (size_t)e * M;
    const int tile0 = tgi * TPC;
    const size_t tix = (size_t)e * ntiles + tile0 + warp;
    const U4* sp = wsf + tix * (8 * 32) + lane;

    if (tid < TM) {
      const int idx = min(col0 + tid, ce - 1);
      rowoff[tid] = lst[idx] >> 3;
    }
    __syncthreads();
    u32 goff[4 * NT];
#pragma unroll
    for (int j = 0; j < 4 * NT; ++j)
      if (j < 4 * ntl) goff[j] = (u32)rowoff[(tid >> 6) + 2 * j] * 4096u + (tid & 63) * 8;
    const u32 sdst = sb + (tid >> 6) * RS + (tid & 63) * 16;
#pragma unroll
    for (int j = 0; j < 4 * NT; ++j)
      if (j < 4 * ntl) cp_async16(sdst + 2 * j * RS, src + goff[j]);
    cp_commit();
#pragma unroll
    for (int j = 0; j < 4 * NT; ++j)
      if (j < 4 * ntl) cp_async16(sdst + STAGE + 2 * j * RS, src + goff[j] + 512);
    cp_commit();

    U4 sc = ld_nc(sp);
    float acc[NT][4];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt)
#pragma unroll
      for (int q = 0; q < 4; ++q) acc[nt][q] = 0.f;

#pragma unroll 1
    for (int sg = 0; sg < 8; ++sg) {
      h19_cluster_sync();
      if (tid == 0)
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(16384));
      __syncthreads();
      h19_cluster_sync();
      if (rank == 0 && tid == 0) {
#pragma unroll
        for (int r = 0; r < 4; ++r) {
          const size_t wi = (size_t)e * ntiles + tile0 + r;
          h19_multicast4(wb + r * 4096, wq + wi * (64 * 32) + sg * (8 * 32), bar);
        }
      }
      cp_wait<1>();
      __syncthreads();
      if (sg + 2 < 8) {
        const u32 sd = sdst + ((sg + 2) % 3) * STAGE;
#pragma unroll
        for (int j = 0; j < 4 * NT; ++j)
          if (j < 4 * ntl) cp_async16(sd + 2 * j * RS, src + goff[j] + (sg + 2) * 512);
      }
      cp_commit();
      h19_wait(bar, phase);
      phase ^= 1;
      __syncthreads();
      U4 scn = sc;
      if (sg + 1 < 8) scn = ld_nc(sp + (sg + 1) * 32);
      const char* xst = smem + (sg % 3) * STAGE + g * RS + 32 * t;
      const U4* weights = (const U4*)(wstage + warp * 4096);
#pragma unroll
      for (int d = 0; d < 8; ++d) {
        U4 xc[NT][2];
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
          if (nt < ntl) {
            const char* rp = xst + nt * 8 * RS + d * 128;
            xc[nt][0] = *(const U4*)rp;
            xc[nt][1] = *(const U4*)(rp + 16);
          }
        }
        const U4 w = weights[d * 32 + lane];
        u32 s_lo, s_hi;
        group_scales(sc, d, s_lo, s_hi);
        group_mma<NT>(acc, w, s_lo, s_hi, xc, ntl);
      }
      sc = scn;
    }
    __syncthreads();
    epilogue<1, NT>(acc, ntl, col0, ce, lst, tile0 + warp, gsc[e], g, t,
                    inter, yout, ss, nw1);
  }
  cp_wait<0>();
  h19_cluster_sync();
  if (tid == 0) asm volatile("mbarrier.inval.shared::cta.b64 [%0];" :: "r"(bar));
}
"""

H19_NAME = "gmc1_n2_r1"
H19_SMEM = 3 * (16 * 1040) + 16 * 4 + 16 * 1024
_base.CUDA_SRC += H19_KERNEL
_base.KERNEL_NAMES = list(_base.KERNEL_NAMES) + [H19_NAME]
_OriginalKernels = _base._Kernels


class _H19Kernels(_OriginalKernels):
    def __init__(self):
        import cupy as cp

        self.cp = cp
        t0 = time.time()
        self.mod = cp.RawModule(code=_base.CUDA_SRC, options=("--std=c++17", "-arch=sm_90a"))
        self.fn = {name: self.mod.get_function(name) for name in _base.KERNEL_NAMES}
        for mode in (1, 2):
            for nt, xm, assign in _base.A_SPECS:
                n = _base._smem_bytes(("a", nt, xm, assign, 1))
                if n > 48 * 1024:
                    self._set_smem(self.fn[_base._kname(mode, ("a", nt, xm, assign))], n)
            for nt, r in _base.B_SPECS:
                n = _base._smem_bytes(("b", nt, r, 1))
                if n > 48 * 1024:
                    self._set_smem(self.fn[_base._kname(mode, ("b", nt, r))], n)
            for nt, r in _base.D_SPECS:
                n = _base._smem_bytes(("d", nt, r, 1))
                if n > 48 * 1024:
                    self._set_smem(self.fn[_base._kname(mode, ("d", nt, r))], n)
            for nt, ks in _base.C_SPECS:
                n = _base._smem_bytes(("c", nt, ks, 1))
                if n > 48 * 1024:
                    self._set_smem(self.fn[_base._kname(mode, ("c", nt, ks))], n)
        for nt, r in _base.B_SPECS:
            n = _base._smem_bytes(("b", nt, r, 1))
            if n > 48 * 1024:
                self._set_smem(self.fn[f"gm_n{nt}_r{r}"], n)
        self._set_smem(self.fn[H19_NAME], H19_SMEM)
        self.compile_s = time.time() - t0
        self.pdl = None
        try:
            self.pdl = _base._PDL()
        except Exception as exc:  # noqa: BLE001
            print(f"OKC| PDL unavailable: {exc!r}", flush=True)


_base._Kernels = _H19Kernels
for _name, _value in vars(_base).items():
    if not _name.startswith("__"):
        globals()[_name] = _value


def _launch_cluster_g1(state, inp, buffers):
    x = inp[0]
    grid = state["sms"] * 3
    if grid % 4:
        raise RuntimeError(f"cluster grid {grid} is not divisible by 4")
    state["k"].launch(
        H19_NAME, grid, 128,
        (_p(state["w13q"]), _p(state["w13s"]), _p(state["g13"]), _p(x),
         _p(buffers["cnt"]), _p(buffers["lst"]), _i(x.shape[0]), _i(512),
         _p(buffers["inter"]), _p(buffers["y"]), _p(buffers["ss"]), _p(state["nw1"])),
        H19_SMEM,
    )


def _run_h19(data, state):
    inp = _prep_inputs(data)
    buffers = _alloc(inp[0].shape[0], inp[0].device)
    _launch_route(state, inp, buffers)
    _launch_cluster_g1(state, inp, buffers)
    _launch_gemm(state, 2, ("b", 2, 1, 4), inp, buffers)
    _launch_fin(state, inp, buffers)
    return buffers["out"]
