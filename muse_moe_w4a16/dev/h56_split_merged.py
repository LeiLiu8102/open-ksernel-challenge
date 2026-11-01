"""H56: family MS = production merged kernel (gm/gmf, family B items) with cross-CTA split-K (KS=2).
Each (expert, chunk, tile-group) GEMM item becomes KS items over K halves; the last arriving CTA sums
the partials from a workspace and runs the normal epilogue. Doubles the item count so the small-M
phases (bs1: 128 G1 + 64 G2 items per expert) fill the machine. Compared against production at
bs1/bs8/bs16/bs32 (full path, official checker)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PROBLEM = HERE.parent
ROOT = PROBLEM.parent
sys.path.insert(0, str(PROBLEM))
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "tools" / "h100"))
BASE = HERE / "versions/submission_h40_static.py"
REPS = 24

MS_SRC = r"""
// ---------------------------------------------------------------- family MS: merged items split over K (KS CTAs)
// Same as b_item, restricted to supergroups [sg0, sg1). With KS > 1 the partial accumulators are
// exchanged through ws (fp32, KS x 4 warps x 32 lanes x R*NT*4 per item pair); the last arriving CTA
// (counter ctr) adds the other slices and runs the epilogue. Returns true if this CTA ran the epilogue.
template <int MODE, int NT, int R, int KS>
__device__ __forceinline__ bool bs_item(const U4* __restrict__ wq, const U4* __restrict__ wsf, float gs,
                                        const u16* __restrict__ src, int ntiles, int e, int tgi, int col0, int ce,
                                        const int* __restrict__ lst, u16* __restrict__ inter,
                                        float* __restrict__ yout, float* __restrict__ ss,
                                        const float* __restrict__ nw1, const int* dep, int need, int pfd,
                                        int kslice, float* __restrict__ ws, int* __restrict__ ctr) {
  constexpr int TM = NT * 8;
  constexpr int TPC = 4 * R;
  constexpr int RS = 1040;
  constexpr int STAGE = TM * RS;
  constexpr int SGS = 8 / KS;
  constexpr int NACC = R * NT * 4;
  const int sg0 = kslice * SGS;
  const int sg1 = sg0 + SGS;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int g = lane >> 2, t = lane & 3;
  char* smem = (char*)dsmem;
  int* rowoff = (int*)(smem + 3 * STAGE);
  __shared__ int s_last;
  const u32 sb = smem_u32(smem);
  const int ntl = min(NT, (ce - col0 + 7) >> 3);

  const int tile0 = tgi * TPC + warp * R;
  const U4* wp[R];
  const U4* sp[R];
  const char* wbase[R];
#pragma unroll
  for (int r = 0; r < R; ++r) {
    const size_t tix = (size_t)e * ntiles + tile0 + r;
    wp[r] = wq + tix * (64 * 32) + lane;
    sp[r] = wsf + tix * (8 * 32) + lane;
    wbase[r] = (const char*)(wq + tix * (64 * 32));
    prefetch_l2((const char*)(wsf + tix * (8 * 32)) + lane * 128);
    for (int k = 1; k < pfd && sg0 + k < sg1; ++k) prefetch_l2(wbase[r] + (sg0 + k) * 4096 + lane * 128);
  }
  U4 wb[8][R];
#pragma unroll
  for (int d = 0; d < 8; ++d) {
#pragma unroll
    for (int r = 0; r < R; ++r) wb[d][r] = ld_stream(wp[r] + (sg0 * 8 + d) * 32);
  }
  if (dep != nullptr) {
    if (tid == 0) {
      while (ld_acquire(dep) < need) asm volatile("nanosleep.u32 128;");
    }
  }
  if (tid < TM) {
    const int idx = min(col0 + tid, ce - 1);
    const int p = lst[idx];
    rowoff[tid] = (MODE == 1) ? (p >> 3) : p;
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
    if (j < 4 * ntl) cp_async16(sdst + 2 * j * RS, src + goff[j] + sg0 * 512);
  }
  cp_commit();
#pragma unroll
  for (int j = 0; j < 4 * NT; ++j) {
    if (j < 4 * ntl && sg0 + 1 < sg1) cp_async16(sdst + STAGE + 2 * j * RS, src + goff[j] + (sg0 + 1) * 512);
  }
  cp_commit();

  U4 sc[R];
#pragma unroll
  for (int r = 0; r < R; ++r) sc[r] = ld_nc(sp[r] + sg0 * 32);
  float acc[R][NT][4];
#pragma unroll
  for (int r = 0; r < R; ++r) {
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) { acc[r][nt][0] = 0.f; acc[r][nt][1] = 0.f; acc[r][nt][2] = 0.f; acc[r][nt][3] = 0.f; }
  }

#pragma unroll 1
  for (int sg = sg0; sg < sg1; ++sg) {
    cp_wait<1>();
    __syncthreads();
    if (sg + 2 < sg1) {
      const u32 sd = sdst + ((sg - sg0 + 2) % 3) * STAGE;
#pragma unroll
      for (int j = 0; j < 4 * NT; ++j) {
        if (j < 4 * ntl) cp_async16(sd + 2 * j * RS, src + goff[j] + (sg + 2) * 512);
      }
    }
    if (sg + pfd < sg1) {
#pragma unroll
      for (int r = 0; r < R; ++r) prefetch_l2(wbase[r] + (sg + pfd) * 4096 + lane * 128);
    }
    cp_commit();
    U4 scn[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
      scn[r] = sc[r];
      if (sg + 1 < sg1) scn[r] = ld_nc(sp[r] + (sg + 1) * 32);
    }
    const char* xst = smem + ((sg - sg0) % 3) * STAGE + g * RS + 32 * t;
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
        if (sg + 1 < sg1) wb[d][r] = ld_stream(wp[r] + (grp + 8) * 32);
        u32 s_lo, s_hi;
        group_scales(sc[r], d, s_lo, s_hi);
        group_mma<NT>(acc[r], w, s_lo, s_hi, xc, ntl);
      }
    }
#pragma unroll
    for (int r = 0; r < R; ++r) sc[r] = scn[r];
  }
  __syncthreads();
  if (KS > 1) {
    // exchange partials: slot [kslice][warp][lane][NACC]
    float* mine = ws + ((size_t)(kslice * 4 + warp) * 32 + lane) * NACC;
    const float* af = &acc[0][0][0];
#pragma unroll
    for (int i = 0; i < NACC; i += 4) *(F4*)(mine + i) = *(const F4*)(af + i);
    __threadfence();
    __syncthreads();
    if (tid == 0) s_last = (atomicAdd(ctr, 1) == KS - 1) ? 1 : 0;
    __syncthreads();
    if (!s_last) return false;
    __threadfence();
    float* am = &acc[0][0][0];
#pragma unroll
    for (int k = 0; k < KS; ++k) {
      if (k == kslice) continue;
      const float* other = ws + ((size_t)(k * 4 + warp) * 32 + lane) * NACC;
#pragma unroll
      for (int i = 0; i < NACC; i += 4) {
        const F4 v = ld_cg_f4(other + i);
        am[i] += v.x; am[i + 1] += v.y; am[i + 2] += v.z; am[i + 3] += v.w;
      }
    }
  }
#pragma unroll
  for (int r = 0; r < R; ++r)
    epilogue<MODE, NT>(acc[r], ntl, col0, ce, lst, tile0 + r, gs, g, t, inter, yout, ss, nw1);
  return true;
}

// Merged G1 + G2 (+ fused finalize when FIN) with KS-way split items. done layout: [32*maxch] G1 chunk
// counters, [32*maxch] G2 chunk counters, then KS-arrival counters indexed by pair ordinal (G1 pairs
// first). ws: pair ordinal x KS*128*NACC floats.
template <int NT, int R, int KS, int FIN>
__device__ __forceinline__ void gemm_ms(const U4* __restrict__ w1q, const U4* __restrict__ w1s, const float* __restrict__ g1s,
                                        const U4* __restrict__ w2q, const U4* __restrict__ w2s, const float* __restrict__ g2s,
                                        const u16* __restrict__ x, const int* __restrict__ cnt, const int* __restrict__ list,
                                        int M, u16* __restrict__ inter, float* __restrict__ yout, float* __restrict__ ss,
                                        const float* __restrict__ nw1, int* __restrict__ done, int maxch,
                                        const int* __restrict__ ids, const float* __restrict__ tw, int start,
                                        const int* __restrict__ pos, u16* __restrict__ out, int pf_max,
                                        float* __restrict__ ws) {
  constexpr int TM = NT * 8;
  constexpr int TPC = 4 * R;
  constexpr int NACC = R * NT * 4;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  griddep_wait();
  griddep_launch();
  const int c = ld_cg(cnt + lane);
  int nch, items1, pre1, total1, items2, pre2, total2;
  item_prefix(c, TM, (512 / TPC) * KS, lane, nch, items1, pre1, total1);
  item_prefix(c, TM, (256 / TPC) * KS, lane, nch, items2, pre2, total2);
  int* done2 = done + 32 * maxch;
  int* ctr0 = done + 64 * maxch;
  const int pfd = max(2, min(pf_max, 7));
  const int total12 = total1 + total2;
  const int total = total12 + (FIN ? M * 4 : 0);
  for (int item = blockIdx.x; item < total; item += gridDim.x) {
    if (FIN && item >= total12) {
      const int j = item - total12;
      const int tok = j >> 2, q = j & 3;
      if (tid < 8) {
        const int p = tok * 8 + tid;
        const int l = ids[p] - start;
        if ((unsigned)l < 32u) {
          const int* dp2 = done2 + l * maxch + pos[p] / TM;
          while (ld_acquire(dp2) < 256 / TPC) asm volatile("nanosleep.u32 64;");
        }
      }
      __syncthreads();
      const int c0 = q * 1024 + tid * 8;
      float a[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) a[i] = 0.f;
#pragma unroll
      for (int sl = 0; sl < 8; ++sl) {
        const int p = tok * 8 + sl;
        const int l = ids[p] - start;
        if ((unsigned)l < 32u) {
          const float coef = tw[p] * rsqrtf(ld_cg_f(ss + p) * (1.f / 4096.f) + 1e-8f);
          const F4 v0 = ld_cg_f4(yout + (size_t)p * 4096 + c0);
          const F4 v1 = ld_cg_f4(yout + (size_t)p * 4096 + c0 + 4);
          a[0] += coef * v0.x; a[1] += coef * v0.y; a[2] += coef * v0.z; a[3] += coef * v0.w;
          a[4] += coef * v1.x; a[5] += coef * v1.y; a[6] += coef * v1.z; a[7] += coef * v1.w;
        }
      }
      U4 o;
      o.x = f2bf2(a[0], a[1]); o.y = f2bf2(a[2], a[3]); o.z = f2bf2(a[4], a[5]); o.w = f2bf2(a[6], a[7]);
      *(U4*)(out + (size_t)tok * 4096 + c0) = o;
      __syncthreads();
      continue;
    }
    const bool first = item < total1;
    const int it = first ? item : item - total1;
    const int pre = first ? pre1 : pre2;
    const int items = first ? items1 : items2;
    const int e = __popc(__ballot_sync(FULL, pre <= it));
    const int local = it - __shfl_sync(FULL, pre - items, e);
    const int ne = __shfl_sync(FULL, nch, e);
    const int ce = __shfl_sync(FULL, c, e);
    const int kslice = local % KS;
    const int rest = local / KS;
    const int tgi = rest / ne;
    const int chunk = rest - tgi * ne;
    const int col0 = chunk * TM;
    const int* lst = list + (size_t)e * M;
    int* dp = done + e * maxch + chunk;
    const int pair = (first ? it : total1 + it) / KS;      // dense ordinal over both phases
    int* ctr = ctr0 + pair;
    float* wsp = ws + (size_t)pair * (KS * 128 * NACC);
    if (first) {
      const bool fin = bs_item<1, NT, R, KS>(w1q, w1s, g1s[e], x, 512, e, tgi, col0, ce, lst, inter, yout, ss, nw1,
                                             nullptr, 0, pfd, kslice, wsp, ctr);
      if (fin) {
        __threadfence();
        __syncthreads();
        if (tid == 0) atomicAdd(dp, 1);
      }
    } else {
      const bool fin = bs_item<2, NT, R, KS>(w2q, w2s, g2s[e], inter, 256, e, tgi, col0, ce, lst, inter, yout, ss, nw1,
                                             dp, 512 / TPC, pfd, kslice, wsp, ctr);
      if (FIN && fin) {
        __threadfence();
        __syncthreads();
        if (tid == 0) atomicAdd(done2 + e * maxch + chunk, 1);
      }
    }
  }
  cp_wait<0>();
}

#define MS_KERNEL(NT, R, KS, FIN, NAME) \
  extern "C" __global__ void __launch_bounds__(128) NAME( \
      const U4* __restrict__ w1q, const U4* __restrict__ w1s, const float* __restrict__ g1s, \
      const U4* __restrict__ w2q, const U4* __restrict__ w2s, const float* __restrict__ g2s, \
      const u16* __restrict__ x, const int* __restrict__ cnt, const int* __restrict__ list, int M, \
      u16* __restrict__ inter, float* __restrict__ yout, float* __restrict__ ss, const float* __restrict__ nw1, \
      int* __restrict__ done, int maxch, const int* __restrict__ ids, const float* __restrict__ tw, int start, \
      const int* __restrict__ pos, u16* __restrict__ out, int pf_max, float* __restrict__ ws) { \
    gemm_ms<NT, R, KS, FIN>(w1q, w1s, g1s, w2q, w2s, g2s, x, cnt, list, M, inter, yout, ss, nw1, done, maxch, ids, tw, \
                            start, pos, out, pf_max, ws); \
  }
MS_KERNEL(1, 1, 2, 1, gmsf_n1_r1_k2)
MS_KERNEL(1, 1, 4, 1, gmsf_n1_r1_k4)
MS_KERNEL(1, 1, 2, 0, gms_n1_r1_k2)
MS_KERNEL(2, 1, 2, 0, gms_n2_r1_k2)
"""
MS_NAMES = ["gmsf_n1_r1_k2", "gmsf_n1_r1_k4", "gms_n1_r1_k2", "gms_n2_r1_k2"]


def main() -> None:
    import torch
    import reference
    from h31_conditional_fused_finalize import _load
    from h34_item_n_specialization import production_counts
    from probe import Probe

    sub = _load(BASE, "h56_prod")
    sub.CUDA_SRC = sub.CUDA_SRC + MS_SRC
    sub.KERNEL_NAMES = list(sub.KERNEL_NAMES) + MS_NAMES
    with Probe("H56", __file__) as probe:
        weights = reference.generate_weights(reference.WEIGHTS_SEED)
        state = sub.prepare(weights)
        probe.check("production_fast_path", bool(state.get("mine") and state.get("merged")))
        k = state["k"]
        smem = sub._smem_bytes(("b", 1, 1, 1))
        smem2 = sub._smem_bytes(("b", 2, 1, 1))
        for name in MS_NAMES:
            sm = smem2 if "_n2_" in name else smem
            if sm > 48 * 1024:
                k._set_smem(k.fn[name], sm)
            occ = k.occupancy(name, sm)
            res = probe.resources(name, k.fn[name], threads=128, dynamic_shared=sm)
            print(f"OKC| {name}: regs {res['registers']} local {res['local_bytes']} occ {occ}", flush=True)
            probe.check(f"{name}_launchable", occ > 0, observed=res)
        ws = torch.zeros(64 << 20, dtype=torch.float32, device="cuda")   # 256 MB workspace (ample)

        def launch_ms(name, inp, b, ks, nt, fin, bps=4):
            x, ids, tw, start = inp
            m = x.shape[0]
            maxch = b["maxch"]
            sm = smem2 if nt == 2 else smem
            occ = k.occupancy(name, sm)
            grid = state["sms"] * min(bps, occ)
            k.launch(name, grid, 128,
                     (sub._p(state["w13q"]), sub._p(state["w13s"]), sub._p(state["g13"]), sub._p(state["w2q"]), sub._p(state["w2s"]),
                      sub._p(state["g2"]), sub._p(x), sub._p(b["cnt"]), sub._p(b["lst"]), sub._i(m), sub._p(b["inter"]), sub._p(b["y"]),
                      sub._p(b["ss"]), sub._p(state["nw1"]), sub._p(b["done"]), sub._i(maxch), sub._p(ids), sub._p(tw), sub._i(start),
                      sub._p(b["pos"]), sub._p(b["out"]), sub._i(2), sub._p(ws)), sm)

        def alloc_ms(m, nt, ks):
            tm = 8 * nt
            maxch = (m + tm - 1) // tm
            pairs = 32 * maxch * (128 + 64)
            b = sub._alloc(m, "cuda", 64 * maxch + pairs)
            b["maxch"] = maxch
            return b

        def run_ms(name, inp, b, ks, nt, fin):
            sub._launch_route(state, inp, b)
            launch_ms(name, inp, b, ks, nt, fin)
            if not fin:
                sub._launch_fin(state, inp, b)
            return b["out"]

        configs = {1: [("gmsf_n1_r1_k2", 2, 1, True), ("gmsf_n1_r1_k4", 4, 1, True), ("gms_n1_r1_k2", 2, 1, False)],
                   8: [("gmsf_n1_r1_k2", 2, 1, True), ("gmsf_n1_r1_k4", 4, 1, True), ("gms_n1_r1_k2", 2, 1, False)],
                   16: [("gms_n1_r1_k2", 2, 1, False)],
                   32: [("gms_n2_r1_k2", 2, 2, False)]}
        for bs, seed in ((1, 777), (1, 9001), (8, 777), (8, 9002), (16, 777), (32, 777)):
            data = reference.generate_input(bs, "ep8", seed=seed)
            ce = production_counts(data)["expert_counts"]
            inp = sub._prep_inputs(data)
            ref_out = sub._run_mine(data, state)
            torch.cuda.synchronize()
            ref_out = ref_out.clone()

            def ctrl():
                sub._run_mine(data, state)

            for name, ks, nt, fin in configs[bs]:
                b = alloc_ms(bs, nt, ks)
                with probe.phase("checking"):
                    out = run_ms(name, inp, b, ks, nt, fin)
                    torch.cuda.synchronize()
                    ok, msg = reference.check_implementation(data, out, weights)
                    rel = ((out.float() - ref_out.float()).norm() / ref_out.float().norm()).item()
                    probe.check(f"{name}_bs{bs}_s{seed}", ok and rel < 5e-3, observed={"msg": msg, "rel_vs_prod": rel})
                tm_ = probe.paired(f"{name}_bs{bs}_s{seed}", lambda: run_ms(name, inp, b, ks, nt, fin), ctrl, reps=REPS)
                print(f"OKC| bs{bs} seed{seed} active {sum(1 for c in ce if c)} {name:14s} {tm_['candidate_us']:7.1f} us "
                      f"vs production {tm_['control_us']:7.1f} speedup {tm_['speedup']:.3f} rel {rel:.1e} {msg}", flush=True)
        probe.conclude("diagnostic_complete", "family MS split-K merged items vs production at bs1-32")


if __name__ == "__main__":
    main()
