"""H47 Stage A: read-once-per-group traffic/sync floor for a mature grouped-GEMM G1 schedule.

Backlog M2 (muse_moe_w4a16/EXPERIMENTS.md): current production re-reads and re-unpacks
each expert's full w13 weight once per 16-token chunk. A mature Hopper grouped-GEMM
schedule instead reads each active expert's weight exactly once, amortized over its real
routed-token count, dispatched as ONE kernel launch spanning all active local experts
(the defining "grouped GEMM" trait, vs. per-bucket separate launches). This script is
Stage A only (tools/h100/ARCHITECTURE_GATE.md): it isolates that traffic/dispatch cost
with NO HMMA/dequant/SiLU math -- a cheap XOR checksum stands in for the omitted core
compute, exactly as H44/H45 did for the (now-closed) shared-W mechanism. Passing or
failing this stage decides only whether Stage B (restoring the real core math) is worth
building; it authorizes no promotion or judge job either way.

Uses the RAW (unpacked) weights tensors from generate_weights(), not state["w13q"]/
state["w13s"] (production's own MMA-tile-permuted copies) -- a different architecture
is free to choose its own layout, and testing against the raw layout avoids silently
inheriting production's specific permutation.
"""
from __future__ import annotations
import hashlib
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROBLEM = HERE.parent
ROOT = PROBLEM.parent
sys.path.insert(0, str(PROBLEM))
sys.path.insert(0, str(ROOT / "tools" / "h100"))
BASE = HERE / "versions/submission_h40_static.py"

KERNEL = r"""
extern "C" __global__ void grouped_floor_g1(
    const uint4* __restrict__ w13q, const uint4* __restrict__ w13s4,
    const int* __restrict__ tile_expert, const int* __restrict__ tile_ntile,
    const int* __restrict__ lst, const int* __restrict__ cnt,
    const uint4* __restrict__ x4, int* __restrict__ wchk, int* __restrict__ xchk)
{
  const int tile = blockIdx.x;
  const int e = tile_expert[tile];
  const int nt = tile_ntile[tile];
  const int tid = threadIdx.x;
  const uint4* wbase = w13q + (size_t)e * (8192 * 128) + (size_t)nt * (128 * 128);
  unsigned int acc = 0;
#pragma unroll 4
  for (int i = 0; i < 64; ++i) {
    uint4 v = wbase[i * 256 + tid];
    acc ^= v.x ^ v.y ^ v.z ^ v.w;
  }
  const uint4* sbase = w13s4 + (size_t)e * (8192 * 16) + (size_t)nt * (128 * 16);
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    uint4 v = sbase[i * 256 + tid];
    acc ^= v.x ^ v.y ^ v.z ^ v.w;
  }
  wchk[tile * 256 + tid] = (int)acc;
  if (nt == 0) {
    const int ce = cnt[e];
    unsigned int xacc = 0;
    for (int t = tid; t < ce * 512; t += 256) {
      const int row = t / 512, col = t % 512;
      const int token = lst[e * 256 + row] / 8;  // lst stores flat token*TOP_K+slot, TOP_K=8
      uint4 v = x4[(size_t)token * 512 + col];
      xacc ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    __shared__ unsigned int sh[256];
    sh[tid] = xacc;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) { if (tid < s) sh[tid] ^= sh[tid + s]; __syncthreads(); }
    if (tid == 0) xchk[e] = (int)sh[0];
  }
}
"""

W13_BYTES_PER_EXPERT = 8192 * 2048 + 8192 * 256  # codes + per-16 E4M3 scales = 18,874,368 B


def main() -> None:
    import torch
    import reference
    from h31_conditional_fused_finalize import _load
    from h34_item_n_specialization import production_counts
    from probe import Probe

    sub = _load(BASE, "h47_current")
    with Probe("H47", __file__) as probe:
        weights = reference.generate_weights(reference.WEIGHTS_SEED)
        state = sub.prepare(weights)
        probe.check("current_fast", bool(state.get("mine") and state.get("merged")),
                    reason="optimized production control must be the real fast path, not an SGLang fallback")
        data = reference.generate_input(256, "ep8", seed=777)
        ok, msg = reference.check_implementation(data, sub.kernel_fn(data, state), weights)
        probe.check("full_control", ok, observed=msg, reason="current complete path correct on this exact cohort")

        counts = production_counts(data)
        ce = counts["expert_counts"]
        active = [e for e in range(32) if ce[e] > 0]
        probe.check("representative_hot", sum(1 for c in ce if c >= 33) >= 2, observed=ce,
                    reason="registered hot coverage (matches H42/H44's bs256/seed777 cohort)")

        tile_expert, tile_ntile = [], []
        for e in active:
            for nt in range(64):
                tile_expert.append(e)
                tile_ntile.append(nt)
        num_tiles = len(tile_expert)
        tile_expert_t = torch.tensor(tile_expert, dtype=torch.int32, device="cuda")
        tile_ntile_t = torch.tensor(tile_ntile, dtype=torch.int32, device="cuda")
        wchk = torch.empty((num_tiles, 256), dtype=torch.int32, device="cuda")
        xchk = torch.zeros(32, dtype=torch.int32, device="cuda")

        inp = sub._prep_inputs(data)
        floor_bufs = sub._alloc(256, "cuda")
        control_bufs = sub._alloc(256, "cuda")

        module = probe.compile(KERNEL, options=("--std=c++17",))
        fn = module.get_function("grouped_floor_g1")
        resource = probe.resources("grouped_floor_g1", fn, threads=256, dynamic_shared=0)
        probe.check("launchable", resource["ctas_per_sm"] > 0, observed=resource,
                    reason="ordinary independent launch must fit; spills/occupancy are observations, not a gate")

        args = (sub._p(weights["w13"]), sub._p(weights["w13_sf"]), sub._p(tile_expert_t), sub._p(tile_ntile_t),
                sub._p(floor_bufs["lst"]), sub._p(floor_bufs["cnt"]), sub._p(data["hidden_states"]),
                sub._p(wchk), sub._p(xchk))

        def candidate():
            sub._launch_route(state, inp, floor_bufs)
            probe.launch(fn, (num_tiles,), (256,), args, shared_mem=0)

        def control():
            sub._launch_route(state, inp, control_bufs)
            sub._launch_gemm(state, 1, ("b", 2, 1, 4), inp, control_bufs)

        with probe.phase("checking"):
            control()
            candidate()
            torch.cuda.synchronize()
            saved_w, saved_x = wchk.clone(), xchk.clone()
            probe.check("cnt_matches_reference", floor_bufs["cnt"].cpu().tolist() == ce, observed=ce,
                        reason="route_kernel's per-expert counts match the CPU reference used to size tiles")
            candidate()
            torch.cuda.synchronize()
            probe.check("w_repeat", torch.equal(saved_w, wchk), reason="all weight-tile checksums repeat exactly")
            probe.check("x_repeat", torch.equal(saved_x, xchk), reason="all per-expert X-gather checksums repeat exactly")

        timing = probe.paired("grouped_floor_vs_current_g1", candidate, control, reps=32)

        production_w13_bytes = counts["chunks16"] * W13_BYTES_PER_EXPERT
        floor_w13_bytes = len(active) * W13_BYTES_PER_EXPERT
        probe.result["work"] = {
            "expert_counts": ce, "active_experts": len(active), "routes": counts["routes"],
            "chunks16_current": counts["chunks16"], "num_tiles": num_tiles,
            "production_w13_bytes_read": production_w13_bytes,
            "floor_w13_bytes_read": floor_w13_bytes,
            "w13_byte_reduction": 1.0 - floor_w13_bytes / production_w13_bytes,
            "cuda_sha256": hashlib.sha256(KERNEL.encode()).hexdigest(),
            "core_omitted": "HMMA dequant, accumulator, SiLU*up epilogue; G2, finalize and cold-expert path",
        }
        probe.save()
        probe.conclude(
            "promising" if timing["ratio_valid"] and timing["speedup"] and timing["speedup"] > 1 else "diagnostic_complete",
            "Stage A traffic/dispatch floor vs current optimized production G1 on the exact bs256/seed777 cohort; "
            "interpret before any Stage B core-math attempt; no architecture promotion or judge job follows from this.")


if __name__ == "__main__":
    if sys.argv[1:] == ["--source-check"]:
        print("H47 CUDA assembled without compilation: " + hashlib.sha256(KERNEL.encode()).hexdigest())
    else:
        main()
