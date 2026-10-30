"""H52 -- Stage 0 (coordinator-approved): bps sweep for existing `gmf_n1_r1` (mf, nt=1, r=1) at
bs1, from production's committed bps=3 up to this exact kernel's true occupancy() ceiling.

Zero new CUDA: `gmf_n1_r1` is already compiled inside `submission_h40_static.py`'s CUDA_SRC; the
only thing this probe changes is the host-side grid-sizing parameter `bps` in the bs1 plan tuple
`("mf", 1, 1, bps, 2)`. `_merged_grid` already computes the launched grid as
`sms * min(bps, state["k"].occupancy(kname, smem))`, so requesting bps values up to and including
the measured ceiling is inherently safe (no over-subscription past what the hardware reports as
resident-capable).

Context (muse_moe_w4a16/EXPERIMENTS.md, M3 backlog): bs1 runs the merged kernel at only
bps=3 * 4 warps/CTA (128 threads) = 12 warps/SM against a measured 38.3us versus an assumed
~23us ceiling (60%), a gap attributed to too little independent concurrent work per SM to hide
weight-load latency. Production's bs1 plan hardcodes bps=3 from an older generic `_tune()`
search over bps in (2, 4) only (submission.py's `cand[1]` list) -- it never actually probed the
kernel's own occupancy ceiling. This Stage 0 probe asks whether more co-residency (raising bps
toward that true ceiling) buys real latency hiding for this specific memory-bound bs1 shape.
This is explicitly scoped as zero-new-CUDA, bounded and cheap, ahead of any Stage 1 (a
materially new TM<8 b_item kernel variant), which carries its own correctness risk and is out of
scope for this entry.

At bs1, a single token routes to TOP_K=8 of 256 experts; after "busiest"-GPU rotation
(reference.generate_input, rank="busiest"), the local shard (32 experts) ends up holding however
many of those 8 global picks collide into its 32-wide window -- typically 1, sometimes 2 or 3
(since the original 8 picks are distinct and the rotation is a bijection mod 256, the local
"active expert count" equals the busiest bin's occupancy among 8 balls thrown into 8 bins of 32).
The sweep is measured across a few seeds from BOTH the 2-expert and 3-expert bs1 cohorts (found
by scanning seeds at run time, since routing depends on the real CUDA generator and cannot be
predicted offline), not just one routing shape, so a result is not an artifact of one specific
item count.

Paired cold-L2 CUDA-graph timing (tools/h100/bench.Timer, same protocol as H31/H33/H50) compares
each candidate bps in [3 .. occupancy_ceiling] against production's unchanged bps=3 baseline,
same weights, same seed, alternating replay order. No submission.py change either way; no judge
job. If this shows real, non-plateaued headroom, report back before scoping Stage 1 (new CUDA).
If it shows no headroom (already plateaued or regresses), close this angle and report that too.
"""
from __future__ import annotations

import hashlib
import math
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROBLEM = HERE.parent
ROOT = PROBLEM.parent
sys.path.insert(0, str(PROBLEM))
sys.path.insert(0, str(ROOT / "tools" / "h100"))

BASE = HERE / "versions/submission_h40_static.py"
BASELINE_BPS = 3     # production's committed bs1 plan: ("mf", 1, 1, 3, 2)
PF = 2               # unchanged prefetch depth from the committed plan; only bps is swept
SEEDS_PER_BUCKET = 2  # "a few seeds" per expert-count bucket, kept bounded
SEED_SCAN_LIMIT = 4000  # cheap CPU-side bincount scan; real routing needs the live CUDA generator
REPS = 16             # matches H31/H33's cold-L2 pair count


def _load(path, name):
    import importlib.util
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    module.TUNE = False
    return module


def main() -> None:
    import torch
    import reference
    from h34_item_n_specialization import production_counts
    from bench import Timer
    from probe import Probe

    sub = _load(BASE, "h52_current")
    with Probe("H52", __file__) as probe:
        props = torch.cuda.get_device_properties(0)
        probe.check("calibrated_h100", props.multi_processor_count == 132,
                    observed=props.multi_processor_count,
                    reason="H52 is registered for the calibrated 132-SM H100")

        weights = reference.generate_weights(reference.WEIGHTS_SEED)
        state = sub.prepare(weights)
        probe.check("current_fast", bool(state.get("mine") and state.get("merged")),
                    observed={"mine": state.get("mine"), "merged": state.get("merged")},
                    reason="optimized production fast path must be active, not an SGLang/torch fallback")

        base_plan = state["plans"][1]["m"]
        probe.check("baseline_plan_is_production", base_plan == ("mf", 1, 1, BASELINE_BPS, PF),
                    observed=base_plan,
                    reason="must sweep from the exact committed production bs1 plan, no other change")

        kname = "gmf_n1_r1"
        smem = sub._smem_bytes(("b", 1, 1, 1))
        occ = state["k"].occupancy(kname, smem)
        probe.check("occupancy_known", occ > 0,
                    observed={"kernel": kname, "dynamic_shared_bytes": smem, "occupancy": occ},
                    reason="occupancy() must report a real positive ceiling for this exact kernel/smem")
        res = probe.resources(kname, state["k"].fn[kname], threads=128, dynamic_shared=smem)
        probe.check("no_local_spill", res["local_bytes"] == 0, kind="diagnostic", observed=res,
                    reason="report local-memory spill at nt=1/r=1; not a hard gate per ARCHITECTURE_GATE.md")

        bps_values = list(range(BASELINE_BPS, occ + 1))
        probe.result["work"] = {
            "kernel": kname, "dynamic_shared_bytes": smem, "occupancy_ceiling": occ,
            "registers": res["registers"], "baseline_bps": BASELINE_BPS, "bps_values_to_sweep": bps_values,
        }
        probe.save()

        if len(bps_values) < 2:
            probe.conclude(
                "diagnostic_complete",
                f"occupancy ceiling ({occ}) already equals the committed bps ({BASELINE_BPS}); no "
                "headroom exists to sweep at all -- close Stage 0 by inspection, no timing needed")
            return

        # Scan for bs1 seeds whose real CUDA routing lands exactly 2 or 3 distinct local experts.
        # This cannot be predicted offline (depends on the live CUDA generator), so it is done here
        # against the real reference.generate_input, before any timed work.
        two_expert_seeds, three_expert_seeds = [], []
        seed = 1
        while (len(two_expert_seeds) < SEEDS_PER_BUCKET or len(three_expert_seeds) < SEEDS_PER_BUCKET) \
                and seed <= SEED_SCAN_LIMIT:
            data = reference.generate_input(1, "ep8", seed=seed)
            active = sum(1 for c in production_counts(data)["expert_counts"] if c > 0)
            if active == 2 and len(two_expert_seeds) < SEEDS_PER_BUCKET:
                two_expert_seeds.append(seed)
            elif active == 3 and len(three_expert_seeds) < SEEDS_PER_BUCKET:
                three_expert_seeds.append(seed)
            seed += 1
        probe.check("found_both_expert_counts",
                    len(two_expert_seeds) == SEEDS_PER_BUCKET and len(three_expert_seeds) == SEEDS_PER_BUCKET,
                    observed={"two_expert_seeds": two_expert_seeds, "three_expert_seeds": three_expert_seeds,
                              "scanned_up_to_seed": seed - 1},
                    reason="Stage 0 requires seeds spanning both the 2-expert and 3-expert bs1 cohorts")
        seeds = [(s, 2) for s in two_expert_seeds] + [(s, 3) for s in three_expert_seeds]
        probe.result["work"]["seeds_used"] = seeds
        probe.save()

        with probe.phase("checking"):
            for bps in bps_values:
                state["plans"][1]["m"] = ("mf", 1, 1, bps, PF)
                for seed_value, active_n in seeds:
                    data = reference.generate_input(1, "ep8", seed=seed_value)
                    out = sub.kernel_fn(data, state)
                    ok, msg = reference.check_implementation(data, out, weights)
                    probe.check(f"correctness_bps{bps}_seed{seed_value}", ok, observed=msg,
                                reason=f"bps={bps} must stay correct at bs1, active_experts={active_n}, "
                                       f"seed={seed_value}")
            state["plans"][1]["m"] = base_plan  # restore production's committed plan before timing

        timer = Timer(REPS)
        per_bps_ratios = {}
        for bps in bps_values:
            if bps == BASELINE_BPS:
                continue
            ratios = []
            for seed_value, active_n in seeds:
                data = reference.generate_input(1, "ep8", seed=seed_value)

                def candidate_fn(data=data, bps=bps):
                    state["plans"][1]["m"] = ("mf", 1, 1, bps, PF)
                    return sub.kernel_fn(data, state)

                def baseline_fn(data=data):
                    state["plans"][1]["m"] = base_plan
                    return sub.kernel_fn(data, state)

                timing = probe.paired(f"bps{bps}_seed{seed_value}", candidate_fn, baseline_fn,
                                       reps=REPS, timer=timer)
                if not timing["ratio_valid"] or timing["speedup"] is None:
                    raise RuntimeError(f"non-positive timing prevents ratio at bps={bps} seed={seed_value}")
                ratios.append(timing["speedup"])
            per_bps_ratios[bps] = math.exp(statistics.fmean(math.log(r) for r in ratios))
        state["plans"][1]["m"] = base_plan

        best_bps = max(per_bps_ratios, key=per_bps_ratios.get)
        probe.result["summary"] = {
            "baseline_bps": BASELINE_BPS, "occupancy_ceiling": occ,
            "geomean_speedup_vs_bps3_by_bps": per_bps_ratios,
            "best_bps": best_bps, "best_geomean_speedup": per_bps_ratios[best_bps],
        }
        probe.save()

        real_headroom = per_bps_ratios[best_bps] > 1.01  # a real, not noise-level, improvement
        probe.conclude(
            "promising" if real_headroom else "diagnostic_complete",
            f"bps sweep for gmf_n1_r1 at bs1 across {len(seeds)} seeds "
            f"({len(two_expert_seeds)} two-expert, {len(three_expert_seeds)} three-expert): "
            f"geomean speedup vs committed bps={BASELINE_BPS} by bps = {per_bps_ratios}; "
            f"best bps={best_bps} at {per_bps_ratios[best_bps]:.6f}x")


if __name__ == "__main__":
    if sys.argv[1:] == ["--source-check"]:
        print("H52 uses no new CUDA source (reuses production's compiled gmf_n1_r1 unchanged, "
              "only varies the host-side bps grid-sizing parameter); script sha256: "
              + hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    else:
        main()
