"""H50 -- coordinator-directed bounded retry after H49's measured loss (0.885871x, occupancy
collapsed to 1 CTA/SM at 199936B dynamic shared from H48/H49's new NT=8/TM=64 hot kernel).

Root-cause-targeted fix: do NOT invent a new large-NT hot-expert kernel at all. Instead,
dispatch every active expert of this cohort (both the two hot experts ce[16]=54/ce[28]=49 AND
all 22 cold experts) through the SAME already-compiled, already-proven `gb1_n4_r1` kernel
(NT=4, R=1, TM=32) that is already part of production's own compiled B_SPECS and already part
of production's own per-bucket `_tune()` candidate search at bs256 (`cand[256]` includes
`("b", nt, r, bps) for nt, r in B_SPECS for bps in (1,2,3,4)`, and B_SPECS includes `(4,1)`).
This is a SINGLE unmodified `_launch_gemm(state, 1, ("b", 4, 1, ctas), inp, bufs)` call over the
full, unsplit `cnt`/`lst` buffers that `_launch_route` already produces -- no host-built item
list, no cnt zeroing/splitting into cold/hot buckets, no new CUDA source at all. `gemm_b`'s own
device-side `item_prefix` (dev/versions/submission_h40_static.py:584-619) already handles any
per-expert count via its own internal grid-stride dispatch over `nch = ceil(c/TM)` chunks per
expert -- exactly the mechanism H46/H47's diagnostic floor modeled, but here it is production's
real, already-shipped kernel, not a new probe kernel.

This eliminates H48/H49's two-launch hot/cold split and its new 199936B-shared-memory kernel
entirely. It should inherit `gb1_n4_r1`'s own already-established occupancy/register/shared-
memory profile (99968B dynamic shared at TM=32, vs the new NT=8 kernel's 199936B at TM=64) --
zero new CUDA, zero new occupancy *design* risk in the sense that no new kernel is written or
tuned here.

IMPORTANT PRIOR EVIDENCE this run must be interpreted against (do not ignore the closed family):
H15 (2026-10-24) already measured the *merged* family-M kernel at the same TM=32 (`m414`, NT=4)
against the same-shape merged NT=2 control (`m214`) on five random bs256 seeds and found it
*6.02% slower* (geomean ratio 1.0602), attributing the loss specifically to occupancy dropping
from 4 CTAs/SM (49984B shared, NT=2) to 2 CTAs/SM (99968B shared, NT=4) -- not to any new
code defect. H15's analysis explicitly closed "simply increasing family B/M's NT" as a direct
promotion-worthy full-path lever. Production's own `_tune()` also already benchmarks exactly
this `("b",4,1,bps)` candidate at bs256 on its own two random seeds and did not pick it (the
registered control `("b",2,1,4)` won instead). H50 is run anyway, per the coordinator's explicit
bounded-retry decision, because it differs from H15/the tuner's generic-seed search in two
concrete ways that could change the answer: (1) it isolates G1-only timing against the specific
"current optimized production G1" control these H44-H49 probes have used throughout, not the
complete merged G1+G2+finalize path H15 measured; (2) it targets this exact pathologically
hot-skewed cohort (two experts carrying 54/49 of 329 routes, chunks16=34 vs active_experts=24)
rather than H15's/the tuner's generic random-seed inputs, i.e. the one scenario where read-once
amortization has the most traffic to recover. A loss here would mean the occupancy cost
dominates even in the most favorable traffic-skew case, which is new, decision-relevant
evidence beyond H15's generic-seed closure, not a blind repeat of it.

Gates mirror H46-H49 exactly: byte-exact G1 vs the unchanged production control on all 329
routed rows, full composed-pipeline correctness on bs256 plus bs1/4/8/16/33/257/128-skewed
(same NVFP4 tolerance), same paired cold-L2 CUDA-graph timing protocol against the same
production control, same cohort (bs256/ep8/seed777/WEIGHTS_SEED=5252).

Per the coordinator's explicit hard-stop instruction: if this also fails to beat production's
~211us control, close the entire uniform-NT single/split-kernel grouped-GEMM Stage B line for
muse_moe_w4a16 (Stage A's 163.1us/1.294x traffic-floor result from H46/H47 stays valid and
preserved as evidence; only the real-compute integration path closes) and report back -- do not
invent a third kernel variant or keep iterating NT/TM combinations. If it passes, also report
back before any further step (more shapes, submission.py integration, judge job).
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

N4_SPEC_BASE = ("b", 4, 1)   # existing compiled production kernel gb1_n4_r1 (NT=4, R=1, TM=32)
N2_SPEC_BASE = ("b", 2, 1)   # existing compiled production kernel gb1_n2_r1 (NT=2, R=1, TM=16), for diagnostics only
CONTROL_SPEC = ("b", 2, 1, 4)  # current optimized production G1, unchanged, same as H46-H49


def _run_candidate_g1(sub, state, inp, bufs, n4_ctas):
    """The entire candidate mechanism: route, then ONE unmodified call to the existing
    gb1_n4_r1 kernel over the full (unsplit) cnt/lst -- no new CUDA, no hot/cold split, no
    host-built item list. gemm_b's own device-side item_prefix already dispatches every
    active expert's chunk(s) via its internal grid-stride loop."""
    sub._launch_route(state, inp, bufs)
    sub._launch_gemm(state, 1, N4_SPEC_BASE + (n4_ctas,), inp, bufs)


def main() -> None:
    import torch
    import reference
    from h31_conditional_fused_finalize import _load
    from h34_item_n_specialization import production_counts
    from probe import Probe

    sub = _load(BASE, "h50_current")
    with Probe("H50", __file__) as probe:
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
        hot = [e for e in active if ce[e] > 32]
        cold = [e for e in active if 0 < ce[e] <= 32]
        probe.check("representative_hot", len(hot) >= 2, observed=ce,
                    reason="registered hot coverage must match H42/H44/H46/H47/H49's bs256/seed777 cohort")

        # No new CUDA source at all: gb1_n4_r1 is already compiled inside state["k"] by sub.prepare().
        n4_smem = sub._smem_bytes(N4_SPEC_BASE)
        n4_ctas = state["k"].occupancy("gb1_n4_r1", n4_smem)
        probe.check("n4_launchable", n4_ctas > 0, observed={"ctas_per_sm": n4_ctas, "dynamic_shared_bytes": n4_smem},
                    reason="the existing, already-proven gb1_n4_r1 kernel must fit an ordinary independent launch")
        n4_res = probe.resources("gb1_n4_r1", state["k"].fn["gb1_n4_r1"], threads=128, dynamic_shared=n4_smem)
        probe.check("n4_no_local_spill", n4_res["local_bytes"] == 0, kind="diagnostic", observed=n4_res,
                    reason="report local-memory spill at NT=4; not a hard gate per ARCHITECTURE_GATE.md")

        # Diagnostic-only: the control kernel's own resource profile, to report the occupancy
        # delta explicitly (H15 attributed its measured loss to exactly this 4->2 CTAs/SM drop).
        n2_smem = sub._smem_bytes(N2_SPEC_BASE)
        n2_ctas = state["k"].occupancy("gb1_n2_r1", n2_smem)
        n2_res = probe.resources("gb1_n2_r1", state["k"].fn["gb1_n2_r1"], threads=128, dynamic_shared=n2_smem)
        probe.check("occupancy_delta", True, kind="diagnostic",
                    observed={"n2_ctas_per_sm": n2_ctas, "n4_ctas_per_sm": n4_ctas,
                              "n2_dynamic_shared_bytes": n2_smem, "n4_dynamic_shared_bytes": n4_smem,
                              "n2_registers": n2_res["registers"], "n4_registers": n4_res["registers"]},
                    reason="H15 attributed its measured family-B/M NT=4 full-path loss to this exact "
                           "occupancy drop; report it directly for this isolated-G1 attempt too")

        inp = sub._prep_inputs(data)
        cand_bufs = sub._alloc(256, "cuda")
        control_bufs = sub._alloc(256, "cuda")

        def candidate():
            _run_candidate_g1(sub, state, inp, cand_bufs, n4_ctas)

        def control():
            sub._launch_route(state, inp, control_bufs)
            sub._launch_gemm(state, 1, CONTROL_SPEC, inp, control_bufs)

        with probe.phase("checking"):
            control()
            candidate()
            torch.cuda.synchronize()
            probe.check("cnt_matches_reference", cand_bufs["cnt"].cpu().tolist() == ce, observed=ce,
                        reason="route_kernel's per-expert counts match the CPU reference used to size this cohort")

            ids_flat = data["topk_ids"].flatten()
            local = ids_flat - data["config"]["local_start"]
            valid_idx = ((local >= 0) & (local < 32)).nonzero(as_tuple=True)[0]
            inter_match = torch.equal(cand_bufs["inter"][valid_idx], control_bufs["inter"][valid_idx])
            probe.check("inter_byte_exact_vs_control", inter_match, observed={"rows_checked": int(valid_idx.numel())},
                        reason="gb1_n4_r1's G1 output must be byte-identical to the unchanged NT=2 control "
                               "(same math, same K-reduction order, only NT/dispatch granularity differs)")

            saved_inter = cand_bufs["inter"][valid_idx].clone()
            candidate()
            torch.cuda.synchronize()
            probe.check("g1_repeat", torch.equal(cand_bufs["inter"][valid_idx], saved_inter),
                        reason="G1 output repeats exactly across two eager calls")

            bucket = sub._bucket(256)
            sub._launch_gemm(state, 2, state["plans"][bucket]["g2"], inp, cand_bufs)
            sub._launch_fin(state, inp, cand_bufs)
            torch.cuda.synchronize()
            ok, msg = reference.check_implementation(data, cand_bufs["out"], weights)
            probe.check("composed_full_correctness", ok, observed=msg,
                        reason="single-call gb1_n4_r1 G1 + unchanged production G2/finalize must pass the "
                               "official checker on the exact registered bs256/seed777 cohort")

            # Same extra-shapes gate as H48/H49: bs1/8/16 per the coordinator's instruction, plus the
            # project's 5 official TASK.md tests (bs4, bs33, bs257, bs128-skewed, bs1 shared).
            extra_cases = [(1, 9001, "normal"), (8, 9002, "normal"), (16, 9003, "normal"),
                          (4, 9004, "normal"), (33, 9005, "normal"), (257, 9006, "normal"), (128, 9007, "skewed")]
            for bs, seed, dist in extra_cases:
                d2 = reference.generate_input(bs, "ep8", seed=seed, dist=dist)
                c2 = production_counts(d2)
                ce2 = c2["expert_counts"]
                active2 = [e for e in range(32) if ce2[e] > 0]
                inp2 = sub._prep_inputs(d2)
                b2 = sub._alloc(bs, "cuda")
                _run_candidate_g1(sub, state, inp2, b2, n4_ctas)
                bucket2 = sub._bucket(bs)
                sub._launch_gemm(state, 2, state["plans"][bucket2]["g2"], inp2, b2)
                sub._launch_fin(state, inp2, b2)
                torch.cuda.synchronize()
                ok2, msg2 = reference.check_implementation(d2, b2["out"], weights)
                probe.check(f"correctness_bs{bs}_{dist}", ok2, observed=msg2,
                            reason=f"single-call gb1_n4_r1 G1 composed pipeline correct at bs={bs} dist={dist} "
                                   f"(active={len(active2)})")

        timing = probe.paired("single_n4_dispatch_vs_current_g1", candidate, control, reps=32)

        probe.result["work"] = {
            "expert_counts": ce, "active_experts": len(active), "hot_experts": hot, "cold_experts": cold,
            "routes": counts["routes"], "chunks16_current": counts["chunks16"],
            "n4_ctas_per_sm": n4_ctas, "n2_ctas_per_sm": n2_ctas,
            "n4_dynamic_shared_bytes": n4_smem, "n2_dynamic_shared_bytes": n2_smem,
            "mechanism": "single unmodified call to the existing, already-compiled, already-proven "
                         "gb1_n4_r1 kernel (NT=4, TM=32) over the full unsplit cnt/lst for every active "
                         "expert -- no new CUDA, no hot/cold split, no host-built item list; gemm_b's own "
                         "device-side item_prefix dispatches each expert's ceil(ce/32) chunk(s) internally",
            "reserved_omitted_work": "G2 dequant+HMMA, down-proj epilogue and finalize remain the unchanged "
                                     "production kernels fed by this G1's real output, exactly as in H48/H49",
            "prior_evidence_tension": "H15 (2026-10-24) measured the merged family-M NT=4 kernel (same TM=32, "
                                      "same 4->2 CTAs/SM occupancy drop) 6.02% slower full-path on generic "
                                      "random bs256 seeds and closed 'simply increasing family B/M's NT'; "
                                      "production's own _tune() also already tries this exact (b,4,1,bps) "
                                      "candidate at bs256 and did not pick it. H50 isolates G1-only timing on "
                                      "this specific hot-skewed cohort (chunks16=34 vs active_experts=24) as a "
                                      "materially narrower test, not a blind repeat of H15's closed full-path lever.",
        }
        probe.save()
        margin_us_vs_211_168 = 211.168 - (timing.get("candidate_us") or 0.0)
        margin_us_vs_measured_control = (timing.get("control_us") or 0.0) - (timing.get("candidate_us") or 0.0)
        probe.result["work"]["margin_remaining_us_vs_211_168"] = margin_us_vs_211_168
        probe.result["work"]["margin_remaining_us_vs_measured_control"] = margin_us_vs_measured_control
        probe.save()
        probe.conclude(
            "promising" if timing["ratio_valid"] and timing["speedup"] and timing["speedup"] > 1 else "diagnostic_complete",
            "Single-call gb1_n4_r1 dispatch (no new kernel, no hot/cold split) vs current optimized production "
            "G1 on the exact bs256/seed777 cohort, correctness-gated (byte-exact G1 vs control, full official "
            "checker on bs256 plus bs1/8/16/4/33/257/128-skewed); interpret against the coordinator's hard-stop "
            "rule before any further Stage B sub-step or judge job.")


if __name__ == "__main__":
    if sys.argv[1:] == ["--source-check"]:
        # No new embedded CUDA source in this script: the only "source" is this file's own text,
        # since every kernel it calls (gb1_n4_r1, gb1_n2_r1, route_kernel, finalize_kernel, G2
        # kernels) is unchanged production code already inside submission_h40_static.py's CUDA_SRC.
        print("H50 uses no new CUDA source (reuses production's compiled gb1_n4_r1/gb1_n2_r1 unchanged); "
              "script sha256: " + hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    else:
        main()
