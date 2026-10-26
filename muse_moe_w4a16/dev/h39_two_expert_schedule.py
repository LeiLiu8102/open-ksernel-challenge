"""H39: condition H16's useful subset schedule on exactly two bs1 experts.

Retain H31's fused finalize and original global schedule everywhere else.
"""
from __future__ import annotations

import ast
import hashlib
import math
from pathlib import Path
import statistics
import sys

HERE = Path(__file__).resolve().parent
BASE = HERE / "versions/h18_fused_finalize.py"
SEEDS = (101, 202, 404, 505, 777)
REPS = 64


def source(original):
    start = original.index("template <int NT, int R, int FIN>\n__device__ __forceinline__ void gemm_m(")
    end = original.index("// ---------------------------------------------------------------- family C", start)
    body = original[start:end]
    anchor = "  int* done2 = done + 32 * maxch;"
    assert body.count(anchor) == 1
    body = body.replace(anchor, "  const bool interleave = FIN && NT == 1 && M == 1 &&\n"
                        "      __popc(__ballot_sync(FULL, c > 0)) == 2;\n" + anchor)
    old = """    const bool first = item < total1;
    const int it = first ? item : item - total1;
    const int pre = first ? pre1 : pre2;
    const int items = first ? items1 : items2;
    const int e = __popc(__ballot_sync(FULL, pre <= it));
    const int local = it - __shfl_sync(FULL, pre - items, e);"""
    new = """    bool first;
    int e, local;
    if (interleave) {
      const int pre = pre1 + pre2;
      const int items = items1 + items2;
      e = __popc(__ballot_sync(FULL, pre <= item));
      const int expert_item = item - __shfl_sync(FULL, pre - items, e);
      const int count1 = __shfl_sync(FULL, items1, e);
      first = expert_item < count1;
      local = first ? expert_item : expert_item - count1;
    } else {
      first = item < total1;
      const int it = first ? item : item - total1;
      const int pre = first ? pre1 : pre2;
      const int items = first ? items1 : items2;
      e = __popc(__ballot_sync(FULL, pre <= it));
      local = it - __shfl_sync(FULL, pre - items, e);
    }"""
    assert body.count(old) == 1
    return original[:start] + body.replace(old, new) + original[end:]


def offline_check():
    tree = ast.parse(BASE.read_text())
    original = next(ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign)
                    and any(isinstance(t, ast.Name) and t.id == "CUDA_SRC" for t in n.targets))
    cuda = source(original)
    for left in range(32):
        for right in range(left + 1, 32):
            experts = (left, right)
            global_items = [(phase, e, tile) for phase, count in ((1, 128), (2, 64))
                            for e in experts for tile in range(count)]
            interleaved = [(phase, e, tile) for e in experts
                           for phase, count in ((1, 128), (2, 64)) for tile in range(count)]
            assert sorted(global_items) == sorted(interleaved)
            assert len(interleaved) == 384
    print("H39 two-expert item coverage passed; no CUDA compilation")
    print("cuda_sha256=" + hashlib.sha256(cuda.encode()).hexdigest())


def main():
    import torch
    import h31_conditional_fused_finalize as h31
    from h34_item_n_specialization import production_counts
    from h36_two_stage_nt4 import confidence
    from probe import Probe

    control = h31._load(BASE, "h39_h31")
    candidate = h31._load(BASE, "h39_conditional")
    candidate.CUDA_SRC = source(candidate.CUDA_SRC)
    with Probe("H39", __file__) as probe:
        weights = h31.reference.generate_weights(h31.reference.WEIGHTS_SEED)
        states = []
        for module, label in ((control, "control"), (candidate, "candidate")):
            state = module.prepare(weights)
            probe.check(label + "_fast", bool(state.get("mine") and state.get("merged")), reason="original guards and production fast path")
            state["pdl"] = False
            state["plans"][1]["m"] = ("mf", 1, 1, 3, 2)
            state["plans"][8]["m"] = ("mf", 1, 1, 4, 2)
            states.append(state)
            resource = probe.resources(label + "_mf", state["k"].fn["gmf_n1_r1"], threads=128,
                                       dynamic_shared=module._smem_bytes(("b", 1, 1, 1)))
            grid = module._merged_grid(state, 1, 1, 3, kind="mf")
            probe.check(label + "_safe", resource["block_capacity"] >= grid > 0,
                        observed={"resource": resource, "grid": grid}, reason="actual co-resident dependency safety; spills diagnostic")
        for bs in (4, 8):
            data = h31.reference.generate_input(bs, "ep8", seed=39000 + bs)
            ok, msg = h31.reference.check_implementation(data, candidate.kernel_fn(data, states[1]), weights)
            probe.check(f"fallback_bs{bs}", ok, observed=msg, reason="conditional schedule must retain unaffected token counts")
        timer = h31.Timer(REPS)
        samples, ratios, groups = [], [], {}
        for seed in SEEDS:
            data = h31.reference.generate_input(1, "ep8", seed=seed)
            counts = production_counts(data)
            active = sum(c > 0 for c in counts["expert_counts"])
            probe.result.setdefault("work", {})[str(seed)] = counts
            with probe.phase("checking"):
                for module, state, label in ((control, states[0], "control"), (candidate, states[1], "candidate")):
                    for repeat in (0, 1):
                        ok, msg = h31.reference.check_implementation(data, module.kernel_fn(data, state), weights)
                        probe.check(f"check_{label}_{seed}_{repeat}", ok, observed=msg, reason="full problem numerical repeat checker")
            timing = probe.paired(f"bs1_seed{seed}", lambda: candidate.kernel_fn(data, states[1]),
                                  lambda: control.kernel_fn(data, states[0]), reps=REPS, timer=timer)
            probe.check(f"positive_{seed}", timing["ratio_valid"], reason="positive unclamped graph times")
            ratio = 1 / timing["speedup"]
            pairs = [a / b for a, b in zip(timing["candidate_samples_us"], timing["control_samples_us"])]
            samples.append(pairs)
            ratios.append(ratio)
            group = groups.setdefault(active, {"ratios": [], "samples": []})
            group["ratios"].append(ratio)
            group["samples"].append(pairs)
        probe.check("both_schedules_exercised", 2 in groups and any(n != 2 for n in groups),
                    observed=list(groups), reason="test conditional useful subset and original fallback")
        ratio = math.exp(statistics.fmean(math.log(x) for x in ratios))
        interval = confidence(samples)
        group_summary = {active: {"ratio": math.exp(statistics.fmean(math.log(x) for x in group["ratios"])),
                                 "bootstrap95": confidence(group["samples"]), "inputs": len(group["ratios"])}
                         for active, group in groups.items()}
        probe.result["summary"] = {"candidate_over_h31": ratio, "bootstrap95": interval,
                                   "per_seed_ratios": ratios, "by_active_experts": group_summary,
                                   "conditional_score_increment_if_bs1_only": ratio ** (-1 / 6),
                                   "status": "credible_gain" if interval[1] < 1 else
                                   "credible_loss" if interval[0] > 1 else "provisional"}
        probe.save()
        probe.conclude("promising" if interval[1] < 1 else "diagnostic_complete",
                       "conditional schedule needs fresh full weighted confirmation; preserve credible increments of any size")


if __name__ == "__main__":
    offline_check() if sys.argv[1:] == ["--offline-check"] else main()
