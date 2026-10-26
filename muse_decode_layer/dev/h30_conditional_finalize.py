"""H30: test MoE H31's conditional finalize in exact H25's full layer."""
from __future__ import annotations

import copy
import hashlib
import importlib.util
import math
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[2]
PROBLEM = ROOT / "muse_decode_layer"
SOURCE = PROBLEM / "dev/versions/submission_h25_bf16_b1.py"
sys.path[:0] = [str(PROBLEM), str(ROOT / "tools/h100")]
from probe import Probe

REPS = 48
INPUT_SEED = 20261023
ROUTERS = (None, 6608006631505695762)


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def main():
    with Probe("H30", __file__) as probe:
        import torch
        from bench import Timer, _scored_cases, _test_cases

        ref = load(PROBLEM / "reference.py", "reference_h30")
        sub = load(SOURCE, "submission_h30")
        probe.result["source_sha256"] = hashlib.sha256(SOURCE.read_bytes()).hexdigest()
        task = PROBLEM / "TASK.md"
        scored = _scored_cases(task)
        tests = _test_cases(task)
        probe.check("case_counts", len(scored) == 12 and len(tests) == 13,
                    observed=[len(scored), len(tests)], reason="use all TASK cases")
        summaries = {}
        for router_seed in ROUTERS:
            label = "fixed" if router_seed is None else "selected"
            with probe.phase("preparing"):
                weights = ref.generate_weights(ref.WEIGHTS_SEED, router_seed=router_seed)
                control = sub.prepare(weights)
                probe.check(f"{label}_cuda_plans", bool(control.get("mw")) and
                            all(b in control["cuda_plans"] for b in (1, 8)),
                            reason="require exact H25 CUDA expert path")
                candidate = dict(control)
                candidate["cuda_plans"] = copy.deepcopy(control["cuda_plans"])
                for bucket in (1, 8):
                    old = candidate["cuda_plans"][bucket]["m"]
                    probe.check(f"{label}_plan_{bucket}", old[0] == "m",
                                observed=old, reason="change only finalize policy")
                    candidate["cuda_plans"][bucket]["m"] = ("mf", *old[1:])
                for bucket in (1, 8):
                    _, nt, r, bps = candidate["cuda_plans"][bucket]["m"]
                    occ = control["mw"]["k"].occupancy(
                        f"gmf_n{nt}_r{r}", sub._smem_bytes(("b", nt, r, 1)))
                    probe.check(f"{label}_residency_{bucket}", occ >= bps,
                                observed={"ctas_per_sm": occ, "requested": bps},
                                reason="merged phase spin waits require co-residency")
                probe.result.setdefault("plans", {})[label] = candidate["cuda_plans"]
                probe.save()

            def data_for(raw, index):
                case = dict(raw)
                case.update(ref.case_fields({**case, "seed": INPUT_SEED + index}, weights))
                return ref.generate_input(**case, seed=INPUT_SEED + index)

            def checked(data, name, repeat=False):
                for side, state in (("candidate", candidate), ("control", control)):
                    raw = ref.collect(data, sub.kernel_fn(data, state))
                    ok, message = ref.check_implementation(data, raw, weights)
                    probe.check(name + "_" + side, ok, observed=message,
                                reason="full layer checker on both sides")
                    if repeat:
                        again = ref.collect(data, sub.kernel_fn(data, state))
                        ok, message = ref.check_implementation(data, again, weights)
                        probe.check(name + "_" + side + "_repeat", ok, observed=message,
                                    reason="repeat must independently pass the full checker")
                        probe.check(name + "_" + side + "_bitwise", torch.equal(raw, again),
                                    kind="diagnostic",
                                    reason="existing atomic reductions may change valid raw bytes")

            with probe.phase("checking"):
                # Smoke first on the two affected token counts; expand only when valid.
                for index in (0, 6):
                    data = data_for(scored[index][1], index)
                    checked(data, f"{label}_smoke_{index}", repeat=True)
                    del data
                if router_seed is None:
                    for index, case in enumerate(tests):
                        data = data_for(case, 100 + index)
                        checked(data, f"test_{index}")
                        del data

            timer = Timer(REPS)
            totals = {}
            median_totals = {}
            for index, (name, case, weight) in enumerate(scored):
                data = data_for(case, index)
                with probe.phase("checking"):
                    checked(data, f"{label}_scored_{index}",
                            repeat=data["config"]["tokens"] <= 8)
                timing = probe.paired(
                    f"{label}_{index}", lambda: sub.kernel_fn(data, candidate),
                    lambda: sub.kernel_fn(data, control), reps=REPS, timer=timer)
                probe.check(f"{label}_positive_{index}", timing["ratio_valid"],
                            reason="positive net times required for ratios")
                total = totals.setdefault(name, [0.0, 0.0])
                # Match judge weighting: infer candidate time from alternating paired ratios.
                total[0] += weight * timing["control_us"] / timing["speedup"]
                total[1] += weight * timing["control_us"]
                medians = median_totals.setdefault(name, [0.0, 0.0])
                medians[0] += weight * timing["candidate_us"]
                medians[1] += weight * timing["control_us"]
                del data
            ratios = {name: b / a for name, (a, b) in totals.items()}
            gm = math.exp(statistics.fmean(math.log(x) for x in ratios.values()))
            summaries[label] = {"router_seed": router_seed, "totals_us": totals,
                                "load_speedups": ratios, "geomean_speedup": gm,
                                "independent_median_totals_us": median_totals}
            probe.result["summary"] = summaries
            probe.save()
            del timer, candidate, control, weights
            torch.cuda.empty_cache()

        stable = all(s["geomean_speedup"] >= 1.002 and
                     min(s["load_speedups"].values()) >= 0.99
                     for s in summaries.values())
        probe.check("stable_increment", stable, kind="diagnostic", observed=summaries,
                    reason="preserve only >=0.2% on each router with no >1% load loss")
        probe.conclude("promising" if stable else "implementation_failed",
                       "preserve conditional finalize for combination" if stable else
                       "conditional finalize does not survive the full layer gate")


if __name__ == "__main__":
    main()
