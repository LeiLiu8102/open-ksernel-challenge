"""H39: transfer retained sliding FP8 plans through actual layer dispatch."""
from __future__ import annotations

import hashlib
import math
from pathlib import Path
import random
import statistics
import sys

import h30_conditional_finalize as common
from h31_finalize_confirmation import ratio

ROOT, PROBLEM = common.ROOT, common.PROBLEM
CANDIDATE = PROBLEM / "dev/versions/submission_h39_b16_sliding_fp8.py"
CONTROL = PROBLEM / "dev/versions/submission_h33_fp8_attention.py"
SEEDS = (20261109, 20261209, 20261309)
REPS = 128


def estimate(rows, rng=None, attributed=False):
    groups = {}
    for row in rows:
        groups.setdefault(row["seed"], []).append(row)
    seeds = list(groups)
    if rng is not None:
        seeds = [rng.choice(seeds) for _ in seeds]
    values = {}
    for seed in seeds:
        totals = {}
        for row in groups[seed]:
            a, b = totals.setdefault(row["load"], [0.0, 0.0])
            t = row["weight"] * row["control_us"]
            totals[row["load"]] = [a + t / (ratio(row, rng) if not attributed or row["case_index"] == 8 else 1.0), b + t]
        for name, (a, b) in totals.items():
            values.setdefault(name, []).append(b / a)
    loads = {name: math.exp(statistics.fmean(map(math.log, x))) for name, x in values.items()}
    return math.exp(statistics.fmean(map(math.log, loads.values()))), loads


def summary(rows, attributed=False):
    rng = random.Random(39312026)
    groups = {name: [r for r in rows if r["router"] == name] for name in ("fixed", "selected")}
    points = {name: estimate(values, attributed=attributed) for name, values in groups.items()}
    draws = {name: [] for name in groups}
    load_draws = {name: {k: [] for k in points[name][1]} for name in groups}
    pooled = []
    for _ in range(2000):
        current = []
        for name, values in groups.items():
            score, loads = estimate(values, rng, attributed)
            draws[name].append(score)
            current.append(score)
            for key, value in loads.items():
                load_draws[name][key].append(value)
        pooled.append(math.sqrt(math.prod(current)))

    def ci(values):
        ordered = sorted(values)
        return [ordered[int((len(ordered) - 1) * q)] for q in (0.025, 0.975)]

    result = {name: {"full_score": points[name][0], "score_ci95": ci(draws[name]),
                     "load_speedups": points[name][1],
                     "load_ci95": {k: ci(x) for k, x in load_draws[name].items()}}
              for name in groups}
    result["pooled"] = {"full_score": math.sqrt(math.prod(p[0] for p in points.values())),
                        "score_ci95": ci(pooled)}
    result["retained"] = result["pooled"]["score_ci95"][0] > 1 and all(
        result[name]["full_score"] > 1 and
        min(v[0] for v in result[name]["load_ci95"].values()) >= 0.99
        for name in groups)
    return result


def main():
    from probe import Probe
    with Probe("H39", __file__) as probe:
        import torch
        from bench import Timer, _scored_cases, _test_cases
        ref = common.load(PROBLEM / "reference.py", "reference_h39")
        sub = common.load(CANDIDATE, "submission_h39")
        base = common.load(CONTROL, "control_h39")
        probe.result["source_hashes"] = {"candidate": hashlib.sha256(CANDIDATE.read_bytes()).hexdigest(),
                                         "control": hashlib.sha256(CONTROL.read_bytes()).hexdigest()}
        cases = _scored_cases(PROBLEM / "TASK.md")
        tests = _test_cases(PROBLEM / "TASK.md")
        probe.check("case_counts", len(cases) == 12 and len(tests) == 13)
        rows = []
        for label, router_seed in (("fixed", None), ("selected", 6608006631505695762)):
            with probe.phase("preparing"):
                weights = ref.generate_weights(ref.WEIGHTS_SEED, router_seed=router_seed)
                state = sub.prepare(weights)
                control = base.prepare(weights)
                probe.check(label + "_fast_paths", bool(state.get("mw") and control.get("mw")) and
                            all(state["attn_mode"][(b, 8, True)][0] == "at" for b in (16,)),
                            reason="all candidate verify-sliding routes must use retained upstream FP8 plans")

            def data_for(raw, seed):
                case = dict(raw)
                case.update(ref.case_fields({**case, "seed": seed}, weights))
                return ref.generate_input(**case, seed=seed)

            def check(data, name, repeat=False):
                for side, module, prepared in (("candidate", sub, state), ("control", base, control)):
                    for rep in range(2 if repeat else 1):
                        output = ref.collect(data, module.kernel_fn(data, prepared))
                        ok, message = ref.check_implementation(data, output, weights)
                        probe.check(f"{name}_{side}_{rep}", ok, observed=message,
                                    reason="unmodified formal routing/output/row/cache checker")

            with probe.phase("checking"):
                if label == "fixed":
                    for index, case in enumerate(tests):
                        data = data_for(case, 20261409 + index)
                        check(data, f"test{index}")
                        del data
            timer = Timer(REPS)
            for seed in SEEDS:
                for index, (load, case, weight) in enumerate(cases):
                    data = data_for(case, seed + index)
                    name = f"{label}_{seed}_{index}"
                    with probe.phase("checking"):
                        check(data, name, repeat=index == 8)
                    timing = probe.paired(name, lambda: sub.kernel_fn(data, state),
                                          lambda: base.kernel_fn(data, control), reps=REPS, timer=timer)
                    probe.check(name + "_positive", timing["ratio_valid"])
                    rows.append({"router": label, "seed": seed, "load": load, "weight": weight, "case_index": index, **timing})
                    del data
            del timer, state, control, weights
            torch.cuda.empty_cache()
        with probe.phase("analyzing"):
            result = summary(rows)
            attributed = summary(rows, attributed=True)
            result["attributed"] = attributed
            # Inspect changed routes individually; whole-score gains cannot hide a credible route loss.
            case_rng = random.Random(39392026)
            changed = {}
            for router in ("fixed", "selected"):
                for index in (8,):
                    selected = [r for r in rows if r["router"] == router and r["case_index"] == index]
                    point = math.exp(statistics.fmean(math.log(ratio(r)) for r in selected))
                    draws = []
                    for _ in range(2000):
                        draws.append(math.exp(statistics.fmean(math.log(ratio(case_rng.choice(selected), case_rng)) for _ in selected)))
                    draws.sort()
                    changed[f"{router}_{index}"] = {"speedup": point, "ci95": [draws[49], draws[1949]]}
            result["changed_cases"] = changed
            result["retained"] = attributed["retained"] and all(v["ci95"][0] > 1 for v in changed.values()) and all(min(ci[0] for ci in result[r]["load_ci95"].values()) >= 0.99 for r in ("fixed", "selected"))
            probe.result["summary"] = result
            probe.save()
        probe.conclude("promising" if result["retained"] else "diagnostic_complete",
                       "retain supported sliding FP8 layer composition" if result["retained"] else
                       "inspect changed paths individually; preserve positive uncertain ingredients")


if __name__ == "__main__":
    main()
