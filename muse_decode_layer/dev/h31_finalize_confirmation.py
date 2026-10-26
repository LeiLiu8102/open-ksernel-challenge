"""H31: independently confirm H30's small finalize effect without a size cutoff."""
from __future__ import annotations

import copy
import hashlib
import math
from pathlib import Path
import random
import statistics
import sys

import h30_conditional_finalize as old

ROOT, PROBLEM, SOURCE = old.ROOT, old.PROBLEM, old.SOURCE
REPS = 128
SEEDS = (20261026, 20261126, 20261226)
BOOTSTRAPS = 2000
CHANGED = (0, 1, 6, 7)


def ratio(row, rng=None):
    a, b = row["candidate_samples_us"], row["control_samples_us"]
    assert len(a) == len(b) and len(a) % 2 == 0
    blocks = range(len(a) // 2)
    if rng is not None:
        blocks = [rng.randrange(len(a) // 2) for _ in blocks]
    indices = [i for block in blocks for i in (2 * block, 2 * block + 1)]
    return statistics.median(b[i] / a[i] for i in indices)


def attribution(rows, rng=None):
    """Six-load attribution: two changed loads, four provably identical paths."""
    grouped = {}
    for row in rows:
        grouped.setdefault(row["seed"], {})[row["case_index"]] = row
    seeds = list(grouped)
    if rng is not None:
        seeds = [rng.choice(seeds) for _ in seeds]
    loads = [[], []]
    for seed in seeds:
        for target, indices in enumerate(((0, 1), (6, 7))):
            base, candidate = 0.0, 0.0
            for index, weight in zip(indices, (46, 16)):
                row = grouped[seed][index]
                t = row["control_us"]
                base += weight * t
                candidate += weight * t / ratio(row, rng)
            loads[target].append(base / candidate)
    load_ratios = [math.exp(statistics.fmean(map(math.log, x))) for x in loads]
    return math.prod(load_ratios) ** (1 / 6), load_ratios


def summarize(rows, draws=BOOTSTRAPS):
    rng = random.Random(31312026)
    by_router = {label: [r for r in rows if r["router"] == label]
                 for label in ("fixed", "selected")}
    points = {label: attribution(values) for label, values in by_router.items()}
    samples = {label: [] for label in by_router}
    load_samples = {label: [[], []] for label in by_router}
    pooled = []
    for _ in range(draws):
        estimates = []
        for label, values in by_router.items():
            score, loads = attribution(values, rng)
            samples[label].append(score)
            for index, value in enumerate(loads):
                load_samples[label][index].append(value)
            estimates.append(score)
        pooled.append(math.sqrt(math.prod(estimates)))

    def interval(values):
        ordered = sorted(values)
        return [ordered[int(0.025 * (len(ordered) - 1))],
                ordered[int(0.975 * (len(ordered) - 1))]]

    report = {label: {"attributed_score": points[label][0],
                      "score_ci95": interval(samples[label]),
                      "changed_load_speedups": points[label][1],
                      "changed_load_ci95": [interval(x) for x in load_samples[label]]}
              for label in by_router}
    report["pooled"] = {"attributed_score": math.sqrt(math.prod(p[0] for p in points.values())),
                        "score_ci95": interval(pooled)}
    supported = report["pooled"]["score_ci95"][0] > 1 and all(
        report[label]["attributed_score"] > 1 and
        report[label]["score_ci95"][0] >= 0.999 and
        min(x[0] for x in report[label]["changed_load_ci95"]) >= 0.99
        for label in by_router)
    report["retained"] = supported
    return report


def offline_check():
    def rows(multiplier):
        return [{"router": label, "seed": seed, "case_index": index,
                 "candidate_samples_us": [100 / multiplier] * 16,
                 "control_samples_us": [100.0] * 16, "control_us": 100.0}
                for label in ("fixed", "selected") for seed in (1, 2, 3)
                for index in CHANGED]
    for multiplier in (0.99, 1.0, 1.01):
        result = summarize(rows(multiplier), 40)
        assert abs(result["pooled"]["attributed_score"] - multiplier ** (1 / 3)) < 1e-12
        assert result["retained"] == (multiplier > 1)
    print("H31 CPU block-bootstrap identity, positive and negative checks passed")


def main():
    from probe import Probe
    with Probe("H31", __file__) as probe:
        import torch
        from bench import Timer, _scored_cases
        ref = old.load(PROBLEM / "reference.py", "reference_h31")
        sub = old.load(SOURCE, "submission_h31")
        probe.result["source_sha256"] = hashlib.sha256(SOURCE.read_bytes()).hexdigest()
        cases = _scored_cases(PROBLEM / "TASK.md")
        records = []
        for label, router_seed in (("fixed", None), ("selected", 6608006631505695762)):
            with probe.phase("preparing"):
                weights = ref.generate_weights(ref.WEIGHTS_SEED, router_seed=router_seed)
                control = sub.prepare(weights)
                candidate = dict(control)
                candidate["cuda_plans"] = copy.deepcopy(control["cuda_plans"])
                for bucket in (1, 8):
                    plan = candidate["cuda_plans"][bucket]["m"]
                    candidate["cuda_plans"][bucket]["m"] = ("mf", *plan[1:])
                    _, nt, r, bps = candidate["cuda_plans"][bucket]["m"]
                    occ = control["mw"]["k"].occupancy(
                        f"gmf_n{nt}_r{r}", sub._smem_bytes(("b", nt, r, 1)))
                    probe.check(f"{label}_residency_{bucket}", occ >= bps, observed=occ,
                                reason="preserve H30's physically resident merged geometry")
                probe.check(label + "_unchanged_paths", all(
                    candidate["cuda_plans"][k] == v for k, v in control["cuda_plans"].items()
                    if k not in (1, 8)), reason="only token 1/8 dispatch changes")
            timer = Timer(REPS)
            for seed in SEEDS:
                for index in CHANGED:
                    case = dict(cases[index][1])
                    case.update(ref.case_fields({**case, "seed": seed + index}, weights))
                    data = ref.generate_input(**case, seed=seed + index)
                    name = f"{label}_{seed}_{index}"
                    with probe.phase("checking"):
                        for side, state in (("candidate", candidate), ("control", control)):
                            for repeat in range(2):
                                raw = ref.collect(data, sub.kernel_fn(data, state))
                                ok, message = ref.check_implementation(data, raw, weights)
                                probe.check(f"{name}_{side}_{repeat}", ok, observed=message,
                                            reason="formal checker on each repeated output")
                    timing = probe.paired(name, lambda: sub.kernel_fn(data, candidate),
                                          lambda: sub.kernel_fn(data, control), reps=REPS, timer=timer)
                    probe.check(name + "_positive", timing["ratio_valid"],
                                reason="unclamped positive paired samples")
                    records.append({"router": label, "seed": seed, "case_index": index, **timing})
                    del data
            del timer, raw, control, candidate, weights
            torch.cuda.empty_cache()
        with probe.phase("analyzing"):
            report = summarize(records)
            probe.result["summary"] = report
            probe.result["attribution_note"] = (
                "Changed-path attribution only: four unchanged loads have factor 1 by source dispatch identity; "
                "not a complete observed score. Bootstrap resamples independent inputs and adjacent "
                "alternating-order pairs; intervals do not establish H200 transfer.")
            probe.save()
        positive = all(report[x]["attributed_score"] > 1 for x in ("fixed", "selected"))
        probe.conclude("promising" if report["retained"] else "diagnostic_complete",
                       "retain small independently supported finalize ingredient; compose and fully validate" if
                       report["retained"] else "positive but unresolved provisional ingredient" if positive else
                       "independent confirmation does not support this ingredient")


if __name__ == "__main__":
    if sys.argv[1:] == ["--offline-check"]:
        offline_check()
    else:
        main()
