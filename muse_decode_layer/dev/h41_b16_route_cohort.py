"""H41: larger independent routing cohort for the provisional B16 sliding FP8 path."""
from __future__ import annotations

import hashlib
import math
import random
import statistics

import h30_conditional_finalize as common
from h31_finalize_confirmation import ratio

ROOT, PROBLEM = common.ROOT, common.PROBLEM
CANDIDATE = PROBLEM / "dev/versions/submission_h39_b16_sliding_fp8.py"
CONTROL = PROBLEM / "dev/versions/submission_h33_fp8_attention.py"
ROUTER_SEEDS = tuple(20271027010 + i for i in range(1, 8))
INPUT_SEEDS = (2027104101, 2027104201, 2027104301)
REPS = 96
BOOTSTRAPS = 2000
SLIDING_INDEX = 8
FULL_INDEX = 9


def _cohorts(rows):
    grouped = {}
    for row in rows:
        grouped.setdefault(row["router_seed"], {}).setdefault(row["input_seed"], {})[
            row["case_index"]
        ] = row
    return grouped


def estimate(rows, rng=None, attributed=True):
    """Expected verify16-load and six-load contribution over routers and inputs."""
    grouped = _cohorts(rows)
    routers = list(grouped)
    if rng is not None:
        routers = [rng.choice(routers) for _ in routers]
    load_speedups = []
    sliding_speedups = []
    for router_seed in routers:
        inputs = list(grouped[router_seed])
        if rng is not None:
            inputs = [rng.choice(inputs) for _ in inputs]
        for input_seed in inputs:
            pair = grouped[router_seed][input_seed]
            sliding, full = pair[SLIDING_INDEX], pair[FULL_INDEX]
            rs = ratio(sliding, rng)
            rf = 1.0 if attributed else ratio(full, rng)
            base = 46 * sliding["control_us"] + 16 * full["control_us"]
            candidate = 46 * sliding["control_us"] / rs + 16 * full["control_us"] / rf
            load_speedups.append(base / candidate)
            sliding_speedups.append(rs)
    load = math.exp(statistics.fmean(map(math.log, load_speedups)))
    return load ** (1 / 6), load, sliding_speedups


def summarize(rows, draws=BOOTSTRAPS):
    rng = random.Random(4127102026)

    def interval(values):
        ordered = sorted(values)
        return [ordered[int((len(ordered) - 1) * q)] for q in (0.025, 0.975)]

    attributed_point = estimate(rows, attributed=True)
    observed_point = estimate(rows, attributed=False)
    attributed_draws, observed_draws = [], []
    load_draws = []
    for _ in range(draws):
        score, load, _ = estimate(rows, rng, attributed=True)
        attributed_draws.append(score)
        load_draws.append(load)
        observed_draws.append(estimate(rows, rng, attributed=False)[0])

    direct = sorted(attributed_point[2])
    tail_p10 = direct[int(0.10 * (len(direct) - 1))]
    report = {
        "attributed": {
            "overall_score": attributed_point[0],
            "overall_ci95": interval(attributed_draws),
            "verify16_load_speedup": attributed_point[1],
            "verify16_load_ci95": interval(load_draws),
        },
        "observed": {
            "overall_score": observed_point[0],
            "overall_ci95": interval(observed_draws),
            "verify16_load_speedup": observed_point[1],
        },
        "direct_sliding": {
            "geomean": math.exp(statistics.fmean(map(math.log, direct))),
            "minimum": direct[0],
            "p10": tail_p10,
            "maximum": direct[-1],
            "cohorts": len(direct),
        },
    }
    report["retained"] = (
        report["attributed"]["overall_ci95"][0] > 1.0
        and tail_p10 >= 0.95
        and direct[0] >= 0.90
    )
    report["negative"] = (
        report["attributed"]["overall_ci95"][1] < 1.0
        or tail_p10 < 0.95
        or direct[0] < 0.90
    )
    return report


def offline_check():
    def synthetic(multiplier):
        rows = []
        for router_seed in range(7):
            for input_seed in range(3):
                for case_index in (SLIDING_INDEX, FULL_INDEX):
                    value = multiplier if case_index == SLIDING_INDEX else 1.0
                    rows.append(
                        {
                            "router_seed": router_seed,
                            "input_seed": input_seed,
                            "case_index": case_index,
                            "candidate_samples_us": [100 / value] * 16,
                            "control_samples_us": [100.0] * 16,
                            "candidate_us": 100 / value,
                            "control_us": 100.0,
                        }
                    )
        return rows

    for multiplier in (0.99, 1.0, 1.01):
        result = summarize(synthetic(multiplier), 40)
        assert result["retained"] == (multiplier > 1)
        assert result["negative"] == (multiplier < 1)
    print("H41 CPU hierarchical estimator identity/positive/negative checks passed")


def main():
    from probe import Probe

    with Probe("H41", __file__) as probe:
        import torch
        from bench import Timer, _scored_cases

        ref = common.load(PROBLEM / "reference.py", "reference_h41")
        sub = common.load(CANDIDATE, "submission_h41")
        base = common.load(CONTROL, "control_h41")
        cases = _scored_cases(PROBLEM / "TASK.md")
        probe.result["source_hashes"] = {
            "candidate": hashlib.sha256(CANDIDATE.read_bytes()).hexdigest(),
            "control": hashlib.sha256(CONTROL.read_bytes()).hexdigest(),
        }
        probe.check(
            "cohort_shape",
            len(ROUTER_SEEDS) == 7 and len(INPUT_SEEDS) == 3 and len(cases) == 12,
            reason="fixed preregistered seven-router by three-input cohort",
        )
        rows = []
        routing_work = []
        for router_seed in ROUTER_SEEDS:
            with probe.phase("preparing"):
                weights = ref.generate_weights(ref.WEIGHTS_SEED, router_seed=router_seed)
                state, control = sub.prepare(weights), base.prepare(weights)
                probe.check(
                    f"router_{router_seed}_actual_paths",
                    state["attn_mode"][(16, 8, True)][0] == "at"
                    and control["attn_mode"][(16, 8, True)][0] == "fused",
                    reason="candidate uses the retained B16 AT-FP8 route; control uses production fused route",
                )

            def data_for(case_index, input_seed):
                raw = dict(cases[case_index][1])
                seed = input_seed + case_index
                raw.update(ref.case_fields({**raw, "seed": seed}, weights))
                return ref.generate_input(**raw, seed=seed)

            timer = Timer(REPS)
            for input_seed in INPUT_SEEDS:
                for case_index in (SLIDING_INDEX, FULL_INDEX):
                    data = data_for(case_index, input_seed)
                    outputs = {}
                    counts = {}
                    with probe.phase("checking"):
                        for side, module, prepared in (
                            ("candidate", sub, state),
                            ("control", base, control),
                        ):
                            for repeat in range(2):
                                result = module.kernel_fn(data, prepared)
                                output = ref.collect(data, result)
                                ok, message = ref.check_implementation(data, output, weights)
                                probe.check(
                                    f"{router_seed}_{input_seed}_{case_index}_{side}_{repeat}",
                                    ok,
                                    observed=message,
                                    reason="unmodified full routing/output/row/cache checker",
                                )
                            outputs[side] = result[2].clone()
                            local = outputs[side].reshape(-1).to(torch.int64) - data[
                                "local_start"
                            ].to(torch.int64)
                            local = local[(local >= 0) & (local < 32)]
                            values = torch.bincount(local, minlength=32).cpu().tolist()
                            counts[side] = {
                                "expert_counts": values,
                                "routes": sum(values),
                                "active_experts": sum(x > 0 for x in values),
                                "chunks16": sum((x + 15) // 16 for x in values),
                            }
                    name = f"r{router_seed}_i{input_seed}_c{case_index}"
                    timing = probe.paired(
                        name,
                        lambda: sub.kernel_fn(data, state),
                        lambda: base.kernel_fn(data, control),
                        reps=REPS,
                        timer=timer,
                    )
                    probe.check(name + "_positive", timing["ratio_valid"])
                    rows.append(
                        {
                            "router_seed": router_seed,
                            "input_seed": input_seed,
                            "case_index": case_index,
                            **timing,
                        }
                    )
                    routing_work.append(
                        {
                            "router_seed": router_seed,
                            "input_seed": input_seed,
                            "case_index": case_index,
                            "differing_topk_entries": int(
                                (outputs["candidate"] != outputs["control"]).sum()
                            ),
                            "counts": counts,
                        }
                    )
                    del data, outputs
            del timer, state, control, weights
            torch.cuda.empty_cache()

        with probe.phase("analyzing"):
            report = summarize(rows)
            probe.result["summary"] = report
            probe.result["routing_work"] = routing_work
            probe.save()
        if report["retained"]:
            outcome = "promising"
            conclusion = "retain B16 sliding FP8 as a small expected-value ingredient"
        elif report["negative"]:
            outcome = "diagnostic_complete"
            conclusion = "reject this B16 sliding composition under expected-value or tail-risk evidence"
        else:
            outcome = "diagnostic_complete"
            conclusion = "keep B16 sliding FP8 provisional; uncertainty still crosses zero"
        probe.conclude(outcome, conclusion)


if __name__ == "__main__":
    main()
