"""H41: complete same-input validation of static H31/H40 versus judged E04."""
from __future__ import annotations

import hashlib
import math
import random
import statistics

import h31_conditional_fused_finalize as h31
from probe import Probe

BATCHES = (1, 16, 32, 8, 128, 256)
SEEDS = (4567, 6789, 8901)
REPS = 48
PAIRS = (("h31_e04", "h31", "e04"), ("h40_e04", "h40", "e04"), ("h40_h31", "h40", "h31"))


def interval(samples):
    rng = random.Random(414567)
    draws = []
    for _ in range(1000):
        indices = [rng.randrange(len(SEEDS)) for _ in SEEDS]
        logs = []
        for bs in BATCHES:
            for index in indices:
                pairs = samples[bs][index]
                ratios = [rng.choice(pairs) for _ in pairs]
                logs.append(math.log(1 / statistics.median(1 / ratio for ratio in ratios)))
        draws.append(math.exp(-statistics.fmean(logs)))
    draws.sort()
    return [draws[24], draws[974]]


def main():
    paths = {"e04": h31.HERE / "versions/submission_e04.py",
             "h31": h31.HERE / "versions/submission_h31_static.py",
             "h40": h31.HERE / "versions/submission_h40_static.py"}
    modules = {label: h31._load(path, "h41_" + label) for label, path in paths.items()}
    with Probe("H41", __file__) as probe:
        probe.result["source_sha256"] = {label: hashlib.sha256(path.read_bytes()).hexdigest()
                                        for label, path in paths.items()}
        weights = h31.reference.generate_weights(h31.reference.WEIGHTS_SEED)
        states = {}
        for label, module in modules.items():
            states[label] = module.prepare(weights)
            probe.check(label + "_fast", bool(states[label].get("mine") and states[label].get("merged")),
                        reason="all self-contained prepared candidates require original correctness guards and fast path")
            states[label]["pdl"] = False
        probe.result["plans"] = {label: state["plans"] for label, state in states.items()}
        tests = ((4, "normal"), (33, "normal"), (257, "normal"), (128, "skewed"), (1, "normal"))
        with probe.phase("checking"):
            for index, (bs, dist) in enumerate(tests):
                data = h31.reference.generate_input(bs, "ep8", seed=41000 + index, dist=dist)
                for label, module in modules.items():
                    ok, msg = h31.reference.check_implementation(data, module.kernel_fn(data, states[label]), weights)
                    probe.check(f"test_{label}_{index}", ok, observed=msg, reason="all five TASK tests on each exact source")
        timer = h31.Timer(REPS)
        samples = {name: {bs: [] for bs in BATCHES} for name, _, _ in PAIRS}
        ratios = {name: {bs: [] for bs in BATCHES} for name, _, _ in PAIRS}
        for bs in BATCHES:
            for seed in SEEDS:
                data = h31.reference.generate_input(bs, "ep8", seed=seed)
                with probe.phase("checking"):
                    for label, module in modules.items():
                        for repeat in (0, 1):
                            ok, msg = h31.reference.check_implementation(data, module.kernel_fn(data, states[label]), weights)
                            probe.check(f"check_{label}_{bs}_{seed}_{repeat}", ok, observed=msg,
                                        reason="each scored input and repeat passes full numerical checker")
                for name, candidate, control in PAIRS:
                    timing = probe.paired(f"{name}_bs{bs}_seed{seed}",
                        lambda: modules[candidate].kernel_fn(data, states[candidate]),
                        lambda: modules[control].kernel_fn(data, states[control]), reps=REPS, timer=timer)
                    probe.check(f"positive_{name}_{bs}_{seed}", timing["ratio_valid"], reason="positive unclamped paired timing")
                    ratios[name][bs].append(1 / timing["speedup"])
                    samples[name][bs].append([a / b for a, b in zip(timing["candidate_samples_us"], timing["control_samples_us"])])
        summary = {}
        for name, _, _ in PAIRS:
            loads = {bs: math.exp(statistics.fmean(math.log(x) for x in values)) for bs, values in ratios[name].items()}
            speedup = math.exp(-statistics.fmean(math.log(x) for x in loads.values()))
            ci = interval(samples[name])
            summary[name] = {"load_ratios": loads, "per_seed_ratios": ratios[name], "speedup": speedup,
                             "bootstrap95": ci, "status": "credible_gain" if ci[0] > 1 else
                             "credible_loss" if ci[1] < 1 else "provisional"}
        probe.result["summary"] = summary
        probe.save()
        probe.conclude("promising" if summary["h31_e04"]["bootstrap95"][0] > 1 else "diagnostic_complete",
                       "select supported static local candidate; no ingredient-size cutoff and no automatic official submission")


if __name__ == "__main__":
    main()
