"""H38: fresh-routing weighted confirmation of H36 combined with H31."""
from __future__ import annotations

import math
import random
import statistics

import h31_conditional_fused_finalize as h31
import h36_two_stage_nt4 as h36
from probe import Probe

SEEDS = (909, 1212, 1515, 1818, 2121, 2424, 2727)
BATCHES = (1, 16, 32, 8, 128, 256)
REPS = 48


def bootstrap(samples):
    rng = random.Random(380909)
    score_draws, bs256_draws = [], []
    for _ in range(1000):
        indices = [rng.randrange(len(SEEDS)) for _ in SEEDS]
        load_logs = []
        for bs in BATCHES:
            values = []
            for index in indices:
                pairs = samples[bs][index]
                draws = [rng.choice(pairs) for _ in pairs]
                values.append(math.log(1 / statistics.median(1 / value for value in draws)))
            load_logs.append(statistics.fmean(values))
        score_draws.append(math.exp(-statistics.fmean(load_logs)))
        bs256_draws.append(math.exp(load_logs[-1]))
    score_draws.sort()
    bs256_draws.sort()
    return {"score_speedup95": [score_draws[24], score_draws[974]],
            "bs256_ratio95": [bs256_draws[24], bs256_draws[974]]}


def main():
    control = h31._load(h36.BASE, "h38_h31")
    candidate = h31._load(h36.BASE, "h38_h31_h36")
    candidate.CUDA_SRC = h36.source(candidate.CUDA_SRC)
    original_smem = candidate._smem_bytes
    candidate._smem_bytes = lambda spec: (66688 if spec[0] == "b" and spec[1] == 4 else original_smem(spec))
    candidate.DEFAULT_PLANS[256]["m"] = ("m", 4, 1, 3)
    with Probe("H38", __file__) as probe:
        weights = h31.reference.generate_weights(h31.reference.WEIGHTS_SEED)
        states = []
        for module, label in ((control, "control"), (candidate, "candidate")):
            state = module.prepare(weights)
            probe.check(label + "_fast", bool(state.get("mine") and state.get("merged")),
                        reason="both original prepare checks and production fast path")
            state["pdl"] = False
            state["plans"][1]["m"] = ("mf", 1, 1, 3, 2)
            state["plans"][8]["m"] = ("mf", 1, 1, 4, 2)
            states.append(state)
        tests = ((4, "normal"), (33, "normal"), (257, "normal"), (128, "skewed"), (1, "normal"))
        with probe.phase("checking"):
            for index, (bs, dist) in enumerate(tests):
                data = h31.reference.generate_input(bs, "ep8", seed=38000 + index, dist=dist)
                for module, state, label in ((control, states[0], "control"), (candidate, states[1], "candidate")):
                    ok, msg = h31.reference.check_implementation(data, module.kernel_fn(data, state), weights)
                    probe.check(f"test_{label}_{index}", ok, observed=msg, reason="all five TASK correctness tests")
        timer = h31.Timer(REPS)
        samples, ratios = {}, {}
        for bs in BATCHES:
            samples[bs], ratios[bs] = [], []
            for seed in SEEDS:
                data = h31.reference.generate_input(bs, "ep8", seed=seed)
                with probe.phase("checking"):
                    for module, state, label in ((control, states[0], "control"), (candidate, states[1], "candidate")):
                        for repeat in (0, 1):
                            ok, msg = h31.reference.check_implementation(data, module.kernel_fn(data, state), weights)
                            probe.check(f"check_{label}_{bs}_{seed}_{repeat}", ok, observed=msg,
                                        reason="every scored input and repeat passes full numerical checker")
                timing = probe.paired(f"bs{bs}_seed{seed}",
                                      lambda: candidate.kernel_fn(data, states[1]),
                                      lambda: control.kernel_fn(data, states[0]), reps=REPS, timer=timer)
                probe.check(f"positive_{bs}_{seed}", timing["ratio_valid"], reason="positive unclamped times")
                ratios[bs].append(1 / timing["speedup"])
                samples[bs].append([a / b for a, b in zip(timing["candidate_samples_us"], timing["control_samples_us"])])
        load_ratios = {bs: math.exp(statistics.fmean(math.log(x) for x in values)) for bs, values in ratios.items()}
        speedup = math.exp(-statistics.fmean(math.log(x) for x in load_ratios.values()))
        interval = bootstrap(samples)
        credible = interval["score_speedup95"][0] > 1
        probe.result["summary"] = {"load_ratios": load_ratios, "per_seed_ratios": ratios,
            "increment_over_h31": speedup, **interval,
            "projected_combination_with_h31_historical": 1.016125 * speedup,
            "status": "credible_gain" if credible else "credible_loss" if interval["score_speedup95"][1] < 1 else "provisional"}
        probe.save()
        probe.conclude("promising" if credible else "diagnostic_complete",
                       "retain any credible weighted increment; historical multiplier is not exact E04 validation or judge evidence")


if __name__ == "__main__":
    main()
