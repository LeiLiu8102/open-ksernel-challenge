"""H31: six-load gate for conditionally fused finalize at bs1/bs8 only."""

from __future__ import annotations

import importlib.util
import math
from pathlib import Path
import statistics
import sys

import torch


HERE = Path(__file__).resolve().parent
PROBLEM = HERE.parent
ROOT = PROBLEM.parent
sys.path.insert(0, str(PROBLEM))
sys.path.insert(0, str(ROOT / "tools" / "h100"))
import reference  # noqa: E402
from bench import Timer  # noqa: E402
from probe import Probe  # noqa: E402


SEEDS = (101, 303, 505)
BATCHES = (1, 16, 32, 8, 128, 256)
REPS = 16
MAX_LOAD_REGRESSION = 1.01
PRESERVE_GAIN = 1.002


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    module.TUNE = False
    return module


def main() -> None:
    incumbent = _load(PROBLEM / "dev/versions/submission_e04.py", "h31_e04")
    candidate = _load(
        PROBLEM / "dev/versions/h18_fused_finalize.py", "h31_conditional_mf"
    )

    with Probe("H31", __file__) as probe:
        props = torch.cuda.get_device_properties(0)
        probe.check(
            "calibrated_h100",
            props.multi_processor_count == 132,
            observed=props.multi_processor_count,
            reason="H31 is registered for the calibrated 132-SM H100",
        )
        weights = reference.generate_weights(reference.WEIGHTS_SEED)
        incumbent_state = incumbent.prepare(weights)
        candidate_state = candidate.prepare(weights)
        for state, label in (
            (incumbent_state, "incumbent"),
            (candidate_state, "candidate"),
        ):
            probe.check(
                f"{label}_available",
                bool(state.get("mine") and state.get("merged")),
                observed={"mine": state.get("mine"), "merged": state.get("merged")},
                reason=f"{label} fast merged path must be available",
            )
            state["pdl"] = False

        candidate_state["plans"][1]["m"] = ("mf", 1, 1, 3, 2)
        candidate_state["plans"][8]["m"] = ("mf", 1, 1, 4, 2)
        selected = {
            bs: candidate_state["plans"][candidate._bucket(bs)]["m"]
            for bs in BATCHES
        }
        probe.result["plans"] = {str(k): v for k, v in selected.items()}
        probe.save()

        with probe.phase("checking"):
            for bs, seed in ((1, 901), (8, 908), (257, 1157)):
                data = reference.generate_input(bs, "ep8", seed=seed)
                out = candidate.kernel_fn(data, candidate_state)
                ok, message = reference.check_implementation(data, out, weights)
                probe.check(
                    f"correctness_bs{bs}",
                    ok,
                    observed=message,
                    reason=f"conditional fused candidate must pass bs{bs}",
                )

        timer = Timer(REPS)
        load_ratios = {}
        for bs in BATCHES:
            ratios = []
            for seed in SEEDS:
                data = reference.generate_input(bs, "ep8", seed=seed)

                def candidate_fn(data=data):
                    return candidate.kernel_fn(data, candidate_state)

                def incumbent_fn(data=data):
                    return incumbent.kernel_fn(data, incumbent_state)

                timing = probe.paired(
                    f"bs{bs}_seed{seed}",
                    candidate_fn,
                    incumbent_fn,
                    reps=REPS,
                    timer=timer,
                )
                if timing["speedup"] is None:
                    raise RuntimeError("non-positive timing prevents ratio")
                ratios.append(1.0 / timing["speedup"])
            load_ratios[bs] = math.exp(
                statistics.fmean(math.log(value) for value in ratios)
            )

        score_ratio = math.exp(
            statistics.fmean(math.log(value) for value in load_ratios.values())
        )
        score_speedup = 1.0 / score_ratio
        no_bad_load = all(value <= MAX_LOAD_REGRESSION for value in load_ratios.values())
        stable_increment = score_speedup >= PRESERVE_GAIN and no_bad_load
        probe.result["summary"] = {
            "candidate_over_incumbent_by_bs": load_ratios,
            "six_load_candidate_over_incumbent": score_ratio,
            "six_load_speedup": score_speedup,
            "max_load_regression": MAX_LOAD_REGRESSION,
            "preserve_gain": PRESERVE_GAIN,
        }
        probe.save()
        probe.check(
            "no_load_regression_over_1pct",
            no_bad_load,
            kind="diagnostic",
            observed=load_ratios,
            reason="a small aggregate gain should not hide a route-sensitive regression",
        )
        probe.check(
            "stable_increment",
            stable_increment,
            kind="diagnostic",
            observed=score_speedup,
            reason=(
                "preserve a conditional fused-finalize candidate only if the "
                "six-load gain is at least 0.2% with no load over 1% slower"
            ),
        )
        if stable_increment:
            probe.conclude(
                "promising",
                "conditional bs1/bs8 fused finalize is a stable combinable increment",
            )
        else:
            probe.conclude(
                "implementation_failed",
                "conditional fused finalize does not survive the six-load integration gate",
            )


if __name__ == "__main__":
    main()
