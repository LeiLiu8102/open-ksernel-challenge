"""H29: allowed FP8-Q flags at fixed current verify-sliding production plans."""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "tools/h100"))
sys.path.insert(0, str(HERE))
from h26_production_fp8_probe import codegen, ratio_interval


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reps", type=int, default=101)
    args = parser.parse_args()
    import cupy as cp
    import torch
    from bench import Timer, _load
    from probe import Probe
    sys.path.insert(0, str(HERE.parent))
    import reference

    with Probe("H29", __file__) as probe:
        baseline = _load(HERE / "versions/h27_fp8_bn32.py", "h29_control")
        variant = _load(HERE / "versions/h29_fp8_verify_sliding.py", "h29_candidate")
        records = []
        timer = None
        for seed in (20261030, 20261031):
            for batch in (1, 16, 32):
                label = f"b{batch}_s{seed}"
                data = reference.generate_input(batch=batch, ctx=80000, heads="tp8", layer="sliding",
                    page=1, q_len=8, spread="fixed" if batch == 1 else "agentic", dist="soft", seed=seed)
                candidate = lambda: variant.kernel_fn(data)
                control = lambda: baseline.kernel_fn(data)
                with probe.phase("checking"):
                    raw = reference.collect(data, candidate())
                    passed, message = reference.check_implementation(data, raw)
                    probe.check(label + "_spec", passed, observed=message)
                    probe.check(label + "_repeat", torch.equal(raw, reference.collect(data, candidate())))
                    candidate_kernel = variant._STATE["k"]
                    control()
                    control_kernel = baseline._STATE["k"]
                    resources = {}
                    for name, kernel in (("candidate", candidate_kernel), ("control", control_kernel)):
                        resources[name] = codegen(kernel, probe.output.parent / (label + "_" + name + ".ptx"))
                        occupancy = cp.cuda.driver.occupancyMaxActiveBlocksPerMultiprocessor(
                            int(kernel.function), 256, kernel.metadata.shared)
                        resources[name]["ctas_per_sm"] = occupancy
                        probe.check(label + "_" + name + "_capacity", occupancy >= 1, observed=resources[name])
                    row = {"batch": batch, "seed": seed, "resources": resources, "checker": message}
                if timer is None:
                    timer = Timer(args.reps)
                timing = probe.paired(label, candidate, control, reps=args.reps, timer=timer)
                interval = ratio_interval(timing["candidate_samples_us"], timing["control_samples_us"], seed=2901)
                row.update(timing=timing, paired_interval=interval)
                records.append(row)
                probe.result["records"] = records
                probe.save()
                print(f"H29 {label}: FP8={timing['candidate_us']:.3f}us FP16={timing['control_us']:.3f}us "
                      f"ratio={interval['median']:.6f} [{interval['low95']:.6f},{interval['high95']:.6f}]", flush=True)
                del data, raw
        selected = [b for b in (1, 16, 32) if all(r["paired_interval"]["low95"] > 1
            for r in records if r["batch"] == b)]
        probe.result["positive_both_inputs_batches"] = selected
        estimates = {}
        for seed in (20261030, 20261031):
            gains = []
            for row in (r for r in records if r["seed"] == seed and r["batch"] in selected):
                s, f = {1: (14.32, 27.44), 16: (22.32, 172.72), 32: (32.112, 336.816)}[row["batch"]]
                factor = row["timing"]["candidate_us"] / row["timing"]["control_us"]
                gains.append((46*s+16*f)/(46*s*factor+16*f))
            estimates[str(seed)] = math.prod(gains)**(1/6)
        probe.result["estimated_selected_incremental_problem_gain_using_h28_calls"] = estimates
        probe.conclude("promising" if selected else "diagnostic_complete",
            f"Per-shape positive evidence on both inputs retained for batches {selected}; unresolved or losing flags are not composed.")


if __name__ == "__main__":
    main()
