"""H32: time exact unchanged H19 after correcting its zero-spill censoring.

No plan, source, precision or geometry change. Spills are measured diagnostics;
actual correctness/repeat/launch capacity determine whether timing is valid.
"""

from __future__ import annotations

import argparse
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

    with Probe("H32", __file__) as probe:
        variant = _load(HERE / "versions/h19_d1_single.py", "h32_exact_h19")
        baseline = _load(HERE / "h08.py", "h32_h08_control")
        records = []
        timer = None
        for seed in (20261023, 20261106):
            label = f"d1_s{seed}"
            data = reference.generate_input(batch=1, ctx=80000, heads="tp8", layer="sliding",
                page=1, q_len=1, spread="fixed", dist="soft", seed=seed)
            candidate = lambda: variant.kernel_fn(data)
            control = lambda: baseline.kernel_fn(data)
            with probe.phase("checking"):
                raw = reference.collect(data, candidate())
                passed, message = reference.check_implementation(data, raw)
                probe.check(label + "_spec", passed, observed=message)
                probe.check(label + "_repeat", torch.equal(raw, reference.collect(data, candidate())))
                ck = variant.compiled_kernel()
                control()
                resources = {}
                for name, kernel in (("candidate", ck), ("control", baseline._STATE["k"])):
                    resources[name] = codegen(kernel, probe.output.parent / (label + "_" + name + ".ptx"))
                    resources[name]["ctas_per_sm"] = cp.cuda.driver.occupancyMaxActiveBlocksPerMultiprocessor(
                        int(kernel.function), 256, kernel.metadata.shared)
                    probe.check(label + "_" + name + "_capacity", resources[name]["ctas_per_sm"] >= 1,
                        observed=resources[name])
                row = {"seed": seed, "resources": resources, "checker": message}
            if timer is None:
                timer = Timer(args.reps)
            timing = probe.paired(label, candidate, control, reps=args.reps, timer=timer)
            interval = ratio_interval(timing["candidate_samples_us"], timing["control_samples_us"], seed=3201)
            row.update(timing=timing, paired_interval=interval)
            records.append(row)
            probe.result["records"] = records
            probe.save()
            print(f"H32 {label}: H19={timing['candidate_us']:.3f}us H08={timing['control_us']:.3f}us "
                  f"ratio={interval['median']:.6f} [{interval['low95']:.6f},{interval['high95']:.6f}]", flush=True)
            del data, raw
        positive = all(r["paired_interval"]["low95"] > 1 for r in records)
        negative = all(r["paired_interval"]["high95"] < 1 for r in records)
        probe.conclude("promising" if positive else "implementation_failed" if negative else "diagnostic_complete",
            "Exact unchanged H19 has positive timing evidence; preserve despite spills and old20percent target."
            if positive else "Exact unchanged H19 is now rejected by measured performance, not the old zero-spill predicate."
            if negative else "Exact unchanged H19 timing remains unresolved; preserve measured evidence without a sweep.")


if __name__ == "__main__":
    main()
