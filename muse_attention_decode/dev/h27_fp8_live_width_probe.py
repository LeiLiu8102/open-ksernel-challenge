"""H27: one production BN64->BN32 live-width change after native-FP8 H26.

No sweep: 5 stages, 4 warps, 16 splits and all numerical paths stay fixed.
"""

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
    parser.add_argument("--reps", type=int, default=61)
    args = parser.parse_args()
    import cupy as cp
    import torch
    from bench import Timer, _load
    from probe import Probe
    sys.path.insert(0, str(HERE.parent))
    import reference

    with Probe("H27", __file__) as probe:
        baseline = _load(HERE / "versions/h26_fp8_verify.py", "h27_control")
        variant = _load(HERE / "versions/h27_fp8_bn32.py", "h27_candidate")
        records = []
        timer = None
        for seed in (20261027, 20261028):
            label = f"b32_s{seed}"
            data = reference.generate_input(batch=32, ctx=80000, heads="tp8", layer="full",
                page=1, q_len=8, spread="agentic", dist="coherent", seed=seed)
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
                        int(kernel.function), 128, kernel.metadata.shared)
                    resources[name]["ctas_per_sm"] = occupancy
                    probe.check(label + "_" + name + "_capacity", occupancy >= 1,
                        observed=resources[name])
                row = {"seed": seed, "resources": resources, "checker": message}
            if timer is None:
                timer = Timer(args.reps)
            timing = probe.paired(label, candidate, control, reps=args.reps, timer=timer)
            interval = ratio_interval(timing["candidate_samples_us"], timing["control_samples_us"], seed=2701)
            row.update(timing=timing, paired_interval=interval)
            records.append(row)
            probe.result["records"] = records
            probe.save()
            print(f"H27 {label}: BN32={timing['candidate_us']:.3f}us BN64={timing['control_us']:.3f}us "
                  f"ratio={interval['median']:.6f} [{interval['low95']:.6f},{interval['high95']:.6f}]", flush=True)
            del data, raw
        probe.result["estimated_incremental_problem_gain"] = [
            ((46*31.82+16*366.05*0.97) / (46*31.82+16*366.05*0.97*
                row["timing"]["candidate_us"]/row["timing"]["control_us"]))**(1/6) for row in records]
        positive = all(r["paired_interval"]["low95"] > 1 for r in records)
        negative = all(r["paired_interval"]["high95"] < 1 for r in records)
        probe.conclude("promising" if positive else "implementation_failed" if negative else "diagnostic_complete",
            "BN32 fixed live-width reduction has positive paired evidence on both inputs; preserve for composition."
            if positive else "BN32 fixed live-width change regresses despite any capacity gain; retain H26 BN64."
            if negative else "Mixed or unresolved live-width evidence; retain both measurements for targeted interpretation.")


if __name__ == "__main__":
    main()
