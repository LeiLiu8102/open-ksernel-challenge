"""H30: one bounded B1 FP8-Q confirmation with seed/block-aware uncertainty."""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import random
import statistics
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "tools/h100"))
sys.path.insert(0, str(HERE))
from h26_production_fp8_probe import codegen, ratio_interval


def hierarchical_interval(records):
    blocks = []
    for row in records:
        timing = row["timing"]
        logs = [math.log(b/a) for a, b in zip(timing["candidate_samples_us"], timing["control_samples_us"])]
        blocks.append([statistics.fmean(logs[i:i+20]) for i in range(0, len(logs), 20)])
    point = math.exp(statistics.fmean(statistics.fmean(x) for x in blocks))
    rng = random.Random(3001)
    boot = []
    for _ in range(5000):
        cohort = rng.choices(blocks, k=len(blocks))
        boot.append(math.exp(statistics.fmean(statistics.fmean(rng.choices(x, k=len(x))) for x in cohort)))
    boot.sort()
    return {"geometric_mean_ratio": point, "low95": boot[124], "high95": boot[4874],
        "seeds": len(blocks), "block_pairs": 20, "blocks_per_seed": [len(x) for x in blocks]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reps", type=int, default=200)
    args = parser.parse_args()
    if args.reps != 200:
        raise ValueError("H30 is fixed at200pairs/seed and20pair blocks")
    import torch
    from bench import Timer, _load
    from probe import Probe
    sys.path.insert(0, str(HERE.parent))
    import reference

    with Probe("H30", __file__) as probe:
        baseline = _load(HERE / "versions/h29_fp8_selected.py", "h30_control")
        variant = _load(HERE / "versions/h29_fp8_verify_sliding.py", "h30_candidate")
        timer = None
        records = []
        for seed in (20261101, 20261102, 20261103, 20261104):
            label = f"b1_s{seed}"
            data = reference.generate_input(batch=1, ctx=80000, heads="tp8", layer="sliding",
                page=1, q_len=8, spread="fixed", dist="soft", seed=seed)
            candidate = lambda: variant.kernel_fn(data)
            control = lambda: baseline.kernel_fn(data)
            with probe.phase("checking"):
                raw = reference.collect(data, candidate())
                passed, message = reference.check_implementation(data, raw)
                probe.check(label + "_spec", passed, observed=message)
                probe.check(label + "_repeat", torch.equal(raw, reference.collect(data, candidate())))
                if not records:
                    ck = variant._STATE["k"]
                    control()
                    probe.result["resources"] = {"candidate": codegen(ck, probe.output.parent / "candidate.ptx"),
                        "control": codegen(baseline._STATE["k"], probe.output.parent / "control.ptx")}
                row = {"seed": seed, "checker": message}
            if timer is None:
                timer = Timer(args.reps)
            timing = probe.paired(label, candidate, control, reps=args.reps, timer=timer)
            interval = ratio_interval(timing["candidate_samples_us"], timing["control_samples_us"], seed=3001)
            row.update(timing=timing, paired_interval=interval)
            records.append(row)
            probe.result["records"] = records
            probe.save()
            print(f"H30 {label}: ratio={interval['median']:.6f} [{interval['low95']:.6f},{interval['high95']:.6f}]", flush=True)
            del data, raw
        interval = hierarchical_interval(records)
        clear_input_loss = any(r["paired_interval"]["high95"] < 1 for r in records)
        preserve = interval["low95"] > 1 and not clear_input_loss
        probe.result["hierarchical_interval"] = interval
        probe.conclude("promising" if preserve else "diagnostic_complete",
            "B1 FP8 flag has pooled seed/block-aware positive evidence with no independently clear input loss; compose."
            if preserve else "B1 FP8 remains provisional or has an input loss; retain only confirmed H29 B16/B32 flags.")


if __name__ == "__main__":
    main()
