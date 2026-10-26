"""H26: inspect exact H08 production codegen and its existing allowed FP8-Q route.

Only QK_FP8 changes, at the fixed B16/B32 verify-full plans. Full checker
tolerance is used; uncertainty is reported rather than an arbitrary gain gate.
"""

from __future__ import annotations

import argparse
import hashlib
import math
from pathlib import Path
import random
import re
import statistics
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "tools/h100"))


def ratio_interval(candidate, control, seed=2601):
    ratios = [b / a for a, b in zip(candidate, control)]
    rng = random.Random(seed)
    boot = sorted(statistics.median(rng.choices(ratios, k=len(ratios))) for _ in range(2000))
    return {"median": statistics.median(ratios), "low95": boot[49], "high95": boot[1949]}


def codegen(compiled, path):
    ptx = compiled.asm.get("ptx", "")
    path.write_text(ptx)
    wgmma = re.findall(r"wgmma\.mma_async[.a-zA-Z0-9_]+", ptx)
    return {"registers": compiled.n_regs, "spills": compiled.n_spills,
        "shared_bytes": compiled.metadata.shared, "ptx_sha256": hashlib.sha256(ptx.encode()).hexdigest(),
        "wgmma_instructions": dict((op, wgmma.count(op)) for op in sorted(set(wgmma))),
        "ptx_mma_sync": ptx.count("mma.sync"), "ptx_cp_async": ptx.count("cp.async."),
        "ptx_exp2": ptx.count("ex2.approx"),
        "ptx_e4m3_cvt": len(re.findall(r"cvt[^;\n]*e4m3", ptx)),
        "ptx_bar_sync": ptx.count("bar.sync"), "ptx_wgmma_wait": ptx.count("wgmma.wait_group"),
        "ptx_wgmma_fence": ptx.count("wgmma.fence")}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reps", type=int, default=41)
    args = parser.parse_args()
    import torch
    import triton
    from bench import Timer
    from probe import Probe
    sys.path.insert(0, str(HERE))
    sys.path.insert(0, str(HERE.parent))
    import h08
    import reference

    with Probe("H26", __file__) as probe:
        probe.result["stack"] = {"torch": torch.__version__, "triton": triton.__version__,
            "cuda": torch.version.cuda, "device": torch.cuda.get_device_name(0)}
        timer = None
        records = []
        for seed in (20261025, 20261026):
            for batch in (16, 32):
                label = f"b{batch}_s{seed}"
                data = reference.generate_input(batch=batch, ctx=80000, heads="tp8", layer="full",
                    page=1, q_len=8, spread="agentic", dist="coherent", seed=seed)
                plan = h08.PLANS[(batch, 8, 16, 2, False, 1)][1]
                fp8 = (*plan[:5], True, *plan[6:])
                control = lambda: h08._attention(data, plan)
                candidate = lambda: h08._attention(data, fp8)
                with probe.phase("checking"):
                    reference_out = control()
                    out = candidate()
                    raw = reference.collect(data, out)
                    passed, message = reference.check_implementation(data, raw)
                    probe.check(label + "_spec", passed, observed=message)
                    again = reference.collect(data, candidate())
                    probe.check(label + "_repeat", torch.equal(raw, again))
                    candidate_kernel = h08._STATE["k"]
                    control()
                    control_kernel = h08._STATE["k"]
                    folder = probe.output.parent
                    resources = {"control": codegen(control_kernel, folder / (label + "_control.ptx")),
                        "candidate": codegen(candidate_kernel, folder / (label + "_candidate.ptx"))}
                    probe.check(label + "_no_spill", resources["candidate"]["spills"] == 0,
                        observed=resources)
                    row = {"batch": batch, "seed": seed, "plan": plan, "candidate_plan": fp8,
                        "resources": resources, "checker": message,
                        "incumbent_output_l2_difference": float((out.float()-reference_out.float()).norm()
                            / reference_out.float().norm()),
                        "raw_cache_bytes": 256 * int(data["seq_lens"].sum())}
                if timer is None:
                    timer = Timer(args.reps)
                timing = probe.paired(label, candidate, control, reps=args.reps, timer=timer)
                interval = ratio_interval(timing["candidate_samples_us"], timing["control_samples_us"])
                row.update(timing=timing, paired_interval=interval)
                records.append(row)
                probe.result["records"] = records
                probe.save()
                print(f"H26 {label}: fp8={timing['candidate_us']:.3f}us fp16={timing['control_us']:.3f}us "
                      f"ratio={interval['median']:.6f} [{interval['low95']:.6f},{interval['high95']:.6f}]", flush=True)
                del data, out, reference_out, raw, again
        estimates = {}
        for seed in (20261025, 20261026):
            load_ratios = []
            for row in (r for r in records if r["seed"] == seed):
                s, t = {16: (21.76, 191.47), 32: (31.82, 366.05)}[row["batch"]]
                factor = row["timing"]["candidate_us"] / row["timing"]["control_us"]
                load_ratios.append((46*s+16*t)/(46*s+16*t*factor))
            estimates[str(seed)] = math.prod(load_ratios) ** (1/6)
        probe.result["estimated_problem_ratio_using_h12_unaffected_calls"] = estimates
        positive = all(r["paired_interval"]["low95"] > 1 for r in records)
        negative = all(r["paired_interval"]["high95"] < 1 for r in records)
        probe.conclude("promising" if positive else "implementation_failed" if negative else "diagnostic_complete",
            "FP8 fixed production plan has positive paired evidence on both inputs; preserve for complete validation."
            if positive else "Fixed FP8 production route regresses on both inputs; inspect lowering before any follow-up."
            if negative else "Mixed or unresolved paired evidence; preserve measurements and price a decision-changing follow-up.")


if __name__ == "__main__":
    main()
