"""H35: profile the retained H31 production GEMM at bs1 and bs32.

NCU children run under the queue worker's existing outer GPU lock. This is
diagnostic profiling; profiler durations do not substitute for paired timing.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
from pathlib import Path
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "tools/h100"))
SECTIONS = ("LaunchStats", "Occupancy", "SchedulerStats", "WarpStateStats", "MemoryWorkloadAnalysis")


def child(bs: int) -> None:
    import torch
    import h31_conditional_fused_finalize as h31
    from h34_item_n_specialization import production_counts

    sub = h31._load(HERE / "versions/h18_fused_finalize.py", "h35_h31")
    weights = h31.reference.generate_weights(h31.reference.WEIGHTS_SEED)
    state = sub.prepare(weights)
    assert state.get("mine") and state.get("merged"), "H31 fast path unavailable"
    state["pdl"] = False
    state["plans"][1]["m"] = ("mf", 1, 1, 3, 2)
    state["plans"][8]["m"] = ("mf", 1, 1, 4, 2)
    data = h31.reference.generate_input(bs, "ep8", seed=777)
    output = sub.kernel_fn(data, state)
    ok, message = h31.reference.check_implementation(data, output, weights)
    assert ok, message
    counts = production_counts(data)
    if bs == 1:
        counts["note"] = "NT1 uses eight-route chunks; chunks16 equals chunks8 for this bs1 input"
    print("H35_WORK " + json.dumps({"bs": bs, "plan": state["plans"][bs]["m"],
          "counts": counts, "correctness": message}), flush=True)
    timer = h31.Timer(1)
    graph = timer._graph(lambda: sub.kernel_fn(data, state))
    torch.sum(timer.flush, 0, out=timer.flush_out)
    torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStart()
    graph.replay()
    torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStop()


def parse_metrics(text: str) -> list[dict]:
    lines = text.splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith('"ID",'))
    return [dict(row) for row in csv.DictReader(io.StringIO("\n".join(lines[start:])))
            if row.get("Metric Name")]


def main() -> None:
    from probe import Probe

    with Probe("H35", __file__) as probe:
        ncu = shutil.which("ncu")
        probe.check("ncu_available", ncu is not None, reason="a profiler is required for this diagnostic")
        destination = Path("h100_out/h35_profile")
        destination.mkdir(parents=True, exist_ok=True)
        for bs in (1, 32):
            log = destination / f"bs{bs}.csv"
            command = [ncu, "--profile-from-start", "off", "--target-processes", "all",
                       "--kernel-name", "regex:gm(f)?_n[12]_r1", "--launch-count", "1",
                       "--csv", "--page", "details", "--log-file", str(log)]
            for section in SECTIONS:
                command += ["--section", section]
            command += [sys.executable, str(Path(__file__).resolve()), "--child", str(bs)]
            with probe.phase(f"profiling_bs{bs}"):
                run = subprocess.run(command, text=True, stdout=subprocess.PIPE,
                                     stderr=subprocess.STDOUT, check=False)
            print(run.stdout, flush=True)
            profile = log.read_text() if log.exists() else ""
            probe.result.setdefault("profiles", {})[str(bs)] = {
                "command": command, "returncode": run.returncode,
                "work": [json.loads(line[len("H35_WORK "):]) for line in run.stdout.splitlines()
                         if line.startswith("H35_WORK ")],
                "metrics": parse_metrics(profile) if run.returncode == 0 else [],
                "diagnostic_log": profile if run.returncode else "",
            }
            probe.save()
            probe.check(f"profile_bs{bs}", run.returncode == 0,
                        observed=run.returncode, reason="profiling errors are infrastructure/implementation evidence")
        probe.conclude("diagnostic_complete", "use production issue/stall/traffic evidence to preregister one next GEMM change")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--child", type=int, choices=(1, 32))
    args = parser.parse_args()
    child(args.child) if args.child else main()
