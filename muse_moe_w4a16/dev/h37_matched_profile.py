"""H37: matched H31/H36 production counters on H36's losing routing seed."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "tools/h100"))
NCU = "/usr/local/cuda/bin/ncu"


def child(label):
    import torch
    import h31_conditional_fused_finalize as h31
    import h36_two_stage_nt4 as h36
    from h34_item_n_specialization import production_counts

    sub = h31._load(h36.BASE, "h37_" + label)
    if label == "candidate":
        sub.CUDA_SRC = h36.source(sub.CUDA_SRC)
        original_smem = sub._smem_bytes
        sub._smem_bytes = lambda spec: (66688 if spec[0] == "b" and spec[1] == 4 else original_smem(spec))
        sub.DEFAULT_PLANS[256]["m"] = ("m", 4, 1, 3)
    weights = h31.reference.generate_weights(h31.reference.WEIGHTS_SEED)
    state = sub.prepare(weights)
    assert state.get("mine") and state.get("merged")
    state["pdl"] = False
    data = h31.reference.generate_input(256, "ep8", seed=777)
    out = sub.kernel_fn(data, state)
    ok, message = h31.reference.check_implementation(data, out, weights)
    assert ok, message
    print("H37_WORK " + json.dumps({"label": label, "plan": state["plans"][256]["m"],
          "counts": production_counts(data), "correctness": message}), flush=True)
    timer = h31.Timer(1)
    graph = timer._graph(lambda: sub.kernel_fn(data, state))
    torch.sum(timer.flush, 0, out=timer.flush_out)
    torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStart()
    graph.replay()
    torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStop()


def main():
    from probe import Probe
    from h35_h31_bottleneck_audit import SECTIONS, parse_metrics

    with Probe("H37", __file__) as probe:
        probe.check("absolute_profiler", Path(NCU).is_file(), reason="root independently located this installed NCU")
        destination = Path("h100_out/h37_profile")
        destination.mkdir(parents=True, exist_ok=True)
        for label in ("control", "candidate"):
            log = destination / (label + ".csv")
            command = [NCU, "--profile-from-start", "off", "--target-processes", "all",
                       "--kernel-name", "regex:gm_n[24]_r1", "--launch-count", "1",
                       "--cache-control", "all", "--csv", "--page", "details", "--log-file", str(log)]
            for section in SECTIONS:
                command += ["--section", section]
            command += [sys.executable, str(Path(__file__).resolve()), "--child", label]
            with probe.phase("profiling_" + label):
                run = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, check=False)
            print(run.stdout, flush=True)
            profile = log.read_text() if log.exists() else ""
            rows = parse_metrics(profile) if run.returncode == 0 else []
            probe.result.setdefault("profiles", {})[label] = {
                "command": command, "returncode": run.returncode, "metrics": rows,
                "work": [json.loads(line[len("H37_WORK "):]) for line in run.stdout.splitlines() if line.startswith("H37_WORK ")],
                "diagnostic_log": profile if run.returncode else "",
            }
            probe.save()
            probe.check(label + "_profile", run.returncode == 0 and bool(rows),
                        observed={"returncode": run.returncode, "metric_rows": len(rows)},
                        reason="successful production counters required; profile failure cannot reject H36")
        probe.conclude("diagnostic_complete", "interpret matched stalls/traffic; NCU durations are not paired performance")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--child", choices=("control", "candidate"))
    args = parser.parse_args()
    child(args.child) if args.child else main()
