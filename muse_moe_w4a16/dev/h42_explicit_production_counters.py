"""H42: explicit physical bytes/stalls for optimized production G1 and merged GEMM."""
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
METRICS = (
    "gpu__time_duration.sum", "dram__bytes_read.sum", "dram__bytes_write.sum",
    "lts__t_sectors_op_read.sum", "lts__t_sector_hit_rate.pct",
    "l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum",
    "smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct",
    "smsp__warp_issue_stalled_short_scoreboard_per_warp_active.pct",
    "smsp__warp_issue_stalled_barrier_per_warp_active.pct",
    "smsp__warp_issue_stalled_math_pipe_throttle_per_warp_active.pct",
    "smsp__warp_issue_stalled_mio_throttle_per_warp_active.pct",
    "smsp__warp_issue_stalled_wait_per_warp_active.pct",
    "smsp__inst_executed.sum", "smsp__sass_thread_inst_executed_op_integer_pred_on.sum",
    "smsp__inst_executed_pipe_tensor.sum",
)
REQUIRED = ("dram__bytes_read.sum", "lts__t_sectors_op_read.sum",
            "smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct",
            "smsp__warp_issue_stalled_barrier_per_warp_active.pct")


def child(kind):
    import torch
    import h31_conditional_fused_finalize as h31
    from h34_item_n_specialization import production_counts

    sub = h31._load(HERE / "versions/submission_h40_static.py", "h42_current")
    weights = h31.reference.generate_weights(h31.reference.WEIGHTS_SEED)
    state = sub.prepare(weights)
    assert state.get("mine") and state.get("merged")
    state["pdl"] = False
    data = h31.reference.generate_input(256, "ep8", seed=777)
    ok, message = h31.reference.check_implementation(data, sub.kernel_fn(data, state), weights)
    assert ok, message
    counts = production_counts(data)
    active = sum(c > 0 for c in counts["expert_counts"])
    counts.update({"unique_w13_bytes": active * 18874368,
                   "logical_w13_bytes": counts["chunks16"] * 18874368,
                   "g1_warp_hmma_instructions": counts["active_ntiles8"] * 512 * 64 * 4,
                   "logical_g1_activation_bytes": counts["active_ntiles8"] * 8388608})
    if kind == "g1":
        inp = sub._prep_inputs(data)
        bufs = sub._alloc(256, inp[0].device)
        full_bufs = sub._alloc(256, inp[0].device, 2 * 32 * 16)
        sub._launch_route(state, inp, full_bufs)
        sub._launch_merged(state, state["plans"][256]["m"], inp, full_bufs)

        def run():
            sub._launch_route(state, inp, bufs)
            sub._launch_gemm(state, 1, ("b", 2, 1, 4), inp, bufs)

        run()
        valid = ((data["topk_ids"] >= 0) & (data["topk_ids"] < 32)).flatten()
        assert torch.equal(bufs["inter"][valid], full_bufs["inter"][valid]), "production standalone G1 must match merged G1 byte-exactly"
        name = "gb1_n2_r1"
    else:
        run = lambda: sub.kernel_fn(data, state)
        name = "gm_n2_r1"
    fn = state["k"].fn[name]
    print("H42_WORK " + json.dumps({"kind": kind, "kernel": name, "counts": counts,
          "correctness": message, "registers": fn.num_regs, "local_bytes": fn.local_size_bytes,
          "dynamic_shared": sub._smem_bytes(("b", 2, 1, 4))}), flush=True)
    timer = h31.Timer(1)
    graph = timer._graph(run)
    torch.sum(timer.flush, 0, out=timer.flush_out)
    torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStart()
    graph.replay()
    torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStop()


def main():
    from probe import Probe
    from h35_h31_bottleneck_audit import parse_metrics

    with Probe("H42", __file__) as probe:
        query = subprocess.run([NCU, "--query-metrics", "--query-metrics-mode", "all"],
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, check=False)
        selected = [metric for metric in METRICS if metric in query.stdout]
        probe.result["metric_selection"] = {"selected": selected,
            "unavailable": [metric for metric in METRICS if metric not in selected],
            "query_returncode": query.returncode}
        probe.save()
        probe.check("explicit_metrics_available", query.returncode == 0 and all(x in selected for x in REQUIRED),
                    observed=probe.result["metric_selection"], reason="physical bytes and named long-scoreboard/barrier metrics are essential")
        destination = Path("h100_out/h42_profile")
        destination.mkdir(parents=True, exist_ok=True)
        for kind, kernel in (("g1", "gb1_n2_r1"), ("merged", "gm_n2_r1")):
            log = destination / (kind + ".csv")
            command = [NCU, "--profile-from-start", "off", "--target-processes", "all",
                       "--kernel-name", "regex:" + kernel, "--launch-count", "1", "--cache-control", "all",
                       "--metrics", ",".join(selected), "--csv", "--page", "raw", "--log-file", str(log),
                       sys.executable, str(Path(__file__).resolve()), "--child", kind]
            with probe.phase("profiling_" + kind):
                run = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, check=False)
            print(run.stdout, flush=True)
            profile = log.read_text() if log.exists() else ""
            rows = parse_metrics(profile) if run.returncode == 0 else []
            probe.result.setdefault("profiles", {})[kind] = {"command": command, "returncode": run.returncode,
                "metrics": rows, "work": [json.loads(line[len("H42_WORK "):]) for line in run.stdout.splitlines()
                                         if line.startswith("H42_WORK ")],
                "diagnostic_log": profile if run.returncode else ""}
            probe.save()
            probe.check(kind + "_capture", run.returncode == 0 and bool(rows),
                        observed={"returncode": run.returncode, "rows": len(rows)}, reason="counter collection must complete")
        probe.conclude("diagnostic_complete", "price actual unpack/traffic and a small CTA-local shared-W ownership floor; profile time is not a score")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--child", choices=("g1", "merged"))
    args = parser.parse_args()
    child(args.child) if args.child else main()
