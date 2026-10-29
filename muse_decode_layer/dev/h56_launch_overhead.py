"""H56: measured kernel-launch count and dispatch/gap-overhead share of the exact
adopted H33 candidate's kernel_fn at the two scored decode-1 (tokens=1) shapes.

A parallel research audit statically counted ~12-13 distinct kernel launches in
kernel_fn at tokens=1 (qkv_gate proj, attention, attn-boundary fused-norm, o-proj,
pooler-proj, router-proj, topk/routing, MoE route_kernel, pre-expert-norm, MoE
merged GEMM, unpooler-proj, ffn-boundary fused-norm) and noted TASK.md's decode-1
floors are only 40.0/44.2 us, so at ~3-5 us assumed cold-L2 launch overhead each,
that could plausibly be 25-40%+ of the floor. This is purely a verification of that
guess against the real production path, as instructed before scoping any fusion:
no new implementation, no production code change, no kernel fusion attempted here,
and the paired wall-clock/profiler measurement below is the only GPU work it does.
"""
from __future__ import annotations

import collections
import hashlib
from pathlib import Path
import statistics
import sys

HERE = Path(__file__).resolve().parent
PROBLEM = HERE.parent
ROOT = PROBLEM.parent
sys.path[:0] = [str(ROOT / "tools/h100"), str(PROBLEM)]

CANDIDATE = PROBLEM / "dev/versions/submission_h33_fp8_attention.py"
CANDIDATE_SHA256 = "0d09529af3125adacc4754b62863a7448c37f367c56b2459748d0841fc00a52a"
SEED = 11  # same fixed-router convention probe_layer.py uses for in-layer A/Bs
REPS_WALL = 64      # judge-style cold-L2 paired replay reps for the wall-clock median
REPS_PROFILE = 24   # separate profiler pass, its own cold-L2 flush each replay
FLOORS_US = {"d1s": 40.0, "d1f": 44.2}  # TASK.md decode-1 sliding/full floors


def load(path, name):
    import importlib.util
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def main():
    from probe import Probe
    with Probe("H56", __file__) as probe:
        import torch
        from bench import Timer, _scored_cases

        source_sha = hashlib.sha256(CANDIDATE.read_bytes()).hexdigest()
        probe.result["candidate_sha256"] = source_sha
        probe.check("candidate_matches_frozen_h33", source_sha == CANDIDATE_SHA256,
                    observed=source_sha,
                    reason="measure the exact adopted main candidate, not a different file")

        scored = _scored_cases(PROBLEM / "TASK.md")
        decode1 = [(name, case, weight) for name, case, weight in scored if name == "decode 1"]
        probe.check("decode1_rows", len(decode1) == 2, observed=decode1,
                    reason="TASK.md must still list exactly the sliding+full decode-1 scored rows")

        ref = load(PROBLEM / "reference.py", "h56_reference")
        sub = load(CANDIDATE, "h56_submission")
        probe.result["reference_weights_seed"] = ref.WEIGHTS_SEED
        weights = ref.generate_weights(ref.WEIGHTS_SEED)
        state = sub.prepare(weights)
        timer = Timer(REPS_WALL)

        results = {}
        for _, raw_case, weight in decode1:
            tag = "d1s" if raw_case.get("layer") == "sliding" else "d1f"
            case = dict(raw_case)
            case.update(ref.case_fields({**case, "seed": SEED}, weights))
            data = ref.generate_input(**case, seed=SEED)
            fn = lambda: sub.kernel_fn(data, state)  # noqa: E731

            with probe.phase("checking"):
                for repeat in range(2):
                    out = ref.collect(data, fn())
                    ok, message = ref.check_implementation(data, out, weights)
                    probe.check(f"{tag}_correct_{repeat}", ok, observed=message,
                                reason="must still pass the real checker before timing it")

            graph = timer._graph(fn)
            wall_samples = [t - timer.overhead for t in timer._replays(graph, REPS_WALL)]
            probe.check(f"{tag}_wall_finite_positive",
                        all(x == x and x > 0 for x in wall_samples), observed=wall_samples[:8])
            wall_us = statistics.median(wall_samples)

            agg = collections.defaultdict(lambda: [0.0, 0.0])
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
                for _ in range(REPS_PROFILE):
                    torch.sum(timer.flush, 0, out=timer.flush_out)
                    graph.replay()
                    torch.cuda.synchronize()
            for e in prof.key_averages():
                if e.device_time_total > 0:
                    agg[e.key][0] += e.device_time_total / REPS_PROFILE
                    agg[e.key][1] += e.count / REPS_PROFILE
            rows = sorted(agg.items(), key=lambda kv: -kv[1][0])
            probe.check(f"{tag}_kernel_rows_present", len(rows) > 0, observed=len(rows))
            launch_count = sum(c for _, (_, c) in rows)
            serial_kernel_us = sum(t for _, (t, _) in rows)
            gap_us = wall_us - serial_kernel_us

            results[tag] = {
                "case": case, "weight": weight, "floor_us": FLOORS_US[tag],
                "wall_us_median": wall_us, "wall_samples_us": wall_samples,
                "launch_count_per_replay": launch_count,
                "distinct_kernel_names": len(rows),
                "serial_kernel_sum_us": serial_kernel_us,
                "gap_us": gap_us,
                "gap_share_of_wall": gap_us / wall_us,
                "gap_share_of_floor": gap_us / FLOORS_US[tag],
                "top_kernels": [{"name": name[:160], "avg_us": t, "count_per_replay": c}
                                for name, (t, c) in rows[:40]],
            }
            del data, graph
            torch.cuda.empty_cache()

        probe.result["results"] = results
        probe.result["note"] = (
            "serial_kernel_sum_us sums each kernel-name row's own measured device-active time per "
            "replay (CUDA-activity-only torch.profiler, aggregated across every row, not just the "
            "printed top 40). If any kernels overlap on concurrent streams (e.g. an MoE route side "
            "stream), gap_us is only an upper-bound estimate of unexplained dispatch/gap time, not "
            "a proven additive savings bound. launch_count_per_replay is the actual measured total "
            "launches per kernel_fn graph replay at this shape, not the static ~12-13 guess.")
        probe.save()
        probe.conclude(
            "diagnostic_complete",
            "measured actual kernel_fn launch count and wall-clock/serial-kernel-sum gap share at "
            "both decode-1 shapes against TASK.md's floors; no fusion attempted")


if __name__ == "__main__":
    main()
