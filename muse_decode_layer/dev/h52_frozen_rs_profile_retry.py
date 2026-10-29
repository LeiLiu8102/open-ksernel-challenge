"""H52: selective physical counters and PC stalls for the exact frozen H48 GEMM.

No compilation, production prepare(), new GEMM, or candidate modification.
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT / "tools/h100"), str(HERE), str(ROOT / "muse_moe_w4a16/dev")]
from h43_raw_counter_capture import parse_raw

BINARY = Path("/home/lei1liu/okc-ws/decode-h48-native-rs-release-20261027/h100_out/runs/q-88eff7605d014b5cb9e04ed19c39c4c0/h48_native.so")
SHA256 = "ed6ffe39835e7b206aa8a8c46040f24d3e50e8a87d3b6382025c94bf706781c3"
METRICS = (
    "gpu__time_duration.sum", "dram__bytes_read.sum", "dram__bytes_write.sum",
    "dram__throughput.avg.pct_of_peak_sustained_elapsed",
    "lts__t_sectors_op_read.sum", "lts__t_sectors_op_write.sum", "lts__t_sector_hit_rate.pct",
    "lts__throughput.avg.pct_of_peak_sustained_elapsed",
    "smsp__inst_executed.sum", "smsp__inst_executed_pipe_tensor.sum",
    "sm__inst_executed_pipe_tensor.sum",
    "sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed",
    "sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active",
    "smsp__sass_thread_inst_executed_op_integer_pred_on.sum",
    "smsp__issue_active.avg.pct_of_peak_sustained_active",
    "smsp__warps_active.avg.per_cycle_active", "smsp__warps_eligible.avg.per_cycle_active",
    "launch__grid_size", "launch__block_size", "launch__registers_per_thread",
    "launch__shared_mem_per_block", "launch__waves_per_multiprocessor",
    *tuple("smsp__warp_issue_stalled_" + name + "_per_warp_active.pct" for name in
        ("long_scoreboard", "short_scoreboard", "wait", "barrier", "membar", "mio_throttle",
         "math_pipe_throttle", "not_selected", "no_instruction", "dispatch_stall")),
)
REQUIRED = ("gpu__time_duration.sum", "dram__bytes_read.sum", "dram__bytes_write.sum",
    "lts__t_sectors_op_read.sum", "lts__t_sectors_op_write.sum",
    "sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed",
    "smsp__warps_eligible.avg.per_cycle_active",
    "smsp__warp_issue_stalled_wait_per_warp_active.pct",
    "smsp__warp_issue_stalled_short_scoreboard_per_warp_active.pct",
    "launch__grid_size", "launch__block_size",
    "smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct",
    "smsp__warp_issue_stalled_barrier_per_warp_active.pct")


def child(folder):
    import torch
    from h45_native_k16_g1 import MOE, CONTROL, load
    from bench import Timer

    assert BINARY.is_file() and hashlib.sha256(BINARY.read_bytes()).hexdigest() == SHA256
    torch.backends.cuda.matmul.allow_tf32 = False
    ref = load(MOE / "reference.py", "h52_reference")
    nvfp4 = load(MOE / "nvfp4.py", "h52_nvfp4")
    prod = load(CONTROL, "h52_input_only")
    # Same generator/seed and expert0 as H50; no production prepare or JIT.
    weights = ref.generate_weights(ref.WEIGHTS_SEED)
    q0, sf0, gs = weights["w13"][0], weights["w13_sf"][0], weights["w13_gs"][:1]
    x = prod._gen_input(48, 440048)["hidden_states"]
    def interleave(t):
        return t.view(2, 128, 32, -1).permute(1, 0, 2, 3).contiguous().view(8192, -1)
    q = interleave(q0)
    sf = interleave(sf0.view(torch.uint8)).T.contiguous()
    physical = torch.empty((8192, 48), device="cuda", dtype=torch.float32)
    logical = torch.empty((48, 8192), device="cuda", dtype=torch.float32)
    output = torch.empty((48, 4096), device="cuda", dtype=torch.bfloat16)
    library = ctypes.CDLL(str(BINARY))
    ptr = ctypes.c_void_p
    library.h46_create.argtypes = [ptr, ptr, ptr, ptr, ptr, ctypes.POINTER(ctypes.c_int)]
    library.h46_create.restype = ptr
    library.h46_run.argtypes = [ptr, ptr]; library.h46_run.restype = ctypes.c_int
    library.h46_swiglu.argtypes = [ptr, ptr, ptr, ptr, ptr]; library.h46_swiglu.restype = ctypes.c_int
    library.h46_destroy.argtypes = [ptr]
    library.h46_resources.argtypes = [ctypes.POINTER(ctypes.c_int)]
    library.h46_resources.restype = ctypes.c_int
    attributes = (ctypes.c_int * 7)()
    assert library.h46_resources(attributes) == 0
    def stream():
        return torch.cuda.current_stream().cuda_stream
    code = ctypes.c_int(-1)
    handle = library.h46_create(q.data_ptr(), sf.data_ptr(), x.data_ptr(), physical.data_ptr(), stream(), ctypes.byref(code))
    assert handle and code.value == 0, code.value
    def gemm():
        status = library.h46_run(handle, stream())
        assert status == 0, status
    try:
        gemm()
        assert library.h46_swiglu(physical.data_ptr(), gs.data_ptr(), output.data_ptr(), logical.data_ptr(), stream()) == 0
        expected = x.float() @ nvfp4.dequantize(q0, sf0, gs[0]).T
        error = float((logical - expected).norm() / expected.norm())
        row = expected.norm(dim=-1)
        worst = float(((logical - expected).norm(dim=-1) / torch.maximum(row, row.mean() * .1)).max())
        assert bool(torch.isfinite(logical).all()) and error <= 1e-4 and worst <= 5e-4
        saved = physical.clone(); gemm()
        assert torch.equal(saved, physical)
        timer = Timer(1)
        graph = timer._graph(gemm)
        torch.sum(timer.flush, 0, out=timer.flush_out)
        torch.cuda.synchronize()
        # The entire profiler range contains one graph replay, only h46_run.
        torch.cuda.cudart().cudaProfilerStart()
        graph.replay()
        torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStop()
        report = {"binary": str(BINARY), "binary_sha256": SHA256,
            "shape_mnk_batch": [8192, 48, 4096, 1], "tile_mnk": [64, 64, 64],
            "stages": 2, "expected_grid_ctas": 128, "new_compilations": 0,
            "weights_seed": ref.WEIGHTS_SEED, "input_seed": 440048,
            "resources": dict(zip(("registers", "local_bytes", "static_shared_bytes", "max_dynamic_shared_bytes", "ctas_per_sm", "dynamic_shared_bytes", "threads"), attributes)),
            "raw_relative_l2": error, "worst_row": worst, "deterministic": True,
            "logical_minimum_bytes": {"packed_q": q.numel(), "scale": sf.numel(),
                "activation": x.numel() * x.element_size(), "raw_output": physical.numel() * physical.element_size()},
            "scope": "one frozen H48 device_kernel graph replay only; no SwiGLU, route, proxy, G2, postnorm or input construction in profiler range"}
        (folder / "child.json").write_text(json.dumps(report, indent=2) + "\n")
        print("H52_CHILD " + json.dumps(report), flush=True)
    finally:
        library.h46_destroy(handle)


def main():
    from probe import Probe
    with Probe("H52", __file__) as probe:
        folder = probe.output.parent
        ncu = shutil.which("ncu") or "/usr/local/cuda/bin/ncu"
        query = subprocess.run([ncu, "--query-metrics", "--query-metrics-mode", "all"], capture_output=True, text=True, timeout=30)
        selected = [m for m in METRICS if m.startswith("launch__") or m in query.stdout]
        probe.result["metric_selection"] = {"selected": selected, "unavailable": [m for m in METRICS if m not in selected], "query_returncode": query.returncode}
        probe.check("required_metrics_available", query.returncode == 0 and all(m in selected for m in REQUIRED))
        probe.check("tensor_count_available", any(m in selected for m in
            ("smsp__inst_executed_pipe_tensor.sum", "sm__inst_executed_pipe_tensor.sum")))
        metrics = folder / "ncu.csv"
        command = [ncu, "--profile-from-start", "off", "--target-processes", "application-only",
            "--kernel-name-base", "demangled", "--kernel-name", "regex:cutlass.*device_kernel", "--launch-count", "1",
            "--replay-mode", "kernel", "--cache-control", "all", "--clock-control", "none",
            "--metrics", ",".join(selected), "--section", "LaunchStats", "--section", "SourceCounters", "--csv", "--page", "raw",
            "--log-file", str(metrics), "--export", str(folder / "frozen_profile"), "--force-overwrite",
            sys.executable, str(Path(__file__).resolve()), "--child", str(folder)]
        probe.result["profiler_command"] = command
        with probe.phase("profiling_frozen_gemm"):
            process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                text=True, start_new_session=True)
            try:
                stdout, stderr = process.communicate(timeout=240)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    stdout, stderr = process.communicate(timeout=5)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    stdout, stderr = process.communicate()
                (folder / "profiler_stdout.txt").write_text(stdout + stderr)
                raise RuntimeError("NCU profiling exceeded240s; profiler/child process group terminated")
            run = subprocess.CompletedProcess(command, process.returncode, stdout, stderr)
        (folder / "profiler_stdout.txt").write_text(run.stdout + run.stderr)
        print(run.stdout + run.stderr, flush=True)
        probe.result["profiler_returncode"] = run.returncode
        probe.check("profiler_completed", run.returncode == 0 and metrics.is_file(), observed=run.returncode)
        raw = metrics.read_bytes()
        rows = parse_raw(raw.decode(), selected)
        names = sorted(set(row["Kernel Name"] for row in rows))
        probe.result.update({"production": json.loads((folder / "child.json").read_text()),
            "raw_csv_sha256": hashlib.sha256(raw).hexdigest(), "metrics": rows,
            "profiled_kernel_names": names})
        probe.check("one_exact_kernel", len(rows) == len(selected) and len(names) == 1 and "device_kernel" in names[0], observed={"rows": len(rows), "selected": len(selected), "names": names})
        numbers = {row["Metric Name"]: float(row["Metric Value"].replace(",", "")) for row in rows}
        probe.check("numeric_counters", all(value == value and abs(value) != float("inf") for value in numbers.values()))
        probe.check("exact_launch_grid_block", numbers["launch__grid_size"] == 128 and
            numbers["launch__block_size"] == probe.result["production"]["resources"]["threads"],
            observed={"grid": numbers["launch__grid_size"], "block": numbers["launch__block_size"]})
        source = folder / "source.csv"
        export = subprocess.run([ncu, "--import", str(folder / "frozen_profile.ncu-rep"), "--page", "source",
            "--print-source", "sass", "--csv", "--log-file", str(source)], capture_output=True, text=True, timeout=45)
        probe.result["source_export_returncode"] = export.returncode
        if source.is_file():
            source_text = source.read_text()
            probe.result["source_csv_sha256"] = hashlib.sha256(source.read_bytes()).hexdigest()
            probe.result["source_headers"] = source_text.splitlines()[:12]
            # Full source CSV remains ignored; stable concise excerpt is exported later.
            probe.result["source_dependency_excerpt"] = [line for line in source_text.splitlines()
                if any(word in line for word in ("HGMMA", "WARPGROUP", "DEPBAR", "BARRIER", "LDS", "F2FP", "PRMT", "LOP3"))][:100]
        probe.check("source_exported", export.returncode == 0 and source.is_file(), kind="diagnostic", observed=export.returncode)
        probe.conclude("diagnostic_complete", "Exact frozen full-K native GEMM physical counters and PC/SASS evidence captured; inspect mechanism without treating stall percentages as an additive speedup bound")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--child", type=Path)
    args = parser.parse_args()
    child(args.child) if args.child else main()
