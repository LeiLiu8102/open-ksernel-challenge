"""H34: CLI/schema-only repair of the H33 exact production stall audit.

No candidate change or timing comparison. All subprocess CUDA work remains
inside the queue worker's outer run.sh --lock scope.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "tools/h100"))
sys.path.insert(0, str(HERE))
from h26_production_fp8_probe import codegen


def parse_raw(text):
    """Normalize NCU raw wide CSV: header, units, then one row per kernel."""
    lines = text.splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith('"ID",'))
    rows = list(csv.reader(io.StringIO("\n".join(lines[start:]))))
    header, units = rows[:2]
    result = []
    for row in rows[2:]:
        if not row or not row[0] or len(row) != len(header):
            continue
        values = dict(zip(header, row))
        for index, name in enumerate(header):
            if "__" in name:
                result.append({"id": values["ID"], "kernel": values.get("Kernel Name"), "name": name,
                    "value": row[index], "unit": units[index]})
    return result


def find_tool(name):
    direct = shutil.which(name)
    if direct:
        return direct
    patterns = {"ncu": ("/opt/nvidia/nsight-compute/*/ncu", "/usr/local/cuda*/nsight-compute*/ncu"),
        "cuobjdump": ("/usr/local/cuda*/bin/cuobjdump",)}
    import glob
    choices = [x for pattern in patterns.get(name, ()) for x in glob.glob(pattern)]
    return next((x for x in sorted(choices, reverse=True) if os.access(x, os.X_OK)), None)


def child(folder):
    import torch
    from bench import _load
    sys.path.insert(0, str(HERE.parent))
    import reference

    folder.mkdir(parents=True, exist_ok=True)
    module = _load(HERE / "versions/h29_fp8_verify_sliding.py", "h34_exact_candidate")
    data = reference.generate_input(batch=16, ctx=80000, heads="tp8", layer="full",
        page=1, q_len=8, spread="agentic", dist="coherent", seed=20261107)
    raw = reference.collect(data, module.kernel_fn(data))  # matching launch1, not profiled
    ok, message = reference.check_implementation(data, raw)
    repeated = torch.equal(raw, reference.collect(data, module.kernel_fn(data)))  # matching launch2
    if not ok or not repeated:
        raise RuntimeError(f"Validity failed: {message}; repeat={repeated}")
    compiled = module._STATE["k"]
    report = {"checker": message, "repeat": repeated, "resources": codegen(compiled, folder / "current.ptx"),
        "candidate_sha256": hashlib.sha256((HERE / "versions/h29_fp8_verify_sliding.py").read_bytes()).hexdigest()}
    binary = compiled.asm.get("cubin")
    if binary is not None:
        cubin_path = folder / "current.cubin"
        cubin_path.write_bytes(binary)
        report["cubin_sha256"] = hashlib.sha256(binary).hexdigest()
        disasm = find_tool("cuobjdump")
        if disasm:
            run = subprocess.run([disasm, "--dump-sass", str(cubin_path)], capture_output=True, text=True)
            (folder / "current.sass").write_text(run.stdout + run.stderr)
            report["sass_returncode"] = run.returncode
            report["sass_sha256"] = hashlib.sha256(run.stdout.encode()).hexdigest()
            report["sass_dependency_lines"] = [x.strip() for x in run.stdout.splitlines()
                if any(t in x for t in ("HGMMA", "MUFU", "WARPGROUP", "DEPBAR", "BARRIER"))][:100]
    flush = torch.ones(64 << 20, dtype=torch.int32, device="cuda")
    flush.sum()
    module.kernel_fn(data)  # matching launch3, exactly one profiled production launch
    torch.cuda.synchronize()
    (folder / "child.json").write_text(json.dumps(report, indent=2) + "\n")
    print("H34 exact production validity/repeat passed; one matched kernel profiled.", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--child", action="store_true")
    parser.add_argument("--self-check", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.self_check:
        fixture = 'NCU preamble\n"ID","Kernel Name","sm__throughput.avg.pct_of_peak_sustained_elapsed"\n"","","%"\n"0","_attn_kernel","12.5"\n'
        assert parse_raw(fixture) == [{"id": "0", "kernel": "_attn_kernel",
            "name": "sm__throughput.avg.pct_of_peak_sustained_elapsed", "value": "12.5", "unit": "%"}]
        print("H34 raw wide CSV parser CPU self-check passed; no CUDA imports")
        return
    if args.child:
        child(args.output)
        return
    from probe import Probe
    with Probe("H34", __file__) as probe:
        ncu = find_tool("ncu")
        probe.check("profiler_available", ncu is not None, observed=ncu,
            reason="Missing profiler is infrastructure-unavailable, not a kernel failure.")
        folder = probe.output.parent
        metrics = folder / "ncu.csv"
        command = [ncu, "--target-processes", "application-only", "--kernel-name", "regex:_attn_kernel",
            "--launch-skip", "2", "--launch-count", "1", "--replay-mode", "kernel",
            "--cache-control", "all", "--clock-control", "none", "--csv", "--page", "raw",
            "--log-file", str(metrics),
            "--export", str(folder / "current_profile"), "--force-overwrite"]
        for section in ("SpeedOfLight", "SchedulerStats", "WarpStateStats", "MemoryWorkloadAnalysis", "LaunchStats", "SourceCounters"):
            command += ["--section", section]
        command += [sys.executable, str(Path(__file__).resolve()), "--child", "--output", str(folder)]
        with probe.phase("profiling"):
            run = subprocess.run(command, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            (folder / "profiler_stdout.txt").write_text(run.stdout)
            print(run.stdout, flush=True)
        probe.result["profiler_command"] = command
        probe.result["profiler_returncode"] = run.returncode
        probe.check("profiler_completed", run.returncode == 0 and metrics.is_file(), observed=run.returncode,
            reason="Profiler/tool/permission errors are invalid diagnostic evidence, not architecture rejection.")
        child_report = json.loads((folder / "child.json").read_text())
        probe.result["production"] = child_report
        source_file = folder / "source.csv"
        source_run = subprocess.run([ncu, "--import", str(folder / "current_profile.ncu-rep"),
            "--page", "source", "--print-source", "sass", "--csv", "--log-file", str(source_file)],
            text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        probe.result["source_export_returncode"] = source_run.returncode
        if source_file.is_file():
            source_lines = source_file.read_text().splitlines()
            probe.result["source_headers"] = source_lines[:12]
            probe.result["source_dependency_excerpt"] = [x for x in source_lines
                if any(t in x for t in ("HGMMA", "MUFU", "WARPGROUP", "DEPBAR", "BARRIER"))][:100]
        raw_csv = metrics.read_bytes()
        probe.result["raw_csv_sha256"] = hashlib.sha256(raw_csv).hexdigest()
        rows = parse_raw(raw_csv.decode())
        selected = {}
        for row in rows:
            name = row["name"]
            if any(t in name for t in ("throughput", "warp_issue_stalled", "warps_active", "warps_eligible",
                    "issue_active", "time_duration", "occupancy", "registers_per_thread", "shared_mem_per_block")):
                selected[name] = {"value": row["value"], "unit": row["unit"]}
        probe.result["profiled_kernels"] = sorted(set(row["kernel"] for row in rows))
        kernel_ids = sorted(set(row["id"] for row in rows))
        probe.check("one_production_kernel", len(kernel_ids) == 1 and
            all("_attn_kernel" in row["kernel"] for row in rows),
            observed={"ids": kernel_ids, "names": probe.result["profiled_kernels"]})
        probe.result["metrics"] = selected
        probe.result["metric_row_count"] = len(rows)
        probe.check("nonempty_profile", bool(selected), observed=len(selected))
        probe.check("sass_available", child_report.get("sass_returncode") == 0, kind="diagnostic",
            observed=child_report.get("sass_returncode"), reason="PTX and profiler remain evidence if disassembler is absent.")
        probe.conclude("diagnostic_complete", "Exact production lowering and hardware-stall evidence captured; inspect before any cross-tile core design.")


if __name__ == "__main__":
    main()
