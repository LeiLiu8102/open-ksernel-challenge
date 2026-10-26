"""H43: normalize NCU raw wide CSV and complete H42's merged capture.

The parser/self-check/recovery modes are CPU-only. H42's successful G1
counters are recovered once; no redundant G1 profiling is needed.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys

import h42_explicit_production_counters as h42


def parse_raw(text, metrics):
    lines = text.splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith('"ID",'))
    rows = list(csv.reader(io.StringIO("\n".join(lines[start:]))))
    header, units = rows[:2]
    result = []
    for row in rows[2:]:
        if not row or not row[0]:
            continue
        values = dict(zip(header, row))
        for metric in metrics:
            if metric in header:
                index = header.index(metric)
                result.append({"Kernel Name": values.get("Kernel Name"), "Metric Name": metric,
                               "Metric Unit": units[index], "Metric Value": row[index]})
    return result


def recover(path, output):
    raw = Path(path).read_bytes()
    record = {"raw_csv_sha256": hashlib.sha256(raw).hexdigest(), "parser_source": __file__,
              "source_run": "q-a103a9d80cde4aea93b06d1e78530de7", "harness_status": "H42 invalid only after successful G1 capture, due raw/detail parser mismatch",
              "metrics": parse_raw(raw.decode(), h42.METRICS)}
    assert len(record["metrics"]) == len(h42.METRICS)
    Path(output).write_text(json.dumps(record, indent=2) + "\n")


def main():
    from probe import Probe

    with Probe("H43", __file__) as probe:
        destination = Path("h100_out/h43_profile")
        destination.mkdir(parents=True, exist_ok=True)
        log = destination / "merged.csv"
        command = [h42.NCU, "--profile-from-start", "off", "--target-processes", "all",
                   "--kernel-name", "regex:gm_n2_r1", "--launch-count", "1", "--cache-control", "all",
                   "--metrics", ",".join(h42.METRICS), "--csv", "--page", "raw", "--log-file", str(log),
                   sys.executable, str(Path(__file__).resolve()), "--child"]
        with probe.phase("profiling_merged"):
            run = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, check=False)
        print(run.stdout, flush=True)
        profile = log.read_text() if log.exists() else ""
        rows = parse_raw(profile, h42.METRICS) if run.returncode == 0 else []
        probe.result["merged"] = {"command": command, "returncode": run.returncode, "metrics": rows,
            "work": [json.loads(line[len("H42_WORK "):]) for line in run.stdout.splitlines() if line.startswith("H42_WORK ")],
            "diagnostic_log": profile if run.returncode else ""}
        probe.save()
        probe.check("explicit_merged_capture", run.returncode == 0 and len(rows) == len(h42.METRICS),
                    observed={"returncode": run.returncode, "rows": len(rows)}, reason="all requested explicit counters must survive normalization")
        probe.conclude("diagnostic_complete", "combine recovered H42 G1 and merged counters; do not treat NCU times as paired score")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--child", action="store_true")
    parser.add_argument("--self-check", action="store_true")
    parser.add_argument("--recover", nargs=2, metavar=("RAW_CSV", "OUTPUT_JSON"))
    args = parser.parse_args()
    if args.child:
        h42.child("merged")
    elif args.recover:
        recover(*args.recover)
    elif args.self_check:
        fixture = '"ID","Kernel Name","dram__bytes_read.sum"\n"","","byte"\n"0","g1","123"\n'
        assert parse_raw(fixture, ("dram__bytes_read.sum",)) == [{"Kernel Name": "g1", "Metric Name": "dram__bytes_read.sum", "Metric Unit": "byte", "Metric Value": "123"}]
        print("H43 wide raw CSV parser passed CPU self-check; no CUDA imports")
    else:
        main()
