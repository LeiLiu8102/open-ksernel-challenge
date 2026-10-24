"""Archive every finished okc job of this account into the repo, and summarize them.

    python3 tools/okc_archive.py            # fetch new finished jobs, rewrite <problem>/judge/INDEX.md
    python3 tools/okc_archive.py <job.json> # print a per-shape summary of one archived job

Each job's `okc status <job> --json` is stored as <problem>/judge/<job_id>.json with the profiler's
USDT spam removed from log_tail, and its per-shape kernel profile as <job_id>.profile.txt. INDEX.md lists every run: mode, submit time, speedup with 95%
interval, per-load speedups. Run it after jobs finish so judge results survive a change of machine.
"""

import datetime
import glob
import json
import os
import shutil
import subprocess
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OKC = os.path.expanduser("~/.okc/bin/okc")


def okc_json(*args):
    out = subprocess.run([OKC, *args, "--json"], capture_output=True, text=True, check=True).stdout
    return json.loads(out)


def loads(result):
    """{load: (ours_us, sglang_us)} summed with each shape's weight, from a result's benchmark records."""
    totals = {}
    for rec in result.get("records", []):
        if rec.get("event") == "benchmark":
            case = rec["case"]
            weight = case.get("weight", 1)
            entry = totals.setdefault(case.get("load", "?"), [0.0, 0.0])
            entry[0] += weight * rec["median_ns"] / 1e3
            entry[1] += weight * rec["baseline_ns"] / 1e3
    return totals


def summarize(path):
    job = json.load(open(path))
    r = job.get("result") or {}
    print(f"{job['id']} {job.get('board')} {job.get('mode')} status={r.get('status')} passed={r.get('passed')} "
          f"speedup={r.get('speedup')} ci={r.get('speedup_ci')}")
    for rec in r.get("records", []):
        if rec.get("event") == "test" and rec.get("status") != "pass":
            print("  FAILED TEST", rec.get("case"), rec.get("message", "")[:300])
        if rec.get("event") == "benchmark":
            c = rec["case"]
            label = ", ".join(f"{k} {v}" for k, v in c.items() if k not in ("seed", "weight"))
            print(f"  {label:70s} ours {rec['median_ns'] / 1e3:9.2f} us  sglang {rec['baseline_ns'] / 1e3:9.2f} us  "
                  f"{rec['speedup']:.3f}x")
    for load, (ours, base) in loads(r).items():
        print(f"  LOAD {load:12s} {base / ours:.3f}x")


def main():
    if len(sys.argv) > 1:
        summarize(sys.argv[1])
        return
    jobs = okc_json("jobs")
    new = 0
    for j in jobs:
        if j.get("status") != "done":
            continue
        problem = j["problem"]
        path = os.path.join(REPO, problem, "judge", f"{j['job_id']}.json")
        if os.path.exists(path):
            continue
        data = okc_json("status", j["job_id"])
        result = data.get("result") or {}
        if "log_tail" in result:
            result["log_tail"] = "\n".join(l for l in result["log_tail"].splitlines() if "USDT" not in l)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as f:
            json.dump(data, f, indent=1)
        new += 1
    for j in jobs:  # the per-shape kernel breakdown okc downloads (once per job) as profiles/<...><job>.txt
        judge_dir = os.path.join(REPO, j["problem"], "judge")
        prof = os.path.join(judge_dir, f"{j['job_id']}.profile.txt")
        if j.get("status") != "done" or os.path.exists(prof) or not os.path.isdir(judge_dir):
            continue
        subprocess.run([OKC, "status", j["job_id"]], cwd=judge_dir, capture_output=True, text=True)
        found = glob.glob(os.path.join(REPO, "*", "profiles", f"*{j['job_id']}*.txt")) + \
            glob.glob(os.path.join(REPO, "profiles", f"*{j['job_id']}*.txt"))
        if found:
            shutil.copyfile(found[0], prof)
        shutil.rmtree(os.path.join(judge_dir, "profiles"), ignore_errors=True)
    print(f"archived {new} new job(s)")
    by_problem = {}
    for j in jobs:
        by_problem.setdefault(j["problem"], []).append(j)
    for problem, items in by_problem.items():
        lines = [f"# {problem}: judge runs", "",
                 "Archived by `tools/okc_archive.py`; one JSON per finished job in this folder. "
                 "Times are PT. Queued jobs are listed without results.", "",
                 "| job | mode | submitted | status | speedup | 95% interval | loads |", "|---|---|---|---|---|---|---|"]
        for j in sorted(items, key=lambda j: j.get("submitted_at", 0)):
            when = datetime.datetime.fromtimestamp(j.get("submitted_at", 0)).strftime("%m-%d %H:%M")
            path = os.path.join(REPO, problem, "judge", f"{j['job_id']}.json")
            speed = ci = ld = ""
            status = j.get("status", "")
            if os.path.exists(path):
                r = (json.load(open(path)).get("result") or {})
                status = "passed" if r.get("passed") else (r.get("status") or status)
                if r.get("speedup"):
                    speed = f"{r['speedup']:.4f}x"
                    ci = "[{:.3f}, {:.3f}]".format(*r["speedup_ci"]) if r.get("speedup_ci") else ""
                    ld = ", ".join(f"{k} {b / o:.3f}" for k, (o, b) in loads(r).items())
            lines.append(f"| `{j['job_id']}` | {j.get('mode', '')} | {when} | {status} | {speed} | {ci} | {ld} |")
        os.makedirs(os.path.join(REPO, problem, "judge"), exist_ok=True)
        with open(os.path.join(REPO, problem, "judge", "INDEX.md"), "w") as f:
            f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
