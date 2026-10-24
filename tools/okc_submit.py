"""The only way to send code to the judge: budget check, exact snapshot, ledger, commit.

    python3 tools/okc_submit.py <problem> <check|submit> <entry> [--file submission.py] [--force]

  <entry>  the EXPERIMENTS.md entry this job belongs to, e.g. E10 or S02 (write the entry first)

Steps, in order (any failure stops before the job is sent):
1. Budget: at most 3 judge jobs per problem per UTC day (the platform's reset) and at most 1 in flight (AGENTS.md, Judge
   budget). --force overrides, for a reason you then write in the entry.
2. Snapshot: copies the file to <problem>/dev/versions/<entry>.py (refuses to overwrite a different one).
3. Sends it: `okc check|submit <file> --no-wait --json` from the problem directory.
4. Ledger: appends entry, mode, job id, time, snapshot path and sha256 to <problem>/judge/SUBMITTED.md.
5. Commits the snapshot and the ledger (path-limited `git commit -- <paths>`, so other uncommitted
   work is untouched) and prints the job id to put in the entry. Results come later via
   tools/okc_archive.py.
"""

import argparse
import datetime
import hashlib
import json
import os
import shutil
import subprocess
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OKC = os.path.expanduser("~/.okc/bin/okc")
MAX_PER_DAY, MAX_IN_FLIGHT = 3, 1


def okc_json(args, cwd=None):
    out = subprocess.run([OKC, *args, "--json"], capture_output=True, text=True, cwd=cwd)
    if out.returncode:
        sys.exit(f"okc {' '.join(args)} failed: {out.stderr.strip() or out.stdout.strip()}")
    return json.loads(out.stdout)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("problem")
    ap.add_argument("mode", choices=["check", "submit"])
    ap.add_argument("entry", help="EXPERIMENTS.md entry id, e.g. E10")
    ap.add_argument("--file", default="submission.py")
    ap.add_argument("--force", action="store_true", help="ignore the per-problem budget (justify in the entry)")
    a = ap.parse_args()
    pdir = os.path.join(REPO, a.problem)
    src = os.path.join(pdir, a.file)
    if not os.path.isfile(src):
        sys.exit(f"no such file: {src}")
    log = open(os.path.join(pdir, "EXPERIMENTS.md")).read()
    if f"## {a.entry} " not in log and f"## {a.entry}—" not in log:
        sys.exit(f"write the '## {a.entry} — ...' entry (hypothesis + setting) in {a.problem}/EXPERIMENTS.md first")

    jobs = [j for j in okc_json(["jobs"]) if j["problem"] == a.problem]
    utc = datetime.timezone.utc  # the platform's limits reset at 00:00 UTC
    today = datetime.datetime.now(utc).date()
    n_today = sum(datetime.datetime.fromtimestamp(j.get("submitted_at", 0), utc).date() == today for j in jobs)
    in_flight = [j["job_id"] for j in jobs if j.get("status") not in ("done", "failed", "rejected", "duplicate")]
    if not a.force and (n_today >= MAX_PER_DAY or len(in_flight) >= MAX_IN_FLIGHT):
        sys.exit(f"budget: {n_today} job(s) today (max {MAX_PER_DAY}), in flight {in_flight} (max {MAX_IN_FLIGHT}); "
                 "wait, or --force with a reason in the entry")

    code = open(src, "rb").read()
    digest = hashlib.sha256(code).hexdigest()[:16]
    snap = os.path.join(pdir, "dev", "versions", f"{a.entry}.py")
    if os.path.exists(snap) and open(snap, "rb").read() != code:
        sys.exit(f"{snap} exists with different content; use a new entry id")
    os.makedirs(os.path.dirname(snap), exist_ok=True)
    shutil.copyfile(src, snap)

    res = okc_json([a.mode, a.file, "--no-wait"], cwd=pdir)
    job = res.get("job_id") or res.get("id")
    if not job:
        sys.exit(f"okc returned no job id: {res}")

    ledger = os.path.join(pdir, "judge", "SUBMITTED.md")
    os.makedirs(os.path.dirname(ledger), exist_ok=True)
    if not os.path.exists(ledger):
        open(ledger, "w").write(f"# {a.problem}: code sent to the judge\n\nWritten by `tools/okc_submit.py`; "
                                "results are archived by `tools/okc_archive.py` (INDEX.md).\n\n"
                                "| entry | mode | job | sent (PT) | snapshot | sha256[:16] |\n|---|---|---|---|---|---|\n")
    now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
    rel_snap = os.path.relpath(snap, pdir)
    open(ledger, "a").write(f"| {a.entry} | {a.mode} | `{job}` | {now} | `{rel_snap}` | `{digest}` |\n")

    paths = [os.path.relpath(snap, REPO), os.path.relpath(ledger, REPO)]
    subprocess.run(["git", "add", *paths], cwd=REPO, check=True)
    msg = (f"Send {a.problem} {a.entry} to the judge ({a.mode}, job {job})\n\nSnapshot {paths[0]}, sha256 {digest}.\n\n"
           "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>")
    commit = subprocess.run(["git", "commit", "-q", "-m", msg, "--", *paths], cwd=REPO, capture_output=True, text=True)
    if commit.returncode:
        print(f"warning: git commit failed ({commit.stderr.strip()}); commit {paths} yourself", file=sys.stderr)
    print(f"{a.entry}: {a.mode} job {job}; snapshot {paths[0]}; put the job id in the entry's Setting line")


if __name__ == "__main__":
    main()
