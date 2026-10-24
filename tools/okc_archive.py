"""Archive every terminal okc job of this account into the repo, and summarize them.

    python3 tools/okc_archive.py            # fetch new finished jobs, rewrite <problem>/judge/INDEX.md
    python3 tools/okc_archive.py <job.json> # print a per-shape summary of one archived job

Each job's `okc status <job> --json` is stored as <problem>/judge/<job_id>.json with the profiler's
USDT spam removed from log_tail, and its per-shape kernel profile as <job_id>.profile.txt. INDEX.md lists every run: mode, submit time, speedup with 95%
interval, per-load speedups. Run it after jobs finish so judge results survive a change of machine.
"""

import datetime
import errno
import json
import os
import re
import stat
import subprocess
import sys
import time
from zoneinfo import ZoneInfo

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OKC = os.path.expanduser("~/.okc/bin/okc")
PROBLEMS = {
    "muse_attention_decode",
    "muse_bf16_proj",
    "muse_decode_layer",
    "muse_moe_w4a16",
    "muse_prefill_layer",
}
TERMINAL = {"done", "failed", "rejected", "duplicate", "cancelled", "canceled"}
PT = ZoneInfo("America/Los_Angeles")


def okc_json(*args):
    out = subprocess.run([OKC, *args, "--json"], capture_output=True, text=True, check=True).stdout
    return json.loads(out)


def _valid_archive_data(data, job_id, listed_status=None):
    if not isinstance(data, dict):
        return False
    if (data.get("id") or data.get("job_id")) != job_id:
        return False
    status = data.get("status")
    if status not in TERMINAL:
        return False
    if listed_status is not None and listed_status not in TERMINAL:
        return False
    normalized = lambda value: "canceled" if value in {"canceled", "cancelled"} else value
    if listed_status is not None and normalized(status) != normalized(listed_status):
        return False
    if status == "done":
        result = data.get("result")
        if not isinstance(result, dict) or "passed" not in result:
            return False
    return True


def valid_archive(path, job_id, listed_status=None):
    return _read_valid_archive(path, job_id, listed_status) is not None


def _safe_jobs(value):
    """Filter once so every archive/index path uses a validated job id."""
    jobs, seen = [], set()
    for job in value if isinstance(value, list) else []:
        if not isinstance(job, dict):
            continue
        problem, job_id = job.get("problem"), job.get("job_id")
        if problem not in PROBLEMS or not isinstance(job_id, str):
            continue
        if not re.fullmatch(r"[A-Za-z0-9_-]+", job_id) or (problem, job_id) in seen:
            continue
        seen.add((problem, job_id))
        jobs.append(job)
    return jobs


def _safe_judge_dir(problem):
    """Return a real in-repo judge directory without following symlinks."""
    repo = os.path.realpath(REPO)
    declared_problem = os.path.join(REPO, problem)
    try:
        problem_info = os.lstat(declared_problem)
    except FileNotFoundError:
        sys.exit(f"missing problem directory: {declared_problem}")
    if not stat.S_ISDIR(problem_info.st_mode) or stat.S_ISLNK(problem_info.st_mode):
        sys.exit(f"refusing symlinked or non-directory problem path: {declared_problem}")
    problem_dir = os.path.realpath(declared_problem)
    if os.path.commonpath([repo, problem_dir]) != repo or problem_dir == repo:
        sys.exit(f"problem directory escaped repository: {declared_problem}")

    judge_dir = os.path.join(problem_dir, "judge")
    try:
        judge_info = os.lstat(judge_dir)
    except FileNotFoundError:
        os.mkdir(judge_dir, 0o755)
        judge_info = os.lstat(judge_dir)
    if not stat.S_ISDIR(judge_info.st_mode) or stat.S_ISLNK(judge_info.st_mode):
        sys.exit(f"refusing symlinked or non-directory judge path: {judge_dir}")
    resolved = os.path.realpath(judge_dir)
    if os.path.commonpath([problem_dir, resolved]) != problem_dir or resolved == problem_dir:
        sys.exit(f"judge directory escaped problem directory: {judge_dir}")
    return resolved


def _fsync_dir(path):
    try:
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    except OSError:
        pass


def _atomic_bytes(path, data):
    """Write complete bytes without following a pre-planted temporary symlink."""
    parent = os.path.dirname(path)
    tmp = os.path.join(parent, f".{os.path.basename(path)}.tmp-{os.getpid()}-{time.time_ns()}")
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(tmp, flags, 0o600)
        with os.fdopen(fd, "wb") as out:
            out.write(data)
            out.flush()
            os.fsync(out.fileno())
        os.replace(tmp, path)
        _fsync_dir(parent)
    finally:
        try:
            os.unlink(tmp)
        except FileNotFoundError:
            pass


def atomic_json(path, value):
    """Write JSON without leaving a truncated file that future runs would skip."""
    _atomic_bytes(path, (json.dumps(value, indent=1) + "\n").encode())


def atomic_text(path, value):
    _atomic_bytes(path, value.encode())


def _regular_bytes_or_none(path):
    try:
        before = os.lstat(path)
    except OSError:
        return None
    if not stat.S_ISREG(before.st_mode) or before.st_nlink != 1:
        return None
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(path, flags)
    except OSError:
        return None
    try:
        with os.fdopen(fd, "rb") as src:
            after = os.fstat(src.fileno())
            if ((before.st_dev, before.st_ino) != (after.st_dev, after.st_ino)
                    or not stat.S_ISREG(after.st_mode) or after.st_nlink != 1):
                return None
            return src.read()
    except OSError:
        return None


def _safe_regular_bytes(path, purpose):
    data = _regular_bytes_or_none(path)
    if data is None:
        sys.exit(f"refusing missing, non-regular, symlinked or hard-linked {purpose}: {path}")
    return data


def _remove_generated_profile(path, profile_dir, expected):
    """Remove only the exact, still-identical CLI product from one pinned directory."""
    if os.path.dirname(path) != profile_dir:
        return False
    directory_flags = (os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
                       | getattr(os, "O_NOFOLLOW", 0))
    try:
        directory_fd = os.open(profile_dir, directory_flags)
    except OSError:
        return False
    try:
        directory_stat = os.fstat(directory_fd)
        named_directory_stat = os.stat(profile_dir, follow_symlinks=False)
        if (not stat.S_ISDIR(directory_stat.st_mode)
                or (directory_stat.st_dev, directory_stat.st_ino)
                != (named_directory_stat.st_dev, named_directory_stat.st_ino)):
            return False

        name = os.path.basename(path)
        file_flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
        try:
            file_fd = os.open(name, file_flags, dir_fd=directory_fd)
        except OSError:
            return False
        try:
            file_stat = os.fstat(file_fd)
            named_file_stat = os.stat(name, dir_fd=directory_fd, follow_symlinks=False)
            if (not stat.S_ISREG(file_stat.st_mode) or file_stat.st_nlink != 1
                    or file_stat.st_uid != os.geteuid()
                    or (file_stat.st_dev, file_stat.st_ino)
                    != (named_file_stat.st_dev, named_file_stat.st_ino)):
                return False
            with os.fdopen(file_fd, "rb", closefd=False) as generated:
                if generated.read() != expected:
                    return False
            # Recheck the directory name and file name immediately before the
            # dir-fd-relative unlink. If either was replaced, leave it alone.
            final_directory_stat = os.stat(profile_dir, follow_symlinks=False)
            final_file_stat = os.stat(name, dir_fd=directory_fd, follow_symlinks=False)
            if ((directory_stat.st_dev, directory_stat.st_ino)
                    != (final_directory_stat.st_dev, final_directory_stat.st_ino)
                    or (file_stat.st_dev, file_stat.st_ino)
                    != (final_file_stat.st_dev, final_file_stat.st_ino)):
                return False
            os.unlink(name, dir_fd=directory_fd)
            return True
        finally:
            os.close(file_fd)
    except OSError:
        return False
    finally:
        os.close(directory_fd)


def _remove_empty_profile_dir(profile_dir):
    """Best-effort cleanup that can never recurse into concurrent contents."""
    try:
        os.rmdir(profile_dir)
    except FileNotFoundError:
        pass
    except OSError as exc:
        if exc.errno not in (errno.ENOTEMPTY, errno.EEXIST):
            raise


def _read_valid_archive(path, job_id, listed_status=None):
    raw = _regular_bytes_or_none(path)
    if raw is None:
        return None
    try:
        data = json.loads(raw)
    except (UnicodeDecodeError, json.JSONDecodeError):
        return None
    return data if _valid_archive_data(data, job_id, listed_status) else None


def _validate_optional_dir(path, parent, purpose):
    try:
        info = os.lstat(path)
    except FileNotFoundError:
        return False
    if not stat.S_ISDIR(info.st_mode) or stat.S_ISLNK(info.st_mode):
        sys.exit(f"refusing symlinked or non-directory {purpose}: {path}")
    resolved = os.path.realpath(path)
    if os.path.commonpath([parent, resolved]) != parent or resolved == parent:
        sys.exit(f"{purpose} escaped its parent: {path}")
    return True


def _profile_candidates(problem_dir, job_id):
    """Find CLI-created profile text files without traversing directory links."""
    profile_dirs = []
    for current, directories, _files in os.walk(problem_dir, topdown=True, followlinks=False):
        safe_children = []
        for name in directories:
            declared = os.path.join(current, name)
            try:
                info = os.lstat(declared)
            except OSError:
                continue
            if not stat.S_ISDIR(info.st_mode) or stat.S_ISLNK(info.st_mode):
                continue
            resolved = os.path.realpath(declared)
            if os.path.commonpath([problem_dir, resolved]) != problem_dir:
                continue
            if name == "profiles":
                profile_dirs.append(resolved)
            else:
                safe_children.append(name)
        directories[:] = safe_children

    repo = os.path.realpath(REPO)
    legacy = os.path.join(repo, "profiles")
    if _validate_optional_dir(legacy, repo, "legacy profile directory"):
        profile_dirs.append(os.path.realpath(legacy))

    candidates = []
    for profile_dir in sorted(set(profile_dirs)):
        try:
            entries = os.scandir(profile_dir)
        except OSError:
            continue
        with entries:
            for entry in entries:
                if job_id in entry.name and entry.name.endswith(".txt"):
                    candidates.append(entry.path)
    return sorted(set(candidates))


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
    with open(path, encoding="utf-8") as archived:
        job = json.load(archived)
    if not isinstance(job, dict):
        sys.exit(f"invalid archived job: {path}")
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
    jobs = _safe_jobs(okc_json("jobs"))
    judge_dirs = {problem: _safe_judge_dir(problem) for problem in {j["problem"] for j in jobs}}
    new = 0
    for j in jobs:
        problem, job_id = j["problem"], j["job_id"]
        if j.get("status") not in TERMINAL:
            continue
        judge_dir = judge_dirs[problem]
        path = os.path.join(judge_dir, f"{job_id}.json")
        if valid_archive(path, job_id, j.get("status")):
            continue
        data = okc_json("status", job_id)
        if not _valid_archive_data(data, job_id, j.get("status")):
            print(f"warning: status for {job_id} was incomplete or nonterminal; not archiving", file=sys.stderr)
            continue
        result = data.get("result") or {}
        if "log_tail" in result:
            result["log_tail"] = "\n".join(l for l in result["log_tail"].splitlines() if "USDT" not in l)
        atomic_json(path, data)
        new += 1
    for j in jobs:  # the per-shape kernel breakdown okc downloads (once per job) as profiles/<...><job>.txt
        problem, job_id = j["problem"], j["job_id"]
        judge_dir = judge_dirs[problem]
        prof = os.path.join(judge_dir, f"{job_id}.profile.txt")
        if j.get("status") != "done" or os.path.exists(prof) or not os.path.isdir(judge_dir):
            continue
        profile_dir = os.path.join(judge_dir, "profiles")
        profile_dir_preexisting = _validate_optional_dir(
            profile_dir, judge_dir, "downloaded profile directory"
        )
        subprocess.run([OKC, "status", job_id], cwd=judge_dir, capture_output=True, text=True)
        _validate_optional_dir(profile_dir, judge_dir, "downloaded profile directory")
        # The CLI may place profiles beside the submitted snapshot. Search
        # only real `profiles` directories below this problem, plus the
        # validated repo-root legacy directory; never recurse through links.
        found = _profile_candidates(os.path.realpath(os.path.join(REPO, problem)), job_id)
        if found:
            profile_bytes = _safe_regular_bytes(found[0], "downloaded profile")
            _atomic_bytes(prof, profile_bytes)
            if not profile_dir_preexisting:
                _remove_generated_profile(found[0], profile_dir, profile_bytes)
        if (not profile_dir_preexisting
                and _validate_optional_dir(profile_dir, judge_dir, "downloaded profile directory")):
            _remove_empty_profile_dir(profile_dir)
    print(f"archived {new} new job(s)")
    by_problem = {}
    for j in jobs:
        by_problem.setdefault(j["problem"], []).append(j)
    for problem, items in by_problem.items():
        lines = [f"# {problem}: judge runs", "",
                 "Archived by `tools/okc_archive.py`; one JSON per terminal job in this folder. "
                 "Times are PT. Queued jobs are listed without results.", "",
                 "| job | mode | submitted | status | speedup | 95% interval | loads |", "|---|---|---|---|---|---|---|"]
        for j in sorted(items, key=lambda j: j.get("submitted_at", 0)):
            try:
                when = datetime.datetime.fromtimestamp(float(j.get("submitted_at", 0)), PT).strftime("%m-%d %H:%M")
            except (TypeError, ValueError, OSError):
                when = ""
            path = os.path.join(judge_dirs[problem], f"{j['job_id']}.json")
            speed = ci = ld = ""
            status = j.get("status", "")
            archived = _read_valid_archive(path, j["job_id"], j.get("status"))
            if archived is not None:
                r = archived.get("result") or {}
                status = "passed" if r.get("passed") else (r.get("status") or status)
                if r.get("speedup"):
                    speed = f"{r['speedup']:.4f}x"
                    ci = "[{:.3f}, {:.3f}]".format(*r["speedup_ci"]) if r.get("speedup_ci") else ""
                    ld = ", ".join(f"{k} {b / o:.3f}" for k, (o, b) in loads(r).items())
            lines.append(f"| `{j['job_id']}` | {j.get('mode', '')} | {when} | {status} | {speed} | {ci} | {ld} |")
        atomic_text(os.path.join(judge_dirs[problem], "INDEX.md"), "\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
