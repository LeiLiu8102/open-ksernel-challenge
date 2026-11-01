"""The only way to send code to the judge: budget, snapshot, intent, ledger, commit.

    python3 tools/okc_submit.py <problem> <check|submit> <entry> [--file submission.py] [--force]

Write a fresh ``## <entry> — ...`` section with ``- Result: pending.`` first. The
tool snapshots immutable bytes, durably records an intent before contacting the
judge, sends that snapshot, records the returned job id, and commits the
snapshot/ledger/experiment entry. An unresolved intent is reconciled against
``okc jobs`` and is never blindly submitted again.
"""

from __future__ import annotations

import argparse
import contextlib
import datetime
import fcntl
import hashlib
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
# Project-wide cap per PT day across all problems. The judge's own limits are 10 scored runs and 20
# checks per problem per day; 12 keeps a sweep-per-check cadence possible with one job in flight.
MAX_PER_DAY, MAX_IN_FLIGHT = 12, 1
INTENT_VERSION = 2
RECOVERY_CLOCK_SKEW_SECONDS = 120
RECOVERY_ACCEPTANCE_WINDOW_SECONDS = 300
PT = ZoneInfo("America/Los_Angeles")
TERMINAL = {"done", "failed", "rejected", "duplicate", "cancelled", "canceled"}
PROBLEMS = {
    "muse_attention_decode",
    "muse_bf16_proj",
    "muse_decode_layer",
    "muse_moe_w4a16",
    "muse_prefill_layer",
}


def okc_json(args, cwd=None):
    out = subprocess.run([OKC, *args, "--json"], capture_output=True, text=True, cwd=cwd)
    if out.returncode:
        sys.exit(f"okc {' '.join(args)} failed: {out.stderr.strip() or out.stdout.strip()}")
    return json.loads(out.stdout)


def _git_retry(args, attempts=10):
    """Retry short-lived Git index contention without broadening the paths."""
    result = None
    for attempt in range(attempts):
        result = subprocess.run(["git", *args], cwd=REPO, capture_output=True, text=True)
        if result.returncode == 0 or "index.lock" not in result.stderr or attempt + 1 == attempts:
            return result
        time.sleep(0.5)
    return result


def _fsync_dir(path):
    try:
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    except OSError:
        # The rename remains atomic on filesystems that do not permit fsync on
        # directories; only crash-durability of the directory entry is weaker.
        pass


def _atomic_bytes(path, data):
    parent = os.path.dirname(path)
    tmp = os.path.join(parent, f".{os.path.basename(path)}.tmp-{os.getpid()}-{time.time_ns()}")
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(tmp, flags, 0o600)
        with os.fdopen(fd, "wb") as out:
            out.write(data)
            out.flush()
            os.fsync(out.fileno())
        # Replacing a path replaces a symlink itself; it never follows it.
        os.replace(tmp, path)
        _fsync_dir(parent)
    finally:
        try:
            os.unlink(tmp)
        except FileNotFoundError:
            pass


def _atomic_new_bytes(path, data):
    """Publish complete bytes without ever replacing an existing path."""
    parent = os.path.dirname(path)
    tmp = os.path.join(parent, f".{os.path.basename(path)}.tmp-{os.getpid()}-{time.time_ns()}")
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(tmp, flags, 0o600)
        with os.fdopen(fd, "wb") as out:
            out.write(data)
            out.flush()
            os.fsync(out.fileno())
        try:
            # A same-directory hard link is an atomic no-replace publish:
            # EEXIST means another writer won, and its path is left untouched.
            os.link(tmp, path)
        except FileExistsError:
            return False
        _fsync_dir(parent)
        return True
    finally:
        try:
            os.unlink(tmp)
        except FileNotFoundError:
            pass


def _atomic_json(path, value):
    _atomic_bytes(path, (json.dumps(value, indent=2, sort_keys=True) + "\n").encode())


def _safe_regular_bytes(path, purpose):
    try:
        before = os.lstat(path)
    except FileNotFoundError:
        sys.exit(f"missing {purpose}: {path}")
    if not stat.S_ISREG(before.st_mode) or before.st_nlink != 1:
        sys.exit(f"refusing non-regular, symlinked or hard-linked {purpose}: {path}")
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(path, flags)
    except OSError as exc:
        sys.exit(f"cannot safely open {purpose} {path}: {exc}")
    with os.fdopen(fd, "rb") as src:
        after = os.fstat(src.fileno())
        if ((before.st_dev, before.st_ino) != (after.st_dev, after.st_ino)
                or not stat.S_ISREG(after.st_mode) or after.st_nlink != 1):
            sys.exit(f"{purpose} changed while opening it: {path}")
        return src.read()


def _problem_dir(problem):
    declared = os.path.join(REPO, problem)
    try:
        info = os.lstat(declared)
    except FileNotFoundError:
        sys.exit(f"missing problem directory: {declared}")
    if not stat.S_ISDIR(info.st_mode) or stat.S_ISLNK(info.st_mode):
        sys.exit(f"refusing symlinked or non-directory problem path: {declared}")
    pdir = os.path.realpath(declared)
    repo = os.path.realpath(REPO)
    if os.path.commonpath([repo, pdir]) != repo or pdir == repo:
        sys.exit(f"problem directory escaped repository: {declared}")
    return pdir


def _ensure_child_dirs(root, parts):
    current = root
    for part in parts:
        current = os.path.join(current, part)
        try:
            info = os.lstat(current)
        except FileNotFoundError:
            os.mkdir(current, 0o755)
            info = os.lstat(current)
        if not stat.S_ISDIR(info.st_mode) or stat.S_ISLNK(info.st_mode):
            sys.exit(f"refusing symlinked or non-directory path component: {current}")
    return current


def _publish_snapshot(pdir, entry, code):
    versions = _ensure_child_dirs(pdir, ("dev", "versions"))
    snap = os.path.join(versions, f"{entry}.py")
    if os.path.lexists(snap):
        existing = _safe_regular_bytes(snap, "snapshot")
        if existing != code:
            sys.exit(f"{snap} exists with different content; use a new entry id")
        return snap  # Preserve an identical immutable snapshot's inode/mtime.
    if not _atomic_new_bytes(snap, code):
        existing = _safe_regular_bytes(snap, "snapshot")
        if existing != code:
            sys.exit(f"{snap} appeared with different content; use a new entry id")
    if _safe_regular_bytes(snap, "snapshot") != code:
        sys.exit(f"snapshot verification failed: {snap}")
    return snap


def _validate_source(a):
    if a.problem not in PROBLEMS:
        sys.exit(f"unknown problem {a.problem!r}; choose one of: {', '.join(sorted(PROBLEMS))}")
    if not re.fullmatch(r"[A-Za-z][A-Za-z0-9._-]*", a.entry):
        sys.exit("entry must start with a letter and contain only letters, digits, dot, underscore or hyphen")

    pdir = _problem_dir(a.problem)
    src = os.path.realpath(os.path.join(pdir, a.file))
    if os.path.commonpath([pdir, src]) != pdir:
        sys.exit(f"--file must stay inside {a.problem}: {a.file}")
    if not os.path.isfile(src):
        sys.exit(f"no such file: {src}")

    with open(src, "rb") as source_file:
        code = source_file.read()
    first_line = code.splitlines()[0].decode("utf-8", errors="replace") if code.splitlines() else ""
    marker = f"# okc: problem={a.problem}"
    if first_line != marker:
        sys.exit(f"wrong or missing first-line marker in {a.file}: expected {marker!r}, got {first_line!r}")

    experiments = os.path.join(pdir, "EXPERIMENTS.md")
    with open(experiments, encoding="utf-8") as experiment_file:
        log = experiment_file.read()
    heading = rf"^##\s+{re.escape(a.entry)}\s*—"
    section = re.search(rf"({heading}.*?)(?=^##\s|\Z)", log, flags=re.MULTILINE | re.DOTALL)
    if not section:
        sys.exit(f"write the '## {a.entry} — ...' entry (hypothesis + setting) in {a.problem}/EXPERIMENTS.md first")
    if not re.search(r"^- Result:\s*pending\.?\s*$", section.group(1), flags=re.MULTILINE | re.IGNORECASE):
        sys.exit(f"{a.entry} is not a fresh pending entry; use a new id and include '- Result: pending.'")
    return pdir, code


def _ledger_job(text, entry):
    for line in text.splitlines():
        if not line.startswith("|"):
            continue
        cells = [cell.strip().strip("`") for cell in line.strip().strip("|").split("|")]
        if len(cells) >= 3 and cells[0] == entry:
            return cells[2]
    return None


def _write_ledger(pdir, intent):
    judge_dir = _ensure_child_dirs(pdir, ("judge",))
    ledger = os.path.join(judge_dir, "SUBMITTED.md")
    if os.path.lexists(ledger):
        text = _safe_regular_bytes(ledger, "submission ledger").decode()
    else:
        text = (f"# {intent['problem']}: code sent to the judge\n\n"
                "Written by `tools/okc_submit.py`; results are archived by "
                "`tools/okc_archive.py` (INDEX.md).\n\n"
                "| entry | mode | job | sent (PT) | snapshot | sha256[:16] |\n"
                "|---|---|---|---|---|---|\n")
    existing = _ledger_job(text, intent["entry"])
    if existing:
        if existing != intent["job_id"]:
            sys.exit(f"ledger entry {intent['entry']} names {existing}, not recovered job {intent['job_id']}")
        return ledger
    row = (f"| {intent['entry']} | {intent['mode']} | `{intent['job_id']}` | {intent['sent_pt']} | "
           f"`{intent['snapshot']}` | `{intent['sha256'][:16]}` |\n")
    _atomic_bytes(ledger, (text + row).encode())
    return ledger


def _git_common_dir():
    result = subprocess.run(
        ["git", "rev-parse", "--git-common-dir"],
        cwd=REPO,
        check=True,
        capture_output=True,
        text=True,
    )
    path = result.stdout.strip()
    if not os.path.isabs(path):
        path = os.path.join(REPO, path)
    return os.path.realpath(path)


@contextlib.contextmanager
def _file_lock(path):
    flags = os.O_RDWR | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(path, flags, 0o600)
    with os.fdopen(fd, "r+") as lock_file:
        fcntl.flock(lock_file, fcntl.LOCK_EX)
        yield


def _intent_path(common_dir, problem):
    return os.path.join(common_dir, f"okc-submit-{problem}.intent.json")


def _load_intent(path):
    if not os.path.lexists(path):
        return None
    try:
        value = json.loads(_safe_regular_bytes(path, "submission intent"))
    except json.JSONDecodeError as exc:
        sys.exit(f"invalid submission intent {path}: {exc}")
    if not isinstance(value, dict):
        sys.exit(f"invalid submission intent {path}: expected an object")
    return value


def _write_intent(path, value):
    _atomic_json(path, value)


def _remove_intent(path):
    try:
        os.unlink(path)
        _fsync_dir(os.path.dirname(path))
    except FileNotFoundError:
        pass


def _validate_intent_worktree(intent, intent_file):
    origin = intent.get("worktree_root")
    current = os.path.realpath(REPO)
    if (not isinstance(origin, str) or not os.path.isabs(origin)
            or os.path.realpath(origin) != origin):
        sys.exit(f"invalid originating worktree in submission intent {intent_file}: {origin!r}")
    if origin != current:
        sys.exit(
            f"unresolved submission intent {intent_file} originated in {origin}, not {current}; "
            "rerun the exact command from the originating worktree so its snapshot, ledger and "
            "EXPERIMENTS.md are finished and committed together"
        )


def _commit_submission(intent, snap, ledger, pdir, common_dir):
    paths = [
        os.path.relpath(snap, REPO),
        os.path.relpath(ledger, REPO),
        os.path.relpath(os.path.join(pdir, "EXPERIMENTS.md"), REPO),
    ]
    message = (f"Send {intent['problem']} {intent['entry']} to the judge "
               f"({intent['mode']}, job {intent['job_id']})\n\n"
               f"Snapshot {paths[0]}, sha256 {intent['sha256'][:16]}.\n\n"
               "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>")
    with _file_lock(os.path.join(common_dir, "okc-submit-git.lock")):
        added = _git_retry(["add", "--", *paths])
        if added.returncode:
            print(f"warning: git add failed ({added.stderr.strip()}); commit {paths} yourself", file=sys.stderr)
            return False
        staged = _git_retry(["diff", "--cached", "--quiet", "--", *paths])
        if staged.returncode == 0:
            return True  # Recovery after commit succeeded but intent cleanup did not.
        if staged.returncode != 1:
            print(f"warning: cannot inspect staged paths ({staged.stderr.strip()})", file=sys.stderr)
            return False
        commit = _git_retry(["commit", "-q", "-m", message, "--", *paths])
        if commit.returncode:
            print(f"warning: git commit failed ({commit.stderr.strip()}); commit {paths} yourself", file=sys.stderr)
            return False
    return True


def _finish_intent(a, intent, common_dir, intent_file):
    _validate_intent_worktree(intent, intent_file)
    pdir = _problem_dir(a.problem)
    expected_rel = os.path.join("dev", "versions", f"{a.entry}.py")
    if intent.get("snapshot") != expected_rel:
        sys.exit(f"intent snapshot is not the expected immutable path: {intent.get('snapshot')!r}")
    snap = os.path.join(pdir, expected_rel)
    code = _safe_regular_bytes(snap, "snapshot")
    if hashlib.sha256(code).hexdigest() != intent.get("sha256"):
        sys.exit(f"snapshot digest no longer matches the unresolved intent: {snap}")
    job = intent.get("job_id")
    if not isinstance(job, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", job):
        sys.exit(f"invalid job id in submission intent: {job!r}")

    ledger = _write_ledger(pdir, intent)
    committed = _commit_submission(intent, snap, ledger, pdir, common_dir)
    print(f"{a.entry}: {a.mode} job {job}; snapshot {os.path.relpath(snap, REPO)}; "
          "put the job id in the entry's Setting line")
    if committed:
        _remove_intent(intent_file)
        return 0
    print(f"submission intent retained for recovery: {intent_file}", file=sys.stderr)
    return 1


def _recover_intent(a, intent, common_dir, intent_file):
    expected = {"version": INTENT_VERSION, "problem": a.problem, "entry": a.entry, "mode": a.mode}
    mismatches = {key: (intent.get(key), value) for key, value in expected.items()
                  if intent.get(key) != value}
    if mismatches:
        sys.exit(f"unresolved submission intent {intent_file} belongs to another request: {mismatches}")
    _validate_intent_worktree(intent, intent_file)

    if not intent.get("job_id"):
        jobs = okc_json(["jobs"])
        known = set(intent.get("known_job_ids") or [])
        created = float(intent.get("created_at", 0))
        candidates = []
        for job in jobs if isinstance(jobs, list) else []:
            if not isinstance(job, dict):
                continue
            job_id = job.get("job_id")
            try:
                submitted = float(job.get("submitted_at", 0) or 0)
            except (TypeError, ValueError):
                submitted = 0
            # The CLI names scored submissions "submit", while jobs/status
            # reports the same operation as mode "run".
            reported_mode = job.get("mode")
            expected_modes = {a.mode, "run" if a.mode == "submit" else a.mode}
            in_window = (
                created - RECOVERY_CLOCK_SKEW_SECONDS
                <= submitted
                <= created + RECOVERY_ACCEPTANCE_WINDOW_SECONDS
            )
            if (job.get("problem") == a.problem
                    and isinstance(job_id, str)
                    and re.fullmatch(r"[A-Za-z0-9_-]+", job_id)
                    and job_id not in known
                    and reported_mode in expected_modes
                    and in_window):
                candidates.append(job_id)
        candidates = sorted(set(candidates))
        if len(candidates) != 1:
            sys.exit(
                f"unresolved pre-send intent {intent_file}; found {len(candidates)} possible new jobs "
                f"{candidates}. Inspect `okc jobs` and do not resubmit. If you prove no job was accepted, "
                "preserve the durable intent and reconcile the outcome before any retry."
            )
        intent["job_id"] = candidates[0]
        _write_intent(intent_file, intent)
        print(f"recovered accepted {a.mode} job {candidates[0]} from okc jobs", flush=True)
    return _finish_intent(a, intent, common_dir, intent_file)


def _submitted_today(job, today, timezone):
    try:
        return datetime.datetime.fromtimestamp(float(job.get("submitted_at", 0)), timezone).date() == today
    except (AttributeError, TypeError, ValueError, OSError):
        return False


def _submit_locked(a, common_dir):
    intent_file = _intent_path(common_dir, a.problem)
    unresolved = _load_intent(intent_file)
    if unresolved is not None:
        return _recover_intent(a, unresolved, common_dir, intent_file)
    for problem in sorted(PROBLEMS - {a.problem}):
        other = _intent_path(common_dir, problem)
        if os.path.lexists(other):
            sys.exit(f"unresolved project submission intent {other}; finish its originating request first")

    pdir, code = _validate_source(a)
    ledger = os.path.join(pdir, "judge", "SUBMITTED.md")
    if os.path.lexists(ledger):
        ledger_text = _safe_regular_bytes(ledger, "submission ledger").decode()
        if _ledger_job(ledger_text, a.entry):
            sys.exit(f"entry {a.entry} is already present in {os.path.relpath(ledger, REPO)}; use a new entry id")

    jobs = okc_json(["jobs"])
    jobs = jobs if isinstance(jobs, list) else []
    problem_jobs = [job for job in jobs if isinstance(job, dict) and job.get("problem") == a.problem]
    today = datetime.datetime.now(PT).date()
    project_jobs = [job for job in jobs if isinstance(job, dict)]
    n_today = sum(_submitted_today(job, today, PT) for job in project_jobs)
    in_flight = [job.get("job_id") for job in project_jobs if job.get("status") not in TERMINAL]
    if n_today >= MAX_PER_DAY or len(in_flight) >= MAX_IN_FLIGHT:
        sys.exit(f"project budget: {n_today} job(s) on {today} PT (max {MAX_PER_DAY}), "
                 f"in flight {in_flight} (max {MAX_IN_FLIGHT}); wait; --force cannot bypass this budget")

    snap = _publish_snapshot(pdir, a.entry, code)
    digest = hashlib.sha256(code).hexdigest()
    intent = {
        "version": INTENT_VERSION,
        "problem": a.problem,
        "entry": a.entry,
        "mode": a.mode,
        "worktree_root": os.path.realpath(REPO),
        "snapshot": os.path.relpath(snap, pdir),
        "sha256": digest,
        "created_at": time.time(),
        "known_job_ids": sorted(
            job["job_id"] for job in problem_jobs
            if isinstance(job.get("job_id"), str)
        ),
        "sent_pt": datetime.datetime.now(PT).strftime("%Y-%m-%d %H:%M %Z"),
    }
    _write_intent(intent_file, intent)

    try:
        response = okc_json([a.mode, intent["snapshot"], "--no-wait"], cwd=pdir)
    except BaseException:
        print(f"submission outcome unresolved; intent retained at {intent_file}", file=sys.stderr)
        raise
    job_id = (response.get("job_id") or response.get("id")) if isinstance(response, dict) else None
    if not isinstance(job_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", job_id):
        sys.exit(f"okc returned no valid job id; intent retained at {intent_file}: {response}")
    intent["job_id"] = job_id
    _write_intent(intent_file, intent)
    print(f"judge accepted {a.mode} job {job_id}; recording snapshot and ledger", flush=True)
    return _finish_intent(a, intent, common_dir, intent_file)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("problem")
    parser.add_argument("mode", choices=["check", "submit"])
    parser.add_argument("entry", help="EXPERIMENTS.md entry id, e.g. E10")
    parser.add_argument("--file", default="submission.py")
    parser.add_argument("--force", action="store_true", help="legacy flag; never bypasses the global PT budget")
    args = parser.parse_args()
    if args.problem not in PROBLEMS:
        sys.exit(f"unknown problem {args.problem!r}; choose one of: {', '.join(sorted(PROBLEMS))}")

    common_dir = _git_common_dir()
    lock_path = os.path.join(common_dir, "okc-submit-project.lock")
    with _file_lock(lock_path):
        return _submit_locked(args, common_dir)


if __name__ == "__main__":
    sys.exit(main())
