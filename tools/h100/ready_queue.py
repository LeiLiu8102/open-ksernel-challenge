#!/usr/bin/env python3
"""Local ready queue of reviewed, independent H100 experiments; never submits to the judge.

add freezes committed source; work runs through the existing run.sh --lock.
State and full logs are local. export produces reviewable, trackable evidence.
"""

from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import signal
import sqlite3
import subprocess
import sys
import tarfile
import time
import uuid

from probe_events import PREFIX
from probe import json_values


def utcnow():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def git(root, *args):
    return subprocess.check_output(["git", "-C", str(root), *args], text=True).strip()


def tree_digest(source):
    digest = hashlib.sha256()
    for path in sorted(source.rglob("*")):
        if path.is_symlink():
            raise ValueError("frozen source contains a symlink")
        if path.is_file():
            digest.update(path.relative_to(source).as_posix().encode() + b"\0")
            digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


class ReadyQueue:
    def __init__(self, root, db=None):
        self.root = Path(root).resolve()
        common = Path(git(self.root, "rev-parse", "--git-common-dir"))
        common = common if common.is_absolute() else self.root / common
        self.db = Path(db or common / "okc-h100-queue.sqlite3")
        self.db.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(self.db, timeout=30)
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript("""
            CREATE TABLE IF NOT EXISTS jobs (
                id TEXT PRIMARY KEY, experiment TEXT UNIQUE, workspace TEXT UNIQUE,
                priority INTEGER, state TEXT, added_at TEXT, manifest TEXT,
                revision TEXT, source TEXT, returncode INTEGER, note TEXT
            );
            CREATE TABLE IF NOT EXISTS events (
                seq INTEGER PRIMARY KEY AUTOINCREMENT, job_id TEXT,
                received_at TEXT, payload TEXT
            );
            CREATE TABLE IF NOT EXISTS analyses (
                job_id TEXT PRIMARY KEY, decision TEXT, analysis TEXT,
                result TEXT, completed_at TEXT
            );
        """)

    def close(self):
        self.conn.close()

    def record(self, job_id, stage, **details):
        self.ingest(job_id, {"run_id": job_id, "stage": stage, "at": utcnow(),
                             "source": "queue", "details": details})

    def ingest(self, job_id, event):
        if event.get("run_id") != job_id or not isinstance(event.get("stage"), str):
            raise ValueError("event does not belong to this job")
        with self.conn:
            self.conn.execute("INSERT INTO events(job_id, received_at, payload) VALUES (?, ?, ?)",
                              (job_id, utcnow(), json.dumps(event, sort_keys=True)))

    def add(self, manifest):
        # Admission freezes transport; worker environment cannot repair a stale default.
        host = os.environ.get("OKC_H100", "").strip()
        if not host:
            raise ValueError("set OKC_H100 explicitly before queue add; transport is frozen at admission")
        manifest = dict(manifest)
        for key in ("problem", "experiment", "owner", "workspace", "question"):
            if not isinstance(manifest.get(key), str) or not manifest[key].strip():
                raise ValueError(f"manifest requires {key}")
        problem, entry, workspace = (manifest[k] for k in ("problem", "experiment", "workspace"))
        if not re.fullmatch(r"muse_[a-z0-9_]+", problem) or not re.fullmatch(r"H[0-9]+", entry):
            raise ValueError("expected a muse_* problem and an H experiment")
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}", workspace):
            raise ValueError("invalid workspace")
        if manifest.get("independent") is not True:
            raise ValueError("only reviewed, decision-independent experiments can be ready")
        argv = manifest.get("argv")
        if (not isinstance(argv, list) or len(argv) < 2 or argv[0] not in {"python", "python3"}
                or not all(isinstance(x, str) and "\0" not in x for x in argv)):
            raise ValueError("argv must start with python/python3 and a relative script, with no shell")
        script = Path(argv[1])
        if (script.is_absolute() or ".." in script.parts or script.suffix != ".py"
                or not (argv[1].startswith(problem + "/dev/") or argv[1] == "tools/h100/bench.py")):
            raise ValueError("only a problem dev probe or tools/h100/bench.py can be queued")
        priority = manifest.get("priority", 0)
        if type(priority) is not int:
            raise ValueError("priority must be an integer (higher runs first)")
        revision = git(self.root, "rev-parse", "HEAD")
        log_path = problem + "/EXPERIMENTS.md"
        log = git(self.root, "show", f"{revision}:{log_path}")
        section = re.search(r"^## " + re.escape(entry) + r"\b[^\n]*\n(.*?)(?=^## |\Z)", log, re.M | re.S)
        if not section or not re.search(r"^- Result: pending\.", section[1], re.M):
            raise ValueError("committed EXPERIMENTS.md needs this entry with '- Result: pending.'")
        # Avoid silently executing old committed code while an owner edits it.
        if subprocess.check_output(["git", "-C", str(self.root), "status", "--porcelain", "--",
                                    problem, "tools/h100"]):
            raise ValueError("commit problem and tools/h100 changes before marking ready")
        key = f"{problem}/{entry}"
        if self.conn.execute("SELECT 1 FROM jobs WHERE experiment=? OR workspace=?", (key, workspace)).fetchone():
            raise ValueError("experiment/workspace already queued; retries need a fresh entry and workspace")
        run_id = "q-" + uuid.uuid4().hex
        run_dir = self.root / "h100_out" / "queue" / run_id
        run_dir.mkdir(parents=True)
        archive = run_dir / "source.tar"
        with archive.open("wb") as output:
            subprocess.run(["git", "-C", str(self.root), "archive", revision], stdout=output, check=True)
        source = run_dir / "source"
        source.mkdir()
        with tarfile.open(archive) as bundle:
            for member in bundle:
                path = Path(member.name)
                if path.is_absolute() or ".." in path.parts or not (member.isfile() or member.isdir()):
                    raise ValueError(f"unsupported archive member: {member.name}")
                target = source / path
                if member.isdir():
                    target.mkdir(parents=True, exist_ok=True)
                else:
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(bundle.extractfile(member).read())
                    target.chmod(member.mode & 0o777)
        archive.unlink()  # extracted snapshot already contains the exact source
        if not (source / script).is_file():
            raise ValueError("queued script is not committed")
        manifest["script_sha256"] = hashlib.sha256((source / script).read_bytes()).hexdigest()
        manifest["source_sha256"] = tree_digest(source)
        # Record endpoint and identity selection locally; credentials are never copied.
        manifest["transport"] = {
            "OKC_H100": host,
            "OKC_H100_IDENTITY": os.environ.get("OKC_H100_IDENTITY", ""),
        }
        with self.conn:
            self.conn.execute("INSERT INTO jobs VALUES (?, ?, ?, ?, 'ready', ?, ?, ?, ?, NULL, NULL)",
                              (run_id, key, workspace, priority, utcnow(), json.dumps(manifest), revision, str(source)))
        self.record(run_id, "ready", experiment=key, revision=revision)
        return run_id

    @contextlib.contextmanager
    def worker_lock(self):
        with Path(str(self.db) + ".worker.lock").open("a+") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise ValueError("a queue worker is already active") from exc
            try:
                yield
            finally:
                fcntl.flock(lock, fcntl.LOCK_UN)

    def next_job(self):
        with self.conn:
            self.conn.execute("BEGIN IMMEDIATE")
            if self.conn.execute("SELECT 1 FROM jobs WHERE state='running'").fetchone():
                raise ValueError("unresolved running job: inspect remote status, then resolve; never auto-retry")
            row = self.conn.execute("SELECT * FROM jobs WHERE state='ready' ORDER BY priority DESC, added_at LIMIT 1").fetchone()
            if row:
                self.conn.execute("UPDATE jobs SET state='running' WHERE id=?", (row["id"],))
            return dict(row) if row else None

    def execute(self, job):
        manifest = json.loads(job["manifest"])
        source = Path(job["source"])
        if tree_digest(source) != manifest["source_sha256"]:
            raise ValueError("frozen source changed after enqueue")
        env = os.environ.copy()
        env.update(manifest["transport"])
        env.update(OKC_RUN_ID=job["id"], OKC_WS=manifest["workspace"])
        command = ["/bin/sh", str(source / "tools/h100/run.sh"), "--lock", *manifest["argv"]]
        previous, child = {}, None

        def stop(signum, frame):
            if child is not None:
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(child.pid, signal.SIGTERM)
            raise KeyboardInterrupt

        for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
            previous[sig] = signal.signal(sig, stop)
        try:
            with (source.parent / "stdout.log").open("w") as log:
                child = subprocess.Popen(command, cwd=source, env=env, stdout=subprocess.PIPE,
                                         stderr=subprocess.STDOUT, text=True, errors="replace", start_new_session=True)
                for line in child.stdout:
                    log.write(line)
                    log.flush()
                    print(line, end="", flush=True)
                    if line.startswith(PREFIX):
                        try:
                            self.ingest(job["id"], json.loads(line[len(PREFIX):]))
                        except (ValueError, TypeError):
                            self.record(job["id"], "malformed_event", line=line.rstrip())
                return child.wait()
        finally:
            if child is not None:
                child.stdout.close()
                if child.poll() is None:
                    with contextlib.suppress(ProcessLookupError):
                        os.killpg(child.pid, signal.SIGTERM)
                    try:
                        child.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        # Preserve unresolved state; a remote process might still own the lock.
                        pass
            for sig, handler in previous.items():
                signal.signal(sig, handler)

    def work(self, *, watch=False, executor=None):
        failed, idle_announced = False, False
        with self.worker_lock():
            while True:
                job = self.next_job()
                if not job:
                    if not idle_announced:
                        print("Ready queue empty; prepare a decision-changing experiment.", flush=True)
                        idle_announced = True
                    if not watch:
                        return int(failed)
                    time.sleep(2)
                    continue
                idle_announced = False
                self.record(job["id"], "dispatching")
                try:
                    code = (executor or self.execute)(job)
                    if code == 255:
                        raise ValueError("SSH exit 255: remote execution state is unconfirmed")
                except BaseException as exc:
                    # No automatic retry or following dispatch after an ambiguous interruption.
                    self.record(job["id"], "interrupted", error=str(exc), remote_state="unconfirmed")
                    with self.conn:
                        self.conn.execute("UPDATE jobs SET note=? WHERE id=?", (str(exc), job["id"]))
                    raise
                state = "completed" if code == 0 else "failed"
                with self.conn:
                    self.conn.execute("UPDATE jobs SET state=?, returncode=? WHERE id=?", (state, code, job["id"]))
                self.record(job["id"], state, returncode=code)
                failed |= code != 0

    def status(self):
        jobs = [dict(row) for row in self.conn.execute("SELECT id, experiment, workspace, priority, state, added_at, returncode, note FROM jobs ORDER BY added_at")]
        for job in jobs:
            event = self.conn.execute("SELECT received_at, payload FROM events WHERE job_id=? ORDER BY seq DESC LIMIT 1", (job["id"],)).fetchone()
            job["stage"] = json.loads(event["payload"])["stage"] if event else None
            job["stage_since"] = event["received_at"] if event else None
            job["stage_age_seconds"] = ((dt.datetime.now(dt.timezone.utc) - dt.datetime.fromisoformat(event["received_at"])).total_seconds()
                                        if event else None)
            analysis = self.conn.execute("SELECT completed_at FROM analyses WHERE job_id=?", (job["id"],)).fetchone()
            job["analysis_complete"] = bool(analysis and analysis[0])
            phases = self.conn.execute("SELECT received_at, payload FROM events WHERE job_id=? ORDER BY seq", (job["id"],)).fetchall()
            seconds = {}
            for before, after in zip(phases, phases[1:]):
                stage = json.loads(before["payload"])["stage"]
                seconds[stage] = seconds.get(stage, 0) + (dt.datetime.fromisoformat(after["received_at"]) - dt.datetime.fromisoformat(before["received_at"])).total_seconds()
            job["observed_phase_seconds"] = seconds  # receipt times; not GPU utilization
        return jobs

    def summary(self):
        jobs = self.status()
        try:
            with self.worker_lock():
                active = False
        except ValueError:
            active = True
        counts = {state: sum(j["state"] == state for j in jobs)
                  for state in ("ready", "running", "completed", "failed", "interrupted", "cancelled")}
        return {"worker_active": active, "counts": counts, "jobs": jobs}

    def cancel(self, run_id, reason):
        with self.conn:
            changed = self.conn.execute("UPDATE jobs SET state='cancelled', note=? WHERE id=? AND state='ready'", (reason, run_id)).rowcount
        if not changed:
            raise ValueError("cancel only applies to a ready job")
        self.record(run_id, "cancelled", reason=reason)

    def resolve(self, run_id, reason):
        # Operator must first confirm remote lock/process state. Never re-enqueue here.
        with self.worker_lock(), self.conn:
            changed = self.conn.execute("UPDATE jobs SET state='interrupted', note=? WHERE id=? AND state='running'", (reason, run_id)).rowcount
            if not changed:
                raise ValueError("resolve only applies to an unresolved running job")
        self.record(run_id, "resolved_interruption", reason=reason)

    def export(self, run_id, *, reuse=False):
        with Path(str(self.db) + ".export.lock").open("a+") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            return self._export(run_id, reuse=reuse)

    def _export(self, run_id, *, reuse=False):
        row = self.conn.execute("SELECT * FROM jobs WHERE id=?", (run_id,)).fetchone()
        if row is None or row["state"] in {"ready", "running"}:
            raise ValueError("export requires a terminal job")
        manifest = json.loads(row["manifest"])
        target = self.root / manifest["problem"] / "dev/results" / manifest["experiment"]
        destination = target
        if destination.exists():
            if not reuse:
                raise FileExistsError(destination)
            receipt = destination / "run.json"
            if not receipt.is_file() or json.loads(receipt.read_text()).get("id") != run_id:
                raise ValueError("existing export belongs to another job or is incomplete")
            return destination
        # Interrupted exports remain in a job-specific staging folder. Publish only
        # a complete directory, so finish retries never encounter a partial receipt.
        target = destination.with_name(".exporting-" + run_id)
        target.mkdir(parents=True, exist_ok=True)
        evidence = {key: row[key] for key in ("id", "experiment", "revision", "state", "returncode", "note")}
        evidence["manifest"] = {k: v for k, v in manifest.items() if k != "transport"}
        (target / "run.json").write_text(json.dumps(evidence, indent=2, sort_keys=True) + "\n")
        events = self.conn.execute("SELECT received_at, payload FROM events WHERE job_id=? ORDER BY seq", (run_id,)).fetchall()
        (target / "events.jsonl").write_text("".join(json.dumps({"received_at": e["received_at"], **json.loads(e["payload"])}) + "\n" for e in events))
        source = Path(row["source"])
        log = source.parent / "stdout.log"
        if log.exists():
            (target / "stdout.log").write_bytes(log.read_bytes())
        result = source / "h100_out" / manifest["workspace"] / "runs" / run_id / "result.json"
        if result.exists():
            (target / "probe-result.json").write_bytes(result.read_bytes())
        argv = manifest["argv"]
        if argv[1] == "tools/h100/bench.py" and "--json" in argv:
            output = Path(argv[argv.index("--json") + 1])
            if output.is_absolute() or ".." in output.parts or output.parts[:1] != ("h100_out",):
                raise ValueError("benchmark JSON must be relative and below h100_out/")
            result = source / "h100_out" / manifest["workspace"] / Path(*output.parts[1:])
            if result.is_file():
                (target / "benchmark.json").write_bytes(result.read_bytes())
        target.replace(destination)
        return destination

    def wait(self, run_id, timeout=300):
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("positive finite timeout required")
        deadline, previous = time.monotonic() + timeout, None
        while True:
            row = self.conn.execute("SELECT state FROM jobs WHERE id=?", (run_id,)).fetchone()
            if row is None:
                raise ValueError("unknown job")
            state = row["state"]
            if state != previous:
                print(f"{run_id}: {state}", flush=True)
                previous = state
            if state not in {"ready", "running"}:
                return 0  # return code/outcome are evidence for the owner, not architecture decisions
            if time.monotonic() >= deadline:
                return 3  # no cancellation or retry; the owner may wait again
            time.sleep(min(1, max(0, deadline - time.monotonic())))

    def finish(self, run_id, *, analysis, decision):
        if decision not in {"close", "next", "retry", "promote"} or not analysis.strip():
            raise ValueError("a decision and substantive analysis are required")
        # Serialize the analysis/log/commit transaction without blocking GPU execution.
        with Path(str(self.db) + ".analysis.lock").open("a+") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            intent = self.conn.execute("SELECT * FROM analyses WHERE job_id=?", (run_id,)).fetchone()
            if intent and (intent["analysis"] != analysis or intent["decision"] != decision):
                raise ValueError("finish retry requires the same analysis and decision")
            if intent and intent["completed_at"]:
                return
            target = self.export(run_id, reuse=True)
            job = self.conn.execute("SELECT * FROM jobs WHERE id=?", (run_id,)).fetchone()
            manifest = json.loads(job["manifest"])
            log = self.root / manifest["problem"] / "EXPERIMENTS.md"
            text = log.read_text()
            entry = re.search(r"^## " + re.escape(manifest["experiment"]) + r"\b[^\n]*\n(.*?)(?=^## |\Z)", text, re.M | re.S)
            if entry is None:
                raise ValueError("experiment section missing")
            artifact = next((p for p in (target / "probe-result.json", target / "benchmark.json") if p.is_file()), None)
            metrics = json.loads(artifact.read_text()) if artifact else {}
            score = metrics.get("geomean_speedup")
            score_valid = type(score) in (int, float) and math.isfinite(score) and score > 0
            if decision == "promote" and not (job["returncode"] == 0 and (metrics.get("outcome") == "promotion_ready" or (metrics.get("complete") is True and metrics.get("checks_passed") is True and metrics.get("tests_requested") is True and metrics.get("scored_requested") is True and score_valid))):
                raise ValueError("promotion needs explicit full-candidate checks; diagnostic completion is insufficient")
            if not intent:
                if "- Result: pending." not in entry[0] or "- Analysis: pending." not in entry[0]:
                    raise ValueError("matching pending Result and Analysis fields required")
                facts = json_values({k: metrics[k] for k in ("outcome", "conclusion", "complete", "checks_passed", "geomean_speedup") if k in metrics})
                result = f"exit `{job['returncode']}`; facts `{json.dumps(facts, allow_nan=False)}`; decision **{decision}**. Evidence: `{target.relative_to(log.parent)}/`."
                with self.conn:
                    self.conn.execute("INSERT INTO analyses VALUES (?, ?, ?, ?, NULL)", (run_id, decision, analysis, result))
                intent = self.conn.execute("SELECT * FROM analyses WHERE job_id=?", (run_id,)).fetchone()
            section = entry[0].replace("- Result: pending.", "- Result: " + intent["result"]).replace("- Analysis: pending.", "- Analysis: " + analysis)
            if "- Result: " + intent["result"] not in section or "- Analysis: " + analysis not in section:
                raise ValueError("experiment text differs from the stored finish intent")
            temporary = log.with_suffix(".workflow-tmp")
            temporary.write_text(text[:entry.start()] + section + text[entry.end():])
            temporary.replace(log)
            paths = [str(log.relative_to(self.root)), str(target.relative_to(self.root))]
            # A post-commit retry is a no-op; unrelated owner work is never staged.
            status = git(self.root, "status", "--porcelain", "--", *paths)
            if status:
                subprocess.run(["git", "-C", str(self.root), "add", "--", *paths], check=True)
                message = f"{manifest['problem']}: {manifest['experiment']} {decision}\n\n{analysis}\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
                subprocess.run(["git", "-C", str(self.root), "commit", "-m", message, "--", *paths], check=True)
            with self.conn:
                self.conn.execute("UPDATE analyses SET completed_at=? WHERE job_id=?", (utcnow(), run_id))
            self.record(run_id, "analyzed", decision=decision)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    add = sub.add_parser("add")
    add.add_argument("manifest", type=Path)
    work = sub.add_parser("work")
    work.add_argument("--watch", action="store_true", help="stay available until explicitly stopped")
    sub.add_parser("status")
    command = sub.add_parser("wait")
    command.add_argument("id")
    command.add_argument("--timeout", type=float, default=300)
    command = sub.add_parser("finish")
    command.add_argument("id")
    command.add_argument("--analysis", required=True)
    command.add_argument("--decision", choices=["close", "next", "retry", "promote"], required=True)
    for action in ("cancel", "resolve", "export"):
        command = sub.add_parser(action)
        command.add_argument("id")
        if action != "export":
            command.add_argument("--reason", required=True)
    args = parser.parse_args(argv)
    root = Path(__file__).resolve().parents[2]
    queue = ReadyQueue(root)
    try:
        if args.action == "add":
            print(queue.add(json.loads(args.manifest.read_text())))
        elif args.action == "work":
            return queue.work(watch=args.watch)
        elif args.action == "status":
            print(json.dumps(queue.summary(), indent=2))
        elif args.action == "wait":
            return queue.wait(args.id, args.timeout)
        elif args.action == "finish":
            queue.finish(args.id, analysis=args.analysis, decision=args.decision)
        elif args.action == "export":
            print(queue.export(args.id))
        else:
            getattr(queue, args.action)(args.id, args.reason)
    except (ValueError, sqlite3.IntegrityError) as exc:
        parser.exit(2, f"queue: {exc}\n")
    except KeyboardInterrupt:
        parser.exit(130, "queue stopped; inspect remote state and resolve any running entry before resuming\n")
    finally:
        queue.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
