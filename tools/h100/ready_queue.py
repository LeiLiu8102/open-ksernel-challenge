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
        if (not isinstance(argv, list) or len(argv) < 2 or argv[0] != "python"
                or not all(isinstance(x, str) and "\0" not in x for x in argv)):
            raise ValueError("argv must be ['python', 'relative/script.py', ...], with no shell")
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
        if not (source / script).is_file():
            raise ValueError("queued script is not committed")
        manifest["script_sha256"] = hashlib.sha256((source / script).read_bytes()).hexdigest()
        manifest["source_sha256"] = tree_digest(source)
        # Record endpoint and identity selection locally; credentials are never copied.
        manifest["transport"] = {
            "OKC_H100": os.environ.get("OKC_H100", "lei1liu@195.242.10.14"),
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
        failed = False
        with self.worker_lock():
            while True:
                job = self.next_job()
                if not job:
                    if not watch:
                        return int(failed)
                    time.sleep(2)
                    continue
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

    def export(self, run_id):
        row = self.conn.execute("SELECT * FROM jobs WHERE id=?", (run_id,)).fetchone()
        if row is None or row["state"] in {"ready", "running"}:
            raise ValueError("export requires a terminal job")
        manifest = json.loads(row["manifest"])
        target = self.root / manifest["problem"] / "dev/results" / manifest["experiment"]
        target.mkdir(parents=True, exist_ok=False)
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
        return target


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    add = sub.add_parser("add")
    add.add_argument("manifest", type=Path)
    work = sub.add_parser("work")
    work.add_argument("--watch", action="store_true", help="stay available until explicitly stopped")
    sub.add_parser("status")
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
