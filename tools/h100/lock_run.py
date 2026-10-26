#!/usr/bin/env python3
"""Run one command under the shared H100 GPU lock.

This is the implementation behind ``run.sh --lock``.  Keeping the lock in a
small parent process makes the owner label accurate and lets nested users of
``gpu_lock()`` see ``OKC_GPU_LOCKED=1`` without trying to lock recursively.
"""

from __future__ import annotations

import os
import signal
import subprocess
import sys

from gpu_lock import gpu_lock


def _run_child(command, env, lock_fd) -> int:
    watched = (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)
    previous = {}
    pending = []
    child = None

    def forward(signum, _frame):
        if child is None:
            pending.append(signum)
            return
        try:
            os.killpg(child.pid, signum)
        except ProcessLookupError:
            pass

    # Install handlers before spawning. A signal delivered inside Popen is
    # queued and forwarded as soon as the child's process group exists.
    for signum in watched:
        previous[signum] = signal.signal(signum, forward)
    try:
        child = subprocess.Popen(
            command,
            env=env,
            start_new_session=True,
            pass_fds=(lock_fd,),
        )
    except FileNotFoundError:
        print(f"command not found: {command[0]}", file=sys.stderr)
        for signum, handler in previous.items():
            signal.signal(signum, handler)
        return 127
    except PermissionError:
        print(f"command is not executable: {command[0]}", file=sys.stderr)
        for signum, handler in previous.items():
            signal.signal(signum, handler)
        return 126
    except BaseException:
        for signum, handler in previous.items():
            signal.signal(signum, handler)
        raise

    for signum in pending:
        try:
            os.killpg(child.pid, signum)
        except ProcessLookupError:
            pass
    try:
        returncode = child.wait()
    finally:
        for signum, handler in previous.items():
            signal.signal(signum, handler)
    return 128 + (-returncode) if returncode < 0 else returncode


def main() -> int:
    if len(sys.argv) < 3:
        print(f"usage: {sys.argv[0]} LABEL COMMAND [ARG ...]", file=sys.stderr)
        return 2

    label, command = sys.argv[1], sys.argv[2:]
    env = os.environ.copy()
    env["OKC_GPU_LOCKED"] = "1"
    # Opt-in phase telemetry; the real flock remains the execution boundary.
    def stage(name, **details):
        if os.environ.get("OKC_RUN_ID"):
            from probe_events import emit
            emit(name, source="gpu_lock", **details)

    # Never trust a marker inherited by this outer wrapper. Only the child we
    # launch after acquiring the real flock receives OKC_GPU_LOCKED=1.
    stage("waiting_gpu")
    with gpu_lock(label, force=True) as lock_file:
        stage("acquired")
        result = _run_child(command, env, lock_file.fileno())
    stage("released", returncode=result)
    return result


if __name__ == "__main__":
    sys.exit(main())
