#!/usr/bin/env python3
"""Serialize one local caller across an H100 workspace's full run lifecycle."""

from __future__ import annotations

import fcntl
import hashlib
import os
import signal
import stat
import subprocess
import sys
import tempfile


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


def _canonical_host(host: str) -> str:
    """Resolve SSH aliases to the endpoint fields that select a remote home."""
    try:
        result = subprocess.run(
            ["ssh", "-G", host],
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError as exc:
        raise RuntimeError(f"cannot inspect SSH endpoint {host!r}: {exc}") from exc
    if result.returncode:
        detail = result.stderr.strip() or result.stdout.strip()
        raise RuntimeError(f"ssh -G {host!r} failed: {detail}")
    settings = {}
    for line in result.stdout.splitlines():
        key, separator, value = line.partition(" ")
        if separator and key in {"user", "hostname", "port"} and key not in settings:
            settings[key] = value.strip()
    missing = {"user", "hostname", "port"} - settings.keys()
    if missing:
        raise RuntimeError(f"ssh -G {host!r} omitted: {', '.join(sorted(missing))}")
    return f"{settings['user']}@{settings['hostname'].casefold()}:{settings['port']}"


def _lock_path(host: str, workspace: str) -> str:
    endpoint = _canonical_host(host)
    key = hashlib.sha256(f"{endpoint}\0{workspace}".encode()).hexdigest()[:20]
    return os.path.join(tempfile.gettempdir(), f"okc-h100-workspace-{key}.lock")


def _validate_lock_file(lock_fd: int, lock_path: str) -> None:
    """Require the opened lock and its name to identify one private regular file."""
    try:
        fd_stat = os.fstat(lock_fd)
        path_stat = os.stat(lock_path, follow_symlinks=False)
    except OSError as exc:
        raise RuntimeError(f"cannot validate workspace lock {lock_path!r}: {exc}") from exc

    for label, file_stat in (("descriptor", fd_stat), ("path", path_stat)):
        if not stat.S_ISREG(file_stat.st_mode):
            raise RuntimeError(
                f"workspace lock {label} is not a regular file: {lock_path}"
            )
        if file_stat.st_nlink != 1:
            raise RuntimeError(
                f"workspace lock {label} has {file_stat.st_nlink} links: {lock_path}"
            )
    if (fd_stat.st_dev, fd_stat.st_ino) != (path_stat.st_dev, path_stat.st_ino):
        raise RuntimeError(
            f"workspace lock path changed while opening it: {lock_path}"
        )
    expected_uid = os.geteuid()
    for label, file_stat in (("descriptor", fd_stat), ("path", path_stat)):
        if file_stat.st_uid != expected_uid:
            raise RuntimeError(
                f"workspace lock {label} is owned by uid {file_stat.st_uid}, "
                f"expected {expected_uid}: {lock_path}"
            )
        if stat.S_IMODE(file_stat.st_mode) & (stat.S_IRWXG | stat.S_IRWXO):
            raise RuntimeError(
                f"workspace lock {label} is accessible by group/other "
                f"(mode {stat.S_IMODE(file_stat.st_mode):04o}): {lock_path}"
            )


def _has_inherited_lock(host: str, workspace: str) -> bool:
    """Accept the recursion bypass only for the real inherited lock descriptor."""
    try:
        lock_fd = int(os.environ["OKC_WORKSPACE_LOCK_FD"])
        _validate_lock_file(lock_fd, _lock_path(host, workspace))
    except (KeyError, ValueError, RuntimeError):
        return False

    try:
        # The inherited descriptor shares the already-locked open-file
        # description. A stale or unrelated descriptor cannot pass while a
        # real caller owns the workspace lock.
        fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except (BlockingIOError, OSError):
        return False
    return True


def main() -> int:
    try:
        if len(sys.argv) == 4 and sys.argv[1] == "--verify-child":
            return 0 if _has_inherited_lock(sys.argv[2], sys.argv[3]) else 1

        if len(sys.argv) < 5:
            print(
                f"usage: {sys.argv[0]} HOST WORKSPACE RUN_SH COMMAND [ARG ...]",
                file=sys.stderr,
            )
            return 2

        host, workspace, run_sh, command = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:]
        lock_path = _lock_path(host, workspace)
        env = os.environ.copy()

        flags = (os.O_RDWR | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0)
                 | getattr(os, "O_NONBLOCK", 0))
        try:
            lock_fd = os.open(lock_path, flags, 0o600)
        except OSError as exc:
            raise RuntimeError(
                f"cannot open workspace lock {lock_path!r}: {exc}"
            ) from exc
        try:
            _validate_lock_file(lock_fd, lock_path)
        except BaseException:
            os.close(lock_fd)
            raise
        with os.fdopen(lock_fd, "r+") as lock_file:
            fcntl.flock(lock_file, fcntl.LOCK_EX)
            # Recheck after waiting: a same-user process may have renamed the
            # path while this process was blocked on the old inode.
            _validate_lock_file(lock_file.fileno(), lock_path)
            env["OKC_WORKSPACE_LOCK_FD"] = str(lock_file.fileno())
            return _run_child([run_sh, *command], env, lock_file.fileno())
    except RuntimeError as exc:
        print(exc, file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
