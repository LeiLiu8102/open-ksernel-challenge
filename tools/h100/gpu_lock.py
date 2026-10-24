"""The shared H100's GPU lock, for every script that runs anything on the GPU.

    from gpu_lock import gpu_lock      # with tools/h100 on sys.path
    with gpu_lock():
        ...                             # compile, check, time

All users of the box serialize on /tmp/okc_gpu.lock, so one problem's kernels never run during
another's timed replays. If OKC_GPU_LOCKED=1 (set by `run.sh --lock`), the caller already holds the
lock and this is a no-op. While waiting, it reports who holds the lock every 30 s.
"""

import contextlib
import fcntl
import os
import stat
import sys
import time

LOCK_PATH = "/tmp/okc_gpu.lock"
OWNER_PATH = "/tmp/okc_gpu.owner"


def _validate_named_file(fd, path, purpose):
    """Require an opened descriptor and its name to be one private regular file."""
    try:
        fd_stat = os.fstat(fd)
        path_stat = os.stat(path, follow_symlinks=False)
    except OSError as exc:
        raise RuntimeError(f"cannot validate {purpose} {path!r}: {exc}") from exc
    for label, file_stat in (("descriptor", fd_stat), ("path", path_stat)):
        if not stat.S_ISREG(file_stat.st_mode):
            raise RuntimeError(f"{purpose} {label} is not a regular file: {path}")
        if file_stat.st_nlink != 1:
            raise RuntimeError(
                f"{purpose} {label} has {file_stat.st_nlink} links: {path}"
            )
    if (fd_stat.st_dev, fd_stat.st_ino) != (path_stat.st_dev, path_stat.st_ino):
        raise RuntimeError(f"{purpose} path changed while opening it: {path}")
    expected_uid = os.geteuid()
    for label, file_stat in (("descriptor", fd_stat), ("path", path_stat)):
        if file_stat.st_uid != expected_uid:
            raise RuntimeError(
                f"{purpose} {label} is owned by uid {file_stat.st_uid}, "
                f"expected {expected_uid}: {path}"
            )
        if stat.S_IMODE(file_stat.st_mode) & (stat.S_IRWXG | stat.S_IRWXO):
            raise RuntimeError(
                f"{purpose} {label} is accessible by group/other "
                f"(mode {stat.S_IMODE(file_stat.st_mode):04o}): {path}"
            )


def _read_owner_checked(path=None):
    """Read a bounded owner label, rejecting unsafe objects instead of masking them."""
    path = OWNER_PATH if path is None else path
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    try:
        fd = os.open(path, flags)
    except FileNotFoundError:
        return None
    except OSError as exc:
        raise RuntimeError(f"cannot open GPU owner file {path!r}: {exc}") from exc
    try:
        _validate_named_file(fd, path, "GPU owner file")
        with os.fdopen(fd, "r", encoding="utf-8") as owner_file:
            fd = -1
            owner = owner_file.read(4097)
            if len(owner) > 4096:
                raise RuntimeError(f"GPU owner file is too large: {path}")
            _validate_named_file(owner_file.fileno(), path, "GPU owner file")
            return owner.strip() or "?"
    except UnicodeError as exc:
        raise RuntimeError(f"GPU owner file is not valid UTF-8: {path}") from exc
    finally:
        if fd >= 0:
            os.close(fd)


def _read_owner():
    try:
        return _read_owner_checked() or "?"
    except (OSError, RuntimeError, UnicodeError):
        return "?"


def _open_owner_for_write():
    """Open a stale/new owner file without truncating an unsafe existing object."""
    common = os.O_WRONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    try:
        fd = os.open(OWNER_PATH, common | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError:
        fd = os.open(OWNER_PATH, common)
    try:
        _validate_named_file(fd, OWNER_PATH, "GPU owner file")
        os.ftruncate(fd, 0)
        return os.fdopen(fd, "w", encoding="utf-8")
    except BaseException:
        os.close(fd)
        raise


def probe_gpu_lock(lock_path=None, owner_path=None):
    """Return one nonblocking status line, failing closed on unsafe lock metadata."""
    lock_path = LOCK_PATH if lock_path is None else lock_path
    owner_path = OWNER_PATH if owner_path is None else owner_path
    flags = (os.O_RDWR | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0)
             | getattr(os, "O_NONBLOCK", 0))
    try:
        lock_fd = os.open(lock_path, flags, 0o600)
    except OSError as exc:
        raise RuntimeError(f"cannot open GPU lock {lock_path!r}: {exc}") from exc
    try:
        _validate_named_file(lock_fd, lock_path, "GPU lock")
    except BaseException:
        os.close(lock_fd)
        raise
    with os.fdopen(lock_fd, "r+") as lock_file:
        try:
            fcntl.flock(lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
            held = False
        except BlockingIOError:
            held = True
        except OSError as exc:
            raise RuntimeError(f"cannot probe GPU lock {lock_path!r}: {exc}") from exc

        # Recheck around the diagnostic read so a same-user pathname swap
        # cannot make a lock on an old inode look free.
        _validate_named_file(lock_file.fileno(), lock_path, "GPU lock")
        owner = _read_owner_checked(owner_path)
        _validate_named_file(lock_file.fileno(), lock_path, "GPU lock")
        if not held:
            fcntl.flock(lock_file, fcntl.LOCK_UN)

    if held:
        return f"GPU lock: held by {owner or 'unknown'}"
    return f"GPU lock: free (last owner: {owner or 'none'})"


@contextlib.contextmanager
def gpu_lock(label=None, *, force=False):
    if not force and os.environ.get("OKC_GPU_LOCKED") == "1":
        yield None
        return
    flags = (os.O_RDWR | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0)
             | getattr(os, "O_NONBLOCK", 0))
    lock_fd = os.open(LOCK_PATH, flags, 0o600)
    try:
        _validate_named_file(lock_fd, LOCK_PATH, "GPU lock")
    except BaseException:
        os.close(lock_fd)
        raise
    with os.fdopen(lock_fd, "r+") as lock_file:
        t0, last = time.time(), 0.0
        while True:
            try:
                fcntl.flock(lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.time() - last > 30:
                    owner = _read_owner()
                    print(f"waiting for the GPU lock ({time.time() - t0:.0f}s), held by: {owner}", flush=True)
                    last = time.time()
                time.sleep(0.5)
        # Recheck after waiting: a same-user process may have replaced the
        # pathname while this process was blocked on the old inode.
        _validate_named_file(lock_file.fileno(), LOCK_PATH, "GPU lock")
        if time.time() - t0 > 1:
            print(f"waited {time.time() - t0:.0f}s for the GPU lock", flush=True)
        owner = f"{label or os.environ.get('OKC_WS', '?')} pid {os.getpid()} since {time.strftime('%H:%M:%S')}"
        with _open_owner_for_write() as owner_file:
            owner_file.write(owner)
        try:
            # Yield the live file so a wrapper can pass the lock descriptor into
            # its child. That keeps the flock held even if the wrapper is killed.
            yield lock_file
        finally:
            # Clear only our own label while the flock is still held. A SIGKILL can
            # leave a stale diagnostic file, but can never make us erase the next
            # owner's label.
            try:
                still_ours = _read_owner() == owner
                if still_ours:
                    os.unlink(OWNER_PATH)
            except OSError:
                pass
            fcntl.flock(lock_file, fcntl.LOCK_UN)


def _main(argv=None):
    argv = list(argv if argv is not None else sys.argv[1:])
    if argv and argv[0] == "--status" and len(argv) in (1, 3):
        paths = argv[1:] or [LOCK_PATH, OWNER_PATH]
        try:
            print(probe_gpu_lock(*paths))
            return 0
        except RuntimeError as exc:
            print(f"GPU lock: probe failed: {exc}", file=sys.stderr)
            return 2
    print(f"usage: {sys.argv[0]} --status [LOCK_PATH OWNER_PATH]", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(_main())
