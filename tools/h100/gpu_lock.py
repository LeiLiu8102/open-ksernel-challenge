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
import time

LOCK_PATH = "/tmp/okc_gpu.lock"
OWNER_PATH = "/tmp/okc_gpu.owner"


@contextlib.contextmanager
def gpu_lock(label=None):
    if os.environ.get("OKC_GPU_LOCKED") == "1":
        yield
        return
    f = open(LOCK_PATH, "w")
    t0, last = time.time(), 0.0
    while True:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            break
        except BlockingIOError:
            if time.time() - last > 30:
                owner = open(OWNER_PATH).read().strip() if os.path.exists(OWNER_PATH) else "?"
                print(f"waiting for the GPU lock ({time.time() - t0:.0f}s), held by: {owner}", flush=True)
                last = time.time()
            time.sleep(0.5)
    if time.time() - t0 > 1:
        print(f"waited {time.time() - t0:.0f}s for the GPU lock", flush=True)
    with open(OWNER_PATH, "w") as o:
        o.write(f"{label or os.environ.get('OKC_WS', '?')} pid {os.getpid()} since {time.strftime('%H:%M:%S')}")
    try:
        yield
    finally:
        fcntl.flock(f, fcntl.LOCK_UN)
        f.close()
