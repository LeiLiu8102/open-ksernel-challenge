"""Small, CPU-only event protocol shared by transport, lock and probe helpers."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import socket
import time

PREFIX = "OKC_EVENT "


def emit(stage: str, *, run_id: str | None = None, source="probe", **details):
    run_id = run_id or os.environ.get("OKC_RUN_ID")
    if not run_id:
        return None
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,95}", run_id):
        raise ValueError("invalid OKC_RUN_ID")
    event = {
        "run_id": run_id,
        "stage": stage,
        "at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "monotonic_ns": time.monotonic_ns(),
        "host": socket.gethostname(),
        "pid": os.getpid(),
        "source": source,
        "details": details,
    }
    print(PREFIX + json.dumps(event, sort_keys=True), flush=True)
    return event


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage")
    parser.add_argument("--run-id")
    args = parser.parse_args()
    emit(args.stage, run_id=args.run_id, source="transport")
