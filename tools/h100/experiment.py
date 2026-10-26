#!/usr/bin/env python3
"""Execution receipt for flow.py; invoke ONLY through run.sh --lock."""
import argparse
import json
import os
from pathlib import Path
import re
from lock_run import _run_child
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_id")
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if os.environ.get("OKC_GPU_LOCKED") != "1":
        parser.error("invoke through tools/h100/run.sh --lock")
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", args.run_id) or args.run_id in (".", ".."):
        parser.error("invalid run id")
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command:
        parser.error("command required")
    folder = Path("h100_out/workflow") / args.run_id
    folder.mkdir(parents=True, exist_ok=False)
    receipt = {"run_id": args.run_id, "command": command, "acquired_at": time.time()}
    print("WORKFLOW_EVENT " + json.dumps({"event": "acquired", **receipt}), flush=True)
    start = time.monotonic()
    code = 125
    try:
        code = _run_child(command, os.environ.copy(), int(os.environ["OKC_GPU_LOCK_FD"]))
        return code
    finally:
        receipt.update(returncode=code, released_at=time.time(), locked_seconds=time.monotonic() - start)
        target = folder / "execution.json"
        temp = target.with_suffix(".tmp")
        temp.write_text(json.dumps(receipt, indent=2) + "\n")
        temp.replace(target)
        print("WORKFLOW_EVENT " + json.dumps({"event": "released", **receipt}), flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
