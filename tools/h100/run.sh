#!/bin/sh
# Sync the repo to the rented H100 and run a command there in the okc venv, from the repo root.
#   tools/h100/run.sh python tools/h100/bench.py muse_bf16_proj --scored
#   tools/h100/run.sh python my_probe.py          # any script inside the repo
# The GPU is shared: bench.py takes a file lock; take it yourself (flock /tmp/okc_gpu.lock ...)
# for ad-hoc timing scripts.
# The node is preemptible: anything a command writes on it may vanish. Write result files to
# h100_out/ (relative to the repo root); it is copied back here after every command (git-ignored).
host="${OKC_H100:-lei1liu@89.169.112.153}"
repo="$(cd "$(dirname "$0")/../.." && pwd)"
rsync -az --exclude .git --exclude profiles --exclude __pycache__ --exclude h100_out "$repo/" "$host:okc/" || exit 1
ssh -o BatchMode=yes -o LogLevel=ERROR "$host" "mkdir -p ~/okc/h100_out && cd ~/okc && . ~/okc-venv/bin/activate && $*"
status=$?
mkdir -p "$repo/h100_out"
rsync -az "$host:okc/h100_out/" "$repo/h100_out/" 2>/dev/null
exit $status
