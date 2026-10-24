#!/bin/sh
# Run a command on the rented H100 inside this workspace's own copy of the repo.
#
#   OKC_WS=bf16 tools/h100/run.sh python tools/h100/bench.py muse_bf16_proj --scored
#   OKC_WS=bf16 tools/h100/run.sh --lock python muse_bf16_proj/dev/my_probe.py
#
# OKC_WS names the workspace (one per problem/agent; default "main"). Each workspace is a separate
# remote directory ~/okc-ws/$OKC_WS, mirrored from this checkout with --delete on every call, so
# workspaces never see each other's in-progress files and stale files never linger.
# --lock runs the command under the shared GPU lock (/tmp/okc_gpu.lock) and sets OKC_GPU_LOCKED=1, so
# scripts using tools/h100/gpu_lock.py (bench.py does) don't try to take it again. Use it for any
# command that runs on the GPU and doesn't lock by itself.
# The node is preemptible: write result files under h100_out/ (repo-relative); they are copied back
# to h100_out/$OKC_WS/ here after every command (git-ignored). Record results in EXPERIMENTS.md.
host="${OKC_H100:-lei1liu@89.169.112.153}"
ws="${OKC_WS:-main}"
repo="$(cd "$(dirname "$0")/../.." && pwd)"
lock=""
if [ "$1" = "--lock" ]; then
    lock="flock /tmp/okc_gpu.lock env OKC_GPU_LOCKED=1"
    shift
fi
remote="okc-ws/$ws"
ssh -o BatchMode=yes -o LogLevel=ERROR "$host" "mkdir -p ~/$remote/h100_out" || exit 1
rsync -az --delete --exclude .git --exclude profiles --exclude __pycache__ --exclude h100_out \
    -e "ssh -o LogLevel=ERROR" "$repo/" "$host:$remote/" || exit 1
ssh -o BatchMode=yes -o LogLevel=ERROR "$host" "cd ~/$remote && . ~/okc-venv/bin/activate && $lock $*"
status=$?
mkdir -p "$repo/h100_out/$ws"
rsync -az -e "ssh -o LogLevel=ERROR" "$host:$remote/h100_out/" "$repo/h100_out/$ws/" 2>/dev/null
exit $status
