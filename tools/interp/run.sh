#!/bin/sh
# Run tools/interp/run_check.py in the okc-interp image with the repo mounted at /work.
# Build once: docker build -t okc-interp tools/interp
# Example: tools/interp/run.sh muse_bf16_proj --case 'm=1,layer=qkv_gate' --case 'm=8,layer=router'
set -e
repo="$(cd "$(dirname "$0")/../.." && pwd)"
exec docker run --rm -v "$repo:/work" -w /work okc-interp python tools/interp/run_check.py "$@"
