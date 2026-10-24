#!/bin/sh
set -eu

python tools/h100/bench.py muse_decode_layer \
  --file dev/versions/submission_h25_bf16_b1.py --tests --no-time

python tools/h100/bench.py muse_decode_layer \
  --file dev/versions/submission_h25_bf16_b1.py \
  --baseline dev/versions/submission_h23_attn_h08.py \
  --reps 40 \
  --case 'batch=1,ctx=80000,layer=sliding,page=1,dist=soft,q_len=1,spread=fixed' \
  --case 'batch=1,ctx=80000,layer=full,page=1,dist=soft,q_len=1,spread=fixed' \
  --case 'batch=1,ctx=80000,layer=sliding,page=1,dist=soft,q_len=8,spread=fixed' \
  --case 'batch=1,ctx=80000,layer=full,page=1,dist=soft,q_len=8,spread=fixed' \
  --case 'batch=16,ctx=80000,layer=sliding,page=1,dist=soft,q_len=1,spread=agentic' \
  --case 'batch=16,ctx=80000,layer=full,page=1,dist=soft,q_len=1,spread=agentic'
