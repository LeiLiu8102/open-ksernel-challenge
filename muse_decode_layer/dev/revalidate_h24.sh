#!/bin/sh
set -eu

python tools/h100/bench.py muse_decode_layer --tests --scored
python tools/h100/bench.py muse_decode_layer --file submission.py --baseline dev/versions/submission_h19.py --scored
