"""Dev tool: run one plan on one scored shape a few times (eager), for ncu.

    ncu --kernel-name regex:_slide_kernel --launch-skip 2 --launch-count 1 python dev/ncu_run.py dec32s "slide:(256,8,1)"
"""
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import tune_h100 as T  # noqa: E402

ref = T._load(os.path.join(HERE, "reference.py"), "reference")
sub = T._load(os.path.join(HERE, "submission.py"), "submission")
data = ref.generate_input(**T.SHAPES[sys.argv[1]], seed=11)
kind, plan = sys.argv[2].split(":", 1)
flush = torch.ones(64 << 20, dtype=torch.int32, device="cuda")
for _ in range(4):
    flush.sum()
    sub._run(data, (kind, eval(plan)))
torch.cuda.synchronize()
print("ok")
