"""Dev tool (H100): registers, spills, shared memory and MMA kind of compiled kernel variants.

    tools/h100/run.sh flock /tmp/okc_gpu.lock python muse_attention_decode/kinfo.py SHAPE "kind:(plan)" ...
"""

import os
import re
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import tune_h100 as T  # noqa: E402


def main():
    ref = T._load(os.path.join(HERE, "reference.py"), "reference")
    sub = T._load(os.path.join(HERE, "submission.py"), "submission")
    data = ref.generate_input(**T.SHAPES[sys.argv[1]], seed=11)
    for text in sys.argv[2:]:
        kind, plan = text.split(":", 1)
        plan = eval(plan)
        sub._run(data, (kind, plan))
        torch.cuda.synchronize()
        if True:
            if True:
                ck = sub._STATE["k"]
                ttgir = ck.asm.get("ttgir", "")
                mma = sorted(set(re.findall(r"(warp_group_dot|nvidia_mma<\{versionMajor = \d)", ttgir)))
                ptx = ck.asm.get("ptx", "")
                print(f"{text}: regs {ck.n_regs} spills {ck.n_spills} smem {ck.metadata.shared} "
                      f"mma {mma} wgmma {ptx.count('wgmma.mma_async')} mma.sync {ptx.count('mma.sync')} "
                      f"ex2 {ptx.count('ex2.approx')} cvt.e4m3 {len(re.findall('cvt[.a-z0-9]*e4m3', ptx))} "
                      f"cp.async {ptx.count('cp.async')}", flush=True)


if __name__ == "__main__":
    main()
