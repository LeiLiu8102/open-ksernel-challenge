"""Dev driver for the H100: build the submission state with fixed plans and run one case (for ncu)."""
import importlib.util, os, sys, time
import torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import reference
spec = importlib.util.spec_from_file_location("sub", os.environ.get("SUB", "muse_moe_w4a16/submission.py"))
sub = importlib.util.module_from_spec(spec); spec.loader.exec_module(sub)
sub.TUNE = False
bs = int(os.environ.get("BS", "16"))
weights = reference.generate_weights(reference.WEIGHTS_SEED)
state = sub.prepare(weights)
state["pdl"] = False
plan = eval(os.environ.get("PLAN", "None"))
data = reference.generate_input(bs, "ep8", seed=1234)
for _ in range(3):
    out = sub._run_mine(data, state, plan)
torch.cuda.synchronize()
ok, msg = reference.check_implementation(data, out, weights)
print("check", ok, msg, flush=True)
