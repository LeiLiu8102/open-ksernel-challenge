"""Run a prefill submission's prepare() on the GPU (its BENCH harness prints the results).
flock /tmp/okc_gpu.lock python muse_prefill_layer/dev/run_prepare.py [submission file]"""
import importlib.util, os, sys, time
here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, here)
import torch
def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec); sys.modules[name] = m; spec.loader.exec_module(m); return m
reference = load(os.path.join(here, "reference.py"), "reference")
sub = load(sys.argv[1] if len(sys.argv) > 1 else os.path.join(here, "submission.py"), "submission")
for kv in sys.argv[2:]:
    k, v = kv.split("=", 1); setattr(sub, k, eval(v))
weights = reference.generate_weights(reference.WEIGHTS_SEED, device="cuda")
t0 = time.time()
state = sub.prepare(weights)
torch.cuda.synchronize()
print(f"prepare {time.time() - t0:.1f}s plan {state.get('moe_plan')}", flush=True)
