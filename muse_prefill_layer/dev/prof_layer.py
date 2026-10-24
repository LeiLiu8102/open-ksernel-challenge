"""Kernel-time breakdown of one layer call (ours and SGLang's) with torch.profiler.
flock /tmp/okc_gpu.lock python muse_prefill_layer/dev/prof_layer.py 'batch=1,ctx=80000,layer=sliding,q_len=753,page=1,dist=soft'"""
import importlib.util, os, sys
here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, here)
import torch
def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec); sys.modules[name] = m; spec.loader.exec_module(m); return m
def kv(t):
    out = {}
    for it in t.split(","):
        k, v = it.split("=")
        try: v = int(v)
        except ValueError:
            try: v = float(v)
            except ValueError: pass
        out[k] = v
    return out
reference = load(os.path.join(here, "reference.py"), "reference")
sub = load(os.path.join(here, os.environ.get("SUB", "submission.py")), "submission")
base = load(os.path.join(here, "baseline.py"), "baseline")
weights = reference.generate_weights(reference.WEIGHTS_SEED, device="cuda")
case = kv(sys.argv[1]); case.update(reference.case_fields({**case, "seed": 1}, weights))
data = reference.generate_input(**case, seed=1)
print("case", case, "local routes", int((((data["stream"][:1] * 0).sum()) * 0)), flush=True)
for name, mod in (("ours", sub), ("sglang", base)):
    st = mod.prepare(weights)
    for _ in range(3): mod.kernel_fn(data, st)
    torch.cuda.synchronize()
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
        mod.kernel_fn(data, st); torch.cuda.synchronize()
    ev = {}
    for e in prof.events():
        if e.device_type == torch.autograd.DeviceType.CUDA:
            k = e.name[:60]; ev[k] = ev.get(k, 0) + e.device_time_total if hasattr(e, "device_time_total") else ev.get(k, 0) + e.cuda_time_total
    tot = sum(ev.values())
    print(f"== {name}: total kernel time {tot:.0f} us", flush=True)
    for k, v in sorted(ev.items(), key=lambda kv: -kv[1])[:14]:
        print(f"  {v:8.0f}  {k}", flush=True)
    del st; torch.cuda.empty_cache()
