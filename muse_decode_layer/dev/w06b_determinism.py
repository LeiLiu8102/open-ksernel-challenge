"""W06b (H141 with the WGS-covered verify shapes b16 q8 added, order: b16 q8 full/sliding, b32 q8 full/sliding, b1 sliding). H141: run-to-run determinism of kernel_fn on scored-like cases (the judge re-checks every repetition: routing may not move
by more than 0.05 in biased score). Same input, N repetitions on the same state (graph-free, like the judge's recheck),
compare the outputs bitwise and by routing."""
import importlib.util
import sys
import torch

sys.path.insert(0, "muse_decode_layer")


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


f = sys.argv[1]
ref = load("muse_decode_layer/reference.py", "reference")
sub = load(f, "submission")
w = ref.generate_weights(ref.WEIGHTS_SEED)
state = sub.prepare(w)
cases = [dict(batch=16, ctx=80000, layer="full", page=1, q_len=8, spread="agentic", dist="soft"),
         dict(batch=32, ctx=80000, layer="full", page=1, q_len=8, spread="agentic", dist="soft"),
         dict(batch=16, ctx=80000, layer="sliding", page=1, q_len=8, spread="agentic", dist="soft"),
         dict(batch=32, ctx=80000, layer="sliding", page=1, q_len=8, spread="agentic", dist="soft"),
         dict(batch=1, ctx=80000, layer="sliding", page=1, dist="soft")]
for case in cases:
    case = dict(case)
    case.update(ref.case_fields({**case, "seed": 1}, w))
    outs = []
    for rep in range(12):
        data = ref.generate_input(**case, seed=1)
        out = sub.kernel_fn(data, state)
        torch.cuda.synchronize()
        outs.append([o.clone() for o in out] if isinstance(out, (tuple, list)) else [out.clone()])
    diffs = []
    for k in range(len(outs[0])):
        base = outs[0][k].float()
        d = max(float((o[k].float() - base).abs().max()) for o in outs[1:])
        neq = max(int((o[k] != outs[0][k]).sum()) for o in outs[1:])
        diffs.append(f"max|d| {d:.3e} ({neq} elems differ)")
    print(f"{case['layer']} b{case['batch']} q{case.get('q_len', 1)}: " + " ; ".join(diffs), flush=True)
