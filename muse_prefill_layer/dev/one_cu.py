"""Run the CUDA expert path once on real routing (for ncu). python one_cu.py T 'spec1' 'spec2'"""
import importlib.util, os, sys
here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, here)
import torch
def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec); sys.modules[name] = m; spec.loader.exec_module(m); return m
reference = load(os.path.join(here, "reference.py"), "reference")
sub = load(os.path.join(here, "submission.py"), "submission")
T = int(sys.argv[1]); s1 = eval(sys.argv[2]); s2 = eval(sys.argv[3])
weights = reference.generate_weights(reference.WEIGHTS_SEED, device="cuda")
state = sub.prepare(weights)
case = {753: dict(batch=1, ctx=80000, layer="sliding", q_len=753, page=1, dist="soft"),
        3012: dict(batch=4, ctx=80000, layer="sliding", q_len=753, page=1, dist="soft")}[T]
case.update(reference.case_fields({**case, "seed": 1}, weights))
data = reference.generate_input(**case, seed=1)
ids = reference.ref_front(data, weights)["biased"].topk(8, dim=-1).indices.to(torch.int32)
start = data["local_start"]
x = torch.randn((T, 4096), device="cuda").to(torch.bfloat16)
tw = torch.full((T, 8), 0.125, device="cuda")
for _ in range(3):
    sub._experts_cu(x, tw, ids, start, state, s1, s2)
torch.cuda.synchronize(); print("done")
