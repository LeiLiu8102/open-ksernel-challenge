"""H16: CUDA spec per GEMM on real routing. flock ... python sweep_cu.py 753"""
import importlib.util, os, sys, itertools
here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, here)
import torch
def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec); sys.modules[name] = m; spec.loader.exec_module(m); return m
reference = load(os.path.join(here, "reference.py"), "reference")
sub = load(os.path.join(here, "submission.py"), "submission")
weights = reference.generate_weights(reference.WEIGHTS_SEED, device="cuda")
state = sub.prepare(weights); dev = "cuda"
flush = torch.empty(512 << 20, dtype=torch.uint8, device=dev)
CASES = {753: dict(batch=1, ctx=80000, layer="sliding", q_len=753, page=1, dist="soft"),
         3012: dict(batch=4, ctx=80000, layer="sliding", q_len=753, page=1, dist="soft")}
specs = [(6, 2, 8, 1), (4, 2, 8, 1), (4, 2, 4, 2), (4, 1, 8, 2), (6, 1, 8, 1), (8, 1, 16, 1)]
for T in [int(t) for t in sys.argv[1].split(",")]:
    case = dict(CASES[T]); case.update(reference.case_fields({**case, "seed": 1}, weights))
    data = reference.generate_input(**case, seed=1)
    ids = reference.ref_front(data, weights)["biased"].topk(8, dim=-1).indices.to(torch.int32)
    start = data["local_start"]; del data
    x = torch.randn((T, 4096), device=dev).to(torch.bfloat16)
    tw = torch.full((T, 8), 0.125, device=dev)
    if T == 3012:  # the hybrid's CUDA half: experts below tau = 512
        lid = (ids - start) % 256; cnt = torch.bincount(lid[lid < 32].long(), minlength=32)
        big = (lid < 32) & (cnt[lid.clamp(max=31).long()] >= 512)
        ids = torch.where(big, (start + 32 + torch.arange(8, device=dev, dtype=torch.int32)[None, :]) % 256, ids)
    res = []
    for s1, s2 in itertools.product(specs, specs):
        us = sub._bench_us(lambda: sub._experts_cu(x, tw, ids, start, state, s1, s2), flush)
        res.append((us, s1, s2))
    res.sort()
    print(f"T={T}: " + " | ".join(f"{s1}/{s2}={us:.0f}" for us, s1, s2 in res[:6]), flush=True)
    print(f"  diagonal: " + " ".join(f"{s1}={us:.0f}" for us, s1, s2 in res if s1 == s2), flush=True)
