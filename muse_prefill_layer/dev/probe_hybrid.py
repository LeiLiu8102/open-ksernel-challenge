"""H13: is a per-expert hybrid (DG for big experts, CUDA for small) worth building?
Times DG on only the experts with >= tau routes, and CUDA on only the others (other routes are
remapped to another GPU's experts), on real routing. flock ... python probe_hybrid.py 753,3012,16384"""
import importlib.util, os, sys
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
         3012: dict(batch=4, ctx=80000, layer="sliding", q_len=753, page=1, dist="soft"),
         16384: dict(batch=1, ctx=32768, layer="sliding", q_len=16384, page=1, dist="soft")}
spec = (6, 2, 8, 1)
for T in [int(t) for t in sys.argv[1].split(",")]:
    case = dict(CASES[T]); case.update(reference.case_fields({**case, "seed": 1}, weights))
    data = reference.generate_input(**case, seed=1)
    ids = reference.ref_front(data, weights)["biased"].topk(8, dim=-1).indices.to(torch.int32)
    ls = int(case["local_start"]); start = data["local_start"]; del data
    lid = (ids - ls) % 256
    cnt = torch.bincount(lid[lid < 32].long(), minlength=32)
    x = torch.randn((T, 4096), device=dev).to(torch.bfloat16)
    tw = torch.full((T, 8), 0.125, device=dev)
    other = (ls + 32 + torch.arange(8, device=dev, dtype=torch.int32)[None, :]) % 256
    cu_all = sub._bench_us(lambda: sub._experts_cu(x, tw, ids, start, state, spec, spec), flush)
    dg_all = sub._bench_us(lambda: sub._experts_dg(x, tw, ids, start, state), flush)
    print(f"T={T} R={int(cnt.sum())} counts {sorted(cnt.tolist(), reverse=True)[:12]} | cu all {cu_all:.0f} dg all {dg_all:.0f}", flush=True)
    for tau in (64, 128, 256, 512):
        big = (lid < 32) & (cnt[lid.clamp(max=31).long()] >= tau)
        small = (lid < 32) & ~big
        ids_big = torch.where(small, other, ids)
        ids_small = torch.where(big, other, ids)
        dg = sub._bench_us(lambda: sub._experts_dg(x, tw, ids_big, start, state), flush)
        cu = sub._bench_us(lambda: sub._experts_cu(x, tw, ids_small, start, state, spec, spec), flush)
        print(f"  tau={tau}: big experts {int((cnt >= tau).sum())} ({int(big.sum())} routes) dg {dg:.0f} | small cu {cu:.0f} | sum {dg + cu:.0f}", flush=True)
