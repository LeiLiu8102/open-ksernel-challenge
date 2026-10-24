"""H08: CUDA W4A16 (family B, larger token chunks) vs Marlin at 753 / 3012 tokens.
flock /tmp/okc_gpu.lock python muse_prefill_layer/dev/probe_cu.py 753,3012"""
import importlib.util, os, sys, time
here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, here)
import torch
def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec); sys.modules[name] = m; spec.loader.exec_module(m); return m
reference = load(os.path.join(here, "reference.py"), "reference")
sub = load(os.path.join(here, "submission.py"), "submission")
sub.BENCH = False
weights = reference.generate_weights(reference.WEIGHTS_SEED, device="cuda")
state = sub.prepare(weights)
t0 = time.time(); state["cu"] = sub._cu_prepare(weights); print(f"cu prepare {time.time()-t0:.1f}s ok={state['cu'] is not None}", flush=True)
if state["cu"] is not None:
    k = state["cu"]["k"]; print("compile", round(k.compile_s, 1), {n: (f.num_regs, f.local_size_bytes) for n, f in k.fn.items() if n.startswith("gb")}, flush=True)
dev = "cuda"; flush = torch.empty(512 << 20, dtype=torch.uint8, device=dev)
gen = torch.Generator(device=dev).manual_seed(7)
pop = torch.randn((256,), generator=gen, device=dev) * 0.8; pop[:32] += 0.7
specs = eval(os.environ.get("SPECS", "[(4,1,2),(4,2,2),(6,1,1),(8,1,1),(8,2,1)]"))
CASES = {753: [dict(batch=1, ctx=80000, layer="sliding", q_len=753, page=1, dist="soft")],
         3012: [dict(batch=4, ctx=80000, layer="sliding", q_len=753, page=1, dist="soft", spread="agentic")],
         16384: [dict(batch=1, ctx=32768, layer="sliding", q_len=16384, page=1, dist="soft")]}
REAL = os.environ.get("REAL", "1") == "1"
def real_routing(case):
    case = dict(case); case.update(reference.case_fields({**case, "seed": 1}, weights))
    data = reference.generate_input(**case, seed=1)
    fr = reference.ref_front(data, weights)
    ids = fr["biased"].topk(8, dim=-1).indices.to(torch.int32)
    del data, fr; torch.cuda.empty_cache()
    return ids, int(case["local_start"])
for T in [int(t) for t in sys.argv[1].split(",")]:
    for ls in ((None,) if REAL else (0, 96)):
        if REAL:
            ids, ls = real_routing(CASES[T][0])
        else:
            ids = ((torch.randn((T, 256), generator=gen, device=dev) + pop).topk(8, dim=-1).indices + ls) % 256
            ids = ids.to(torch.int32)
        start = torch.tensor([ls], dtype=torch.int32, device=dev)
        lid = ((ids - start) % 256).to(torch.int32)
        tw = torch.rand((T, 8), generator=gen, device=dev) + 0.1; tw = tw / tw.sum(-1, keepdim=True)
        x = torch.randn((T, 4096), generator=gen, device=dev).to(torch.bfloat16)
        out_m = sub._experts(x, tw, lid, state)
        toks = torch.arange(0, T, max(1, T // 12), device=dev)[:12]
        ref = sub._ref_tokens(x, lid, tw, weights, state["post_expert_w"], toks)
        mus = sub._bench_us(lambda: sub._experts(x, tw, lid, state), flush)
        cnts = torch.bincount(lid[lid < 32].long(), minlength=32)
        print(f"T={T} local_start={ls} R={int((lid < 32).sum())} per-expert {sorted(cnts.tolist(), reverse=True)} marlin {mus:.0f}us err {sub._rel(out_m[toks], ref):.2e}", flush=True)
        if state["cu"] is None:
            continue
        for name, fn in (("fused-v4", lambda: sub._experts_triton(x, tw, ids, start, state, *sub.MOE_ROUTE[1][1:])),
                         ("dg", lambda: sub._experts_dg(x, tw, ids, start, state)),
                         ("hyb128", lambda: sub._experts_hybrid(x, tw, ids, start, state, (6, 2, 8, 1), 128)),
                         ("hyb256", lambda: sub._experts_hybrid(x, tw, ids, start, state, (6, 2, 8, 1), 256)),
                         ("hyb512", lambda: sub._experts_hybrid(x, tw, ids, start, state, (6, 2, 8, 1), 512)),
                         ("hyb_none", lambda: sub._experts_hybrid(x, tw, ids, start, state, (6, 2, 8, 1), 1 << 20)),
                         ("hyb_all", lambda: sub._experts_hybrid(x, tw, ids, start, state, (6, 2, 8, 1), 1))):
            if name not in os.environ.get("OTHERS", "fused-v4,dg"):
                continue
            out = fn(); torch.cuda.synchronize()
            us = sub._bench_us(fn, flush)
            print(f"  {name}: {us:.0f}us err {sub._rel(out[toks], ref):.2e}", flush=True)
        for s1 in specs:
            try:
                out = sub._experts_cu(x, tw, ids, start, state, s1, s1); torch.cuda.synchronize()
                us = sub._bench_us(lambda: sub._experts_cu(x, tw, ids, start, state, s1, s1), flush)
                print(f"  cu {s1}: {us:.0f}us err {sub._rel(out[toks], ref):.2e} vs-marlin {sub._rel(out, out_m):.2e}", flush=True)
            except Exception as exc:
                print(f"  cu {s1}: FAIL {type(exc).__name__} {str(exc)[:200]}", flush=True)
