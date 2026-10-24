"""H100 probe: v4 fused configs and the DG path vs Marlin at the scored token counts.
flock /tmp/okc_gpu.lock python muse_prefill_layer/dev/probe_moe.py [T,...] [cfgs-file-expr]"""
import importlib.util, os, sys, time
here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, here)
import torch
def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec); sys.modules[name] = m; spec.loader.exec_module(m); return m
reference = load(os.path.join(here, "reference.py"), "reference")
sub = load(os.path.join(here, os.environ.get("SUB", "submission.py")), "submission")
sub.BENCH = False
Ts = [int(t) for t in (sys.argv[1] if len(sys.argv) > 1 else "753,3012,16384").split(",")]
G1 = eval(os.environ.get("G1", "[]")); G2 = eval(os.environ.get("G2", "[]"))
DG = os.environ.get("DG", "1") == "1"
weights = reference.generate_weights(reference.WEIGHTS_SEED, device="cuda")
state = sub.prepare(weights)
dev = "cuda"; tb = state["tbank"]
flush = torch.empty(512 << 20, dtype=torch.uint8, device=dev)
gen = torch.Generator(device=dev).manual_seed(7)
pop = torch.randn((256,), generator=gen, device=dev) * 0.8; pop[:32] += 0.7
zero = torch.zeros((1,), dtype=torch.int32, device=dev)
for T in Ts:
    lid = (torch.randn((T, 256), generator=gen, device=dev) + pop).topk(8, dim=-1).indices.to(torch.int32)
    tw = torch.rand((T, 8), generator=gen, device=dev) + 0.1; tw = tw / tw.sum(-1, keepdim=True)
    x = torch.randn((T, 4096), generator=gen, device=dev).to(torch.bfloat16)
    order, off, slot = sub._route_prep(lid, tb); R = int(off[32]); sel = order[:R].long()
    marlin_us = sub._bench_us(lambda: sub._experts(x, tw, lid, state), flush)
    out_m = sub._experts(x, tw, lid, state)
    toks = torch.arange(0, T, max(1, T // 12), device=dev)[:12]
    ref = sub._ref_tokens(x, lid, tw, weights, state["post_expert_w"], toks)
    print(f"T={T} R={R} marlin {marlin_us:.0f}us err {sub._rel(out_m[toks], ref):.2e}", flush=True)
    for bs in eval(os.environ.get("BS", "[]")):
        us = sub._bench_us(lambda: sub._experts(x, tw, lid, state, bs), flush)
        print(f"  marlin bs={bs}: {us:.0f}us", flush=True)
    ri = torch.empty((T * 8, 4096), dtype=torch.bfloat16, device=dev); ry = torch.empty_like(ri)
    sub._moe_gemm(x, tb, "w13", order, off, ri, sub.V1_REF); sub._moe_gemm(ri, tb, "w2", order, off, ry, sub.V1_REF)
    ri, ry = ri[:R].clone(), ry[sel].clone()
    inter = torch.empty((T * 8, 4096), dtype=torch.bfloat16, device=dev); inter[:R] = ri; y = torch.empty_like(inter)
    fl = 2.0 * R * 4096 * 8192
    for which, cands in (("w13", G1), ("w2", G2)):
        for cfg in cands:
            a, out = (x, inter) if which == "w13" else (inter, y)
            try:
                k = sub._moe_gemm(a, tb, which, order, off, out, cfg); torch.cuda.synchronize()
                err = sub._rel(out[:R] if which == "w13" else out[sel], ri if which == "w13" else ry)
                us = sub._bench_us(lambda: sub._moe_gemm(a, tb, which, order, off, out, cfg), flush)
                print(f"  {which} {cfg}: {us:.0f}us {(fl if which == 'w13' else fl / 2) / us / 1e6:.0f}TF err {err:.0e} {sub._kinfo(k)}", flush=True)
            except Exception as exc:
                msg = str(exc).strip().splitlines(); print(f"  {which} {cfg}: FAIL {type(exc).__name__} {(msg[-1] if msg else '')[:200]}", flush=True)
        if which == "w13": inter[:R] = ri
    if DG:
        try:
            out_d = sub._experts_dg(x, tw, lid, zero, state); torch.cuda.synchronize()
            us = sub._bench_us(lambda: sub._experts_dg(x, tw, lid, zero, state), flush)
            print(f"  DG {us:.0f}us err {sub._rel(out_d[toks], ref):.2e} vs-marlin {sub._rel(out_d, out_m):.2e}", flush=True)
        except Exception as exc:
            msg = str(exc).strip().splitlines(); print(f"  DG FAIL {type(exc).__name__} {(msg[-1] if msg else '')[:300]}", flush=True)
    del inter, y, ri, ry
