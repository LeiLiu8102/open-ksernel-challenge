"""H09: prefetched escapes; compressed vs uncompressed CUDA GEMV-MMA vs Triton (H100, M given, under the GPU lock)."""
import fcntl, importlib.util, sys, warnings
import torch
warnings.filterwarnings("ignore")
sys.path.insert(0, "tools/h100"); sys.path.insert(0, "muse_bf16_proj"); sys.path.insert(0, "muse_bf16_proj/dev")
from bench import Timer, LOCK_PATH
import reference, mma_gemv as mg
spec = importlib.util.spec_from_file_location("submission", "muse_bf16_proj/submission.py")
sub = importlib.util.module_from_spec(spec); spec.loader.exec_module(sub)
sub.TUNE = False
m = int(sys.argv[1]) if len(sys.argv) > 1 else 8
from gpu_lock import gpu_lock
_GPU_LOCK_CONTEXT = gpu_lock("bf16 " + __file__)
_GPU_LOCK_CONTEXT.__enter__()  # strong global reference holds the lock until exit
weights = reference.generate_weights(reference.WEIGHTS_SEED)
state = sub.prepare(weights)
def triton_plan(layer, n, m):
    return sub.PLANS.get((layer, n, sub._bucket(m)))
ntok = max(8, 1 << (m - 1).bit_length())
RUNS = [("pooler", [(1, 8, 8, 1, False), (1, 4, 8, 2, True)]),
        ("o", [(1, 4, 4, 1, False), (1, 2, 8, 1, False)]),
        ("qkv_gate", [(1, 8, 8, 1, False), (1, 4, 8, 2, True)]),
        ("router", [(1, 4, 8, 8, False), (1, 4, 8, 8, True)]),
        ("unpooler", [(1, 4, 8, 4, True), (1, 4, 8, 4, False), (1, 8, 8, 1, False)])]
if m > 8:  # full unpooler instead of the slice
    RUNS[-1] = ("unpooler", [(1, 8, 8, 1, False), (1, 4, 8, 2, True), (2, 4, 8, 1, False)])
ws = torch.zeros(8192 * 32, dtype=torch.float32, device="cuda")
cnt = torch.zeros(4096, dtype=torch.int32, device="cuda")
timer = Timer(30)
for layer, cfgs in RUNS:
    data = reference.generate_input(m, layer, seed=11)
    x, n = data["x"], data["config"]["n"]
    if layer == "router":
        packs = {c: (mg.Packed(state["router_hi"], c), mg.Packed(state["router_lo"], c)) for c in (False, True)}
        odt = torch.float32
    else:
        packs = {c: (mg.Packed(weights[layer][:n].contiguous(), c), None) for c in (False, True)}
        odt = torch.bfloat16
    hc = packs[True][0]
    print(f"{layer}: compressed {hc.nbytes / 1e6:.1f} MB vs {packs[False][0].nbytes / 1e6:.1f} MB, base {hc.base}, "
          f"escapes {hc.n_escapes}" + (f" + lo {packs[True][1].n_escapes} (base {packs[True][1].base})" if packs[True][1] else ""), flush=True)
    out = torch.empty((m, n), dtype=odt, device="cuda")
    plan = triton_plan(layer, n, m)
    tri = (lambda: sub._project(x, layer, n, state, plan)) if plan else (lambda: sub._cublas(x, layer, n, state))
    for R_, KW, U, S, clus in cfgs:
        cfg = (ntok, R_, KW, U, S)
        if not mg.valid(cfg, m, n, x.shape[1]):
            print("  invalid", cfg); continue
        line = f"  {cfg} cluster{int(clus)}:"
        for comp in (False, True):
            hi, lo = packs[comp]
            fn = lambda: mg.launch(x, hi, out, ws, cnt, cfg, lo, cluster=clus)
            try:
                fn(); torch.cuda.synchronize()
            except Exception as e:
                line += f" comp{int(comp)} ERROR {str(e)[:120]}"; continue
            ok, msg = reference.check_implementation(data, fn().clone(), weights)
            if not ok:
                line += f" comp{int(comp)} WRONG {msg[:100]}"; continue
            ours, tr, _ = timer.paired(fn, tri)
            line += f" {'comp' if comp else 'raw '} {ours:6.2f}"
        print(line + f" | {'triton' if plan else 'cublas'} {tr:6.2f}", flush=True)
