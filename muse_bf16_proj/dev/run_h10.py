"""H10: compressed CUDA kernel with x staged in shared memory (ldmatrix) at M = 8/16/32 vs the E08 plan (H100)."""
import fcntl, importlib.util, sys, warnings
import torch
warnings.filterwarnings("ignore")
sys.path.insert(0, "tools/h100"); sys.path.insert(0, "muse_bf16_proj"); sys.path.insert(0, "muse_bf16_proj/dev")
from bench import Timer, LOCK_PATH
import reference, mma_gemv as mg
spec = importlib.util.spec_from_file_location("submission", "muse_bf16_proj/dev/versions/e08.py")
sub = importlib.util.module_from_spec(spec); spec.loader.exec_module(sub)
sub.TUNE = False
from gpu_lock import gpu_lock
_GPU_LOCK_CONTEXT = gpu_lock("bf16 " + __file__)
_GPU_LOCK_CONTEXT.__enter__()  # strong global reference holds the lock until exit
weights = reference.generate_weights(reference.WEIGHTS_SEED)
state = sub.prepare(weights)
# (layer, m, (ntok, R, KW, U, S), cluster)
RUNS = [
    ("pooler", 8, (8, 1, 8, 8, 1), 0), ("pooler", 8, (8, 2, 4, 8, 2), 1),
    ("pooler", 16, (16, 4, 2, 8, 4), 1), ("pooler", 16, (16, 2, 4, 8, 4), 1), ("pooler", 16, (16, 4, 4, 16, 4), 1),
    ("pooler", 32, (32, 4, 2, 8, 8), 1), ("pooler", 32, (32, 4, 2, 16, 8), 1), ("pooler", 32, (32, 2, 4, 8, 8), 1),
    ("qkv_gate", 16, (16, 2, 4, 8, 4), 1), ("qkv_gate", 16, (16, 4, 2, 8, 4), 1),
    ("qkv_gate", 32, (32, 4, 2, 8, 8), 1), ("qkv_gate", 32, (32, 2, 4, 8, 8), 1),
    ("unpooler", 16, (16, 4, 2, 8, 2), 1), ("unpooler", 16, (16, 2, 4, 8, 2), 1),
    ("unpooler", 32, (32, 4, 2, 8, 4), 1), ("unpooler", 32, (32, 2, 4, 8, 4), 1),
    ("o", 16, (16, 2, 2, 8, 1), 0), ("o", 16, (16, 4, 1, 8, 1), 0),
    ("o", 32, (32, 2, 2, 8, 1), 0), ("o", 32, (32, 4, 1, 8, 1), 0),
]
ws = torch.zeros(8192 * 32, dtype=torch.float32, device="cuda")
cnt = torch.zeros(4096, dtype=torch.int32, device="cuda")
timer = Timer(30)
packs = {}
for layer, m, cfg, clus in RUNS:
    data = reference.generate_input(m, layer, seed=11)
    x, n = data["x"], data["config"]["n"]
    if (layer, n) not in packs:
        packs[(layer, n)] = mg.Packed(weights[layer][:n].contiguous(), True)
    hi = packs[(layer, n)]
    plan = sub.PLANS.get((layer, n, sub._bucket(m)))
    base = (lambda: sub._project(x, layer, n, state, plan)) if plan else (lambda: sub._cublas(x, layer, n, state))
    label = f"{layer:9s} m={m:2d} {cfg} cl{clus}"
    if not mg.valid(cfg, m, n, x.shape[1], xsmem=True):
        print(label, "invalid"); continue
    out = torch.empty((m, n), dtype=torch.bfloat16, device="cuda")
    fn = lambda: mg.launch(x, hi, out, ws, cnt, cfg, cluster=bool(clus), xsmem=True)
    try:
        fn(); torch.cuda.synchronize()
    except Exception as e:
        print(label, "ERROR", str(e)[:150], flush=True); continue
    ok, msg = reference.check_implementation(data, fn().clone(), weights)
    if not ok:
        print(label, "WRONG", msg[:120], flush=True); continue
    ours, b, _ = timer.paired(fn, base)
    print(f"{label}: comp+xsmem {ours:6.2f} us | E08 {'plan' if plan else 'cublas'} {b:6.2f}", flush=True)
