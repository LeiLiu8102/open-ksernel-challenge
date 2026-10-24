"""H12: k-permuted compressed CUDA kernel vs non-permuted vs E08 plan at M = 8/16/32 (H100)."""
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
CFGS = {  # (R, KW, U, S, cluster); U counts k-block pairs for kperm, k-blocks otherwise
    "pooler": [(1, 8, 4, 1, 0), (1, 8, 8, 1, 0), (1, 4, 4, 2, 1), (2, 4, 4, 1, 0)],
    "qkv_gate": [(1, 8, 4, 1, 0), (1, 4, 4, 2, 1), (1, 4, 8, 2, 1)],
    "unpooler": [(1, 8, 4, 1, 0), (2, 4, 4, 1, 0), (1, 4, 4, 2, 1)],
    "o": [(1, 4, 2, 1, 0), (1, 2, 4, 1, 0), (2, 2, 4, 1, 0)],
}
ws = torch.zeros(8192 * 32, dtype=torch.float32, device="cuda")
cnt = torch.zeros(4096, dtype=torch.int32, device="cuda")
timer = Timer(24)
packs = {}
for m in (8, 16, 32):
    ntok = max(8, m)
    for layer, cfgs in CFGS.items():
        data = reference.generate_input(m, layer, seed=11)
        x, n = data["x"], data["config"]["n"]
        for kp in (False, True):
            if (layer, n, kp) not in packs:
                packs[(layer, n, kp)] = mg.Packed(weights[layer][:n].contiguous(), True, kperm=kp)
        plan = sub.PLANS.get((layer, n, sub._bucket(m)))
        base = (lambda: sub._project(x, layer, n, state, plan)) if plan else (lambda: sub._cublas(x, layer, n, state))
        out = torch.empty((m, n), dtype=torch.bfloat16, device="cuda")
        for R_, KW, U, S, clus in cfgs:
            cfg = (ntok, R_, KW, U, S)
            line = f"{layer:9s} m={m:2d} {cfg} cl{clus}:"
            for kp, uu in ((False, 2 * U), (True, U)):
                c2 = (ntok, R_, KW, uu, S)
                if not mg.valid(c2, m, n, x.shape[1], kperm=kp):
                    line += f" {'perm' if kp else 'flat'} invalid"; continue
                fn = lambda: mg.launch(x, packs[(layer, n, kp)], out, ws, cnt, c2, cluster=bool(clus))
                try:
                    fn(); torch.cuda.synchronize()
                except Exception as e:
                    line += f" ERROR {str(e)[:100]}"; continue
                ok, msg = reference.check_implementation(data, fn().clone(), weights)
                if not ok:
                    line += f" {'perm' if kp else 'flat'} WRONG {msg[:80]}"; continue
                ours, b, _ = timer.paired(fn, base)
                line += f" {'perm' if kp else 'flat'} {ours:6.2f}"
            print(line + f" | E08 {b:6.2f}", flush=True)
