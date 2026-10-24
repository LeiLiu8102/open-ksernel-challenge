"""H13: RW row blocks per warp (k-permuted compressed CUDA kernel) vs the E08 plan, M = 8/16/32 (H100)."""
import fcntl, importlib.util, sys, warnings
import torch
warnings.filterwarnings("ignore")
sys.path.insert(0, "tools/h100"); sys.path.insert(0, "muse_bf16_proj"); sys.path.insert(0, "muse_bf16_proj/dev")
from bench import Timer, LOCK_PATH
import reference, mma_gemv as mg
spec = importlib.util.spec_from_file_location("submission", "muse_bf16_proj/dev/versions/e08.py")
sub = importlib.util.module_from_spec(spec); spec.loader.exec_module(sub)
sub.TUNE = False
only = sys.argv[1:]  # optional layer filter
from gpu_lock import gpu_lock
_GPU_LOCK_CONTEXT = gpu_lock("bf16 " + __file__)
_GPU_LOCK_CONTEXT.__enter__()  # strong global reference holds the lock until exit
weights = reference.generate_weights(reference.WEIGHTS_SEED)
state = sub.prepare(weights)
# (R, RW, KW, U, S, cluster)
CFGS = {
    "pooler": [(1, 1, 8, 4, 1, 0), (1, 2, 8, 4, 1, 0), (1, 2, 4, 4, 2, 1), (1, 4, 8, 2, 1, 0), (1, 4, 4, 4, 2, 1), (1, 4, 4, 2, 4, 1)],
    "qkv_gate": [(1, 1, 4, 4, 2, 1), (1, 2, 4, 4, 2, 1), (1, 2, 4, 4, 4, 1), (1, 4, 4, 4, 4, 1), (1, 4, 8, 2, 2, 1)],
    "unpooler": [(2, 1, 4, 4, 1, 0), (1, 2, 8, 4, 1, 0), (2, 2, 4, 4, 1, 0), (1, 4, 8, 2, 1, 0), (1, 4, 4, 4, 2, 1)],
    "unpooler_slice": [(1, 1, 8, 4, 1, 0), (1, 2, 4, 4, 2, 1), (1, 2, 8, 2, 2, 1), (1, 4, 4, 4, 4, 1)],
    "o": [(1, 1, 4, 2, 1, 0), (1, 2, 4, 2, 1, 0), (2, 2, 2, 2, 1, 0), (1, 4, 2, 2, 1, 0), (1, 4, 4, 1, 1, 0)],
    "router": [(1, 1, 4, 4, 8, 1), (1, 2, 4, 4, 8, 1), (1, 1, 8, 2, 8, 1), (1, 2, 4, 2, 8, 1)],
}
ws = torch.zeros(8192 * 32, dtype=torch.float32, device="cuda")
cnt = torch.zeros(4096, dtype=torch.int32, device="cuda")
timer = Timer(24)
packs = {}
def pack(name, w, comp):
    if (name, comp) not in packs:
        packs[(name, comp)] = mg.Packed(w.contiguous(), comp)
    return packs[(name, comp)]
for m in (8, 16, 32):
    ntok = max(8, m)
    for key, cfgs in CFGS.items():
        layer = "unpooler" if key.startswith("unpooler") else key
        if only and layer not in only:
            continue
        if (key == "unpooler_slice") != (m <= 8) and layer == "unpooler":
            continue
        data = reference.generate_input(m, layer, seed=11)
        x, n = data["x"], data["config"]["n"]
        plan = sub.PLANS.get((layer, n, sub._bucket(m)))
        base = (lambda: sub._project(x, layer, n, state, plan)) if plan else (lambda: sub._cublas(x, layer, n, state))
        odt = torch.float32 if layer == "router" else torch.bfloat16
        out = torch.empty((m, n), dtype=odt, device="cuda")
        for R_, RW, KW, U, S, clus in cfgs:
            cfg = (ntok, R_, RW, KW, U, S)
            line = f"{layer:9s} n={n:4d} m={m:2d} R{R_} RW{RW} KW{KW} U{U} S{S} cl{clus}:"
            if not mg.valid(cfg, m, n, x.shape[1]):
                print(line, "invalid"); continue
            for comp in ((False, True) if layer == "router" else (True,)):
                if layer == "router":
                    hi, lo = pack("router_hi", state["router_hi"], comp), pack("router_lo", state["router_lo"], comp)
                else:
                    hi, lo = pack(f"{layer}{n}", weights[layer][:n], comp), None
                fn = lambda: mg.launch(x, hi, out, ws, cnt, cfg, lo, cluster=bool(clus))
                try:
                    fn(); torch.cuda.synchronize()
                except Exception as e:
                    line += f" ERROR {str(e)[:100]}"; continue
                ok, msg = reference.check_implementation(data, fn().clone(), weights)
                if not ok:
                    line += f" WRONG {msg[:80]}"; continue
                ours, b, _ = timer.paired(fn, base)
                line += f" {'comp' if comp else 'raw'} {ours:6.2f}"
            print(line + f" | E08 {b:6.2f}", flush=True)
