"""H06: rolling prefetch x cluster reduction, CUDA GEMV-MMA vs best Triton plan (H100, M=8, under the GPU lock)."""
import fcntl, importlib.util, sys, warnings
import torch
warnings.filterwarnings("ignore")
sys.path.insert(0, "tools/h100"); sys.path.insert(0, "muse_bf16_proj"); sys.path.insert(0, "muse_bf16_proj/dev")
from bench import Timer, LOCK_PATH
import reference, mma_gemv as mg
spec = importlib.util.spec_from_file_location("submission", "muse_bf16_proj/submission.py")
sub = importlib.util.module_from_spec(spec); spec.loader.exec_module(sub)
sub.TUNE = False
from gpu_lock import gpu_lock
_GPU_LOCK_CONTEXT = gpu_lock("bf16 " + __file__)
_GPU_LOCK_CONTEXT.__enter__()  # strong global reference holds the lock until exit
weights = reference.generate_weights(reference.WEIGHTS_SEED)
state = sub.prepare(weights)
TRITON = {"router": ("t", 64, 16, 128, 32, 4, 4, 1), "unpooler": ("q", 64, 16, 128, 8, 4, 4, 1),
          "o": ("q", 64, 16, 128, 1, 4, 4, 0), "qkv_gate": ("t", 64, 16, 128, 4, 4, 4, 1),
          "pooler": ("q", 32, 16, 256, 1, 4, 4, 0)}
RUNS = [  # (layer, cfg (ntok,R,KW,U,S), [(roll, cluster), ...])
    ("pooler", (8, 1, 4, 8, 1), [(0, 0), (1, 0)]), ("pooler", (8, 1, 4, 16, 1), [(1, 0)]),
    ("pooler", (8, 2, 4, 16, 1), [(1, 0)]), ("pooler", (8, 1, 8, 16, 1), [(1, 0)]),
    ("o", (8, 1, 2, 8, 1), [(0, 0), (1, 0)]), ("o", (8, 1, 2, 16, 1), [(1, 0)]), ("o", (8, 2, 2, 16, 1), [(1, 0)]),
    ("qkv_gate", (8, 1, 8, 8, 1), [(0, 0), (1, 0)]), ("qkv_gate", (8, 1, 8, 16, 1), [(1, 0)]),
    ("qkv_gate", (8, 1, 4, 8, 2), [(0, 0), (1, 0), (0, 1), (1, 1)]),
    ("router", (8, 1, 4, 8, 8), [(0, 0), (1, 0), (0, 1), (1, 1)]),
    ("router", (8, 1, 2, 8, 8), [(1, 1)]), ("router", (8, 1, 8, 8, 8), [(1, 1)]),
    ("unpooler", (8, 1, 4, 8, 4), [(0, 0), (1, 0), (0, 1), (1, 1)]),
    ("unpooler", (8, 1, 4, 8, 8), [(1, 1)]), ("unpooler", (8, 1, 2, 8, 4), [(1, 1)]),
]
ws = torch.zeros(8192 * 32, dtype=torch.float32, device="cuda")
cnt = torch.zeros(4096, dtype=torch.int32, device="cuda")
timer = Timer(30)
m = 8
cache = {}
for layer, cfg, variants in RUNS:
    data = reference.generate_input(m, layer, seed=11)
    x, n = data["x"], data["config"]["n"]
    if layer not in cache:
        if layer == "router":
            cache[layer] = (mg.pack_frag(state["router_hi"]), mg.pack_frag(state["router_lo"]), torch.float32)
        else:
            cache[layer] = (mg.pack_frag(weights[layer][:n].contiguous()), None, torch.bfloat16)
    wp, wlo, odt = cache[layer]
    out = torch.empty((m, n), dtype=odt, device="cuda")
    tri = lambda: sub._project(x, layer, n, state, TRITON[layer])
    if not mg.valid(cfg, m, n, x.shape[1]):
        print(layer, cfg, "invalid"); continue
    for roll, clus in variants:
        fn = lambda: mg.launch(x, wp, out, ws, cnt, cfg, wlo, roll=roll, cluster=clus)
        try:
            fn(); torch.cuda.synchronize()
        except Exception as e:
            print(f"{layer:9s} {cfg} roll{roll} cluster{clus}: ERROR {str(e)[:150]}", flush=True); continue
        ok, msg = reference.check_implementation(data, fn().clone(), weights)
        if not ok:
            print(f"{layer:9s} {cfg} roll{roll} cluster{clus}: WRONG {msg}", flush=True); continue
        ours, tr, _ = timer.paired(fn, tri)
        print(f"{layer:9s} {cfg} roll{roll} cluster{clus}: cuda {ours:6.2f} us | triton {tr:6.2f}", flush=True)
