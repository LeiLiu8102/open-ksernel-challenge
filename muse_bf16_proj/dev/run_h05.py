"""H05: correctness + timing of the CUDA GEMV-MMA prototype vs the best Triton plan (H100, under the GPU lock)."""
import fcntl, importlib.util, sys
import torch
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
FLOOR = {"router": 3.46, "unpooler1024": 3.46, "o": 6.02, "qkv_gate": 12.4, "pooler": 21.5}
TRITON = {"router": ("t", 64, 16, 128, 32, 4, 4, 1), "unpooler": ("q", 64, 16, 128, 8, 4, 4, 1),
          "o": ("q", 64, 16, 128, 1, 4, 4, 0), "qkv_gate": ("t", 64, 16, 128, 4, 4, 4, 1),
          "pooler": ("q", 32, 16, 256, 1, 4, 4, 0)}
CFGS = {  # (ntok, R, KW, U, S)
    "pooler": [(8, 2, 4, 8, 1), (8, 1, 4, 8, 1), (8, 1, 8, 8, 1), (8, 2, 4, 8, 2)],
    "o": [(8, 4, 1, 8, 1), (8, 2, 2, 8, 1), (8, 1, 4, 8, 1), (8, 1, 2, 8, 1)],
    "router": [(8, 1, 4, 8, 8), (8, 1, 8, 8, 8), (8, 1, 4, 8, 16), (8, 1, 2, 8, 16)],
    "unpooler": [(8, 1, 4, 8, 2), (8, 1, 8, 8, 1), (8, 1, 4, 8, 4), (8, 2, 4, 8, 2)],
    "qkv_gate": [(8, 1, 8, 8, 1), (8, 1, 4, 8, 1), (8, 1, 4, 8, 2), (8, 1, 8, 8, 2)],
}
ws = torch.zeros(8192 * 32, dtype=torch.float32, device="cuda")
cnt = torch.zeros(4096, dtype=torch.int32, device="cuda")
timer = Timer(30)
m = 8
for layer, cfgs in CFGS.items():
    data = reference.generate_input(m, layer, seed=11)
    x, n = data["x"], data["config"]["n"]
    K = x.shape[1]
    if layer == "router":
        wp, wlo = mg.pack_frag(state["router_hi"]), mg.pack_frag(state["router_lo"])
        out = torch.empty((m, n), dtype=torch.float32, device="cuda")
    else:
        wp, wlo = mg.pack_frag(weights[layer][:n].contiguous()), None
        out = torch.empty((m, n), dtype=torch.bfloat16, device="cuda")
    tri = lambda: sub._project(x, layer, n, state, TRITON[layer])
    floor = FLOOR["unpooler1024" if layer == "unpooler" else layer]
    for cfg in cfgs:
        if not mg.valid(cfg, m, n, K):
            print(f"{layer:9s} {cfg} invalid"); continue
        fn = lambda: mg.launch(x, wp, out, ws, cnt, cfg, wlo)
        fn(); torch.cuda.synchronize()
        ok, msg = reference.check_implementation(data, fn().clone(), weights)
        if not ok:
            print(f"{layer:9s} {cfg} WRONG: {msg}", flush=True); continue
        ours, tr, _ = timer.paired(fn, tri)
        ctas = (n // 16 // cfg[1]) * cfg[4]
        print(f"{layer:9s} {cfg} ctas {ctas:4d}: cuda {ours:6.2f} us | triton {tr:6.2f} | floor {floor:5.2f}", flush=True)
