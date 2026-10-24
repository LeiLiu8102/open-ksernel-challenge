"""H11 feasibility: Triton compressed (no escape fix) vs E08 plan on pooler (H100)."""
import fcntl, importlib.util, sys, warnings
import torch
warnings.filterwarnings("ignore")
sys.path.insert(0, "tools/h100"); sys.path.insert(0, "muse_bf16_proj"); sys.path.insert(0, "muse_bf16_proj/dev")
from bench import Timer, LOCK_PATH
import reference, tri_comp as tc
spec = importlib.util.spec_from_file_location("submission", "muse_bf16_proj/dev/versions/e08.py")
sub = importlib.util.module_from_spec(spec); spec.loader.exec_module(sub)
sub.TUNE = False
from gpu_lock import gpu_lock
_GPU_LOCK_CONTEXT = gpu_lock("bf16 " + __file__)
_GPU_LOCK_CONTEXT.__enter__()  # strong global reference holds the lock until exit
weights = reference.generate_weights(reference.WEIGHTS_SEED)
state = sub.prepare(weights)
timer = Timer(30)
layer = sys.argv[1] if len(sys.argv) > 1 else "pooler"
W = weights[layer]
n = W.shape[0]
for bn, bk, warps, stages in [(32, 256, 4, 4), (64, 128, 4, 4), (64, 256, 4, 3), (32, 128, 4, 6)]:
    A, B, C, base, nesc = tc.compress_tiles(W, bn, bk)
    asm = tc.decode_asm(base)
    for m in (8, 16, 32):
        data = reference.generate_input(m, layer, seed=3)
        x = data["x"]
        out = torch.empty((m, n), dtype=torch.bfloat16, device="cuda")
        try:
            tc.run(x, (A, B, C), out, bn, bk, warps, stages, asm); torch.cuda.synchronize()
        except Exception as e:
            print(f"bn{bn} bk{bk} m{m}: ERROR {str(e)[:300]}", flush=True); break
        ref = (x.float() @ W.float().T)
        err = float((out.float() - ref).norm() / ref.norm())
        plan = sub.PLANS.get((layer, n, sub._bucket(m)))
        base_fn = (lambda: sub._project(x, layer, n, state, plan)) if plan else (lambda: sub._cublas(x, layer, n, state))
        ours, b, _ = timer.paired(lambda: tc.run(x, (A, B, C), out, bn, bk, warps, stages, asm), base_fn)
        print(f"bn{bn} bk{bk} w{warps} s{stages} m{m:2d}: rel err {err:.2e} | triton-comp {ours:6.2f} us | E08 {b:6.2f} ({nesc} escapes ignored)", flush=True)
