"""H14: same-run paired sweep of the H12/H13 k-permuted CUDA kernel vs exact E09 fallbacks."""
import importlib.util
import json
import os
import sys
import warnings

import torch

warnings.filterwarnings("ignore")
sys.path.insert(0, "tools/h100")
sys.path.insert(0, "muse_bf16_proj")
sys.path.insert(0, "muse_bf16_proj/dev")

from bench import Timer
from gpu_lock import gpu_lock
import mma_gemv as mg
import reference


_GPU_LOCK_CONTEXT = gpu_lock("bf16 " + __file__)
_GPU_LOCK_CONTEXT.__enter__()  # strong global reference holds the lock until exit

spec = importlib.util.spec_from_file_location("e09", "muse_bf16_proj/dev/versions/e09.py")
e09 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(e09)
e09.TUNE = False

# (R, RW, KW, U, S, cluster).  These cover the H12/H13 winners plus their nearest
# useful changes in x reuse, split K, and prefetch depth.  RW=4 and M=32 are excluded:
# H13 already showed register spill and losses there.
CFGS = {
    "pooler_small": [
        (1, 1, 8, 4, 1, 0),
        (1, 1, 8, 2, 1, 0),
        (1, 1, 4, 4, 2, 1),
        (1, 2, 8, 4, 1, 0),
        (1, 2, 4, 4, 2, 1),
    ],
    "pooler_16": [
        (1, 1, 8, 4, 1, 0),
        (1, 2, 8, 4, 1, 0),
        (1, 2, 4, 4, 2, 1),
        (2, 1, 4, 4, 1, 0),
    ],
    "qkv_gate": [
        (1, 1, 8, 4, 1, 0),
        (1, 1, 4, 4, 2, 1),
        (1, 2, 4, 4, 2, 1),
        (1, 2, 4, 4, 4, 1),
        (1, 2, 8, 2, 1, 0),
    ],
    "unpooler_small": [
        (1, 1, 8, 4, 1, 0),
        (1, 1, 4, 4, 2, 1),
        (1, 2, 4, 4, 2, 1),
        (1, 2, 8, 2, 2, 1),
    ],
    "unpooler_16": [
        (1, 1, 8, 4, 1, 0),
        (1, 2, 8, 4, 1, 0),
        (2, 1, 4, 4, 1, 0),
        (2, 2, 4, 4, 1, 0),
        (1, 2, 4, 4, 2, 1),
    ],
    "router": [
        (1, 1, 8, 2, 8, 1),
        (1, 1, 4, 4, 8, 1),
        (1, 2, 4, 2, 8, 1),
        (1, 2, 4, 4, 8, 1),
    ],
}


weights = reference.generate_weights(reference.WEIGHTS_SEED)
state = e09.prepare(weights)
ws = torch.zeros(8192 * 32, dtype=torch.float32, device="cuda")
cnt = torch.zeros(4096, dtype=torch.int32, device="cuda")
packs = {}


def packed(name, w, comp):
    key = (name, comp)
    if key not in packs:
        packs[key] = mg.Packed(w.contiguous(), comp=comp, kperm=True)
    return packs[key]


def shape_configs(layer, m):
    if layer == "pooler":
        return CFGS["pooler_small" if m <= 8 else "pooler_16"]
    if layer == "unpooler":
        return CFGS["unpooler_small" if m <= 8 else "unpooler_16"]
    return CFGS[layer]


def candidate(data, cfg_spec):
    x = data["x"]
    layer, n = data["config"]["layer"], data["config"]["n"]
    m = x.shape[0]
    R, RW, KW, U, S, cluster = cfg_spec
    cfg = (8 if m <= 8 else 16, R, RW, KW, U, S)
    dtype = torch.float32 if layer == "router" else torch.bfloat16
    out = torch.empty((m, n), dtype=dtype, device="cuda")
    if layer == "router":
        hi = packed("router_hi", state["router_hi"], False)
        lo = packed("router_lo", state["router_lo"], False)
    else:
        hi = packed(f"{layer}_{n}", weights[layer][:n], True)
        lo = None
    return cfg, lambda: mg.launch(x, hi, out, ws, cnt, cfg, lo, cluster=bool(cluster))


timer = Timer(24)
records = []
bests = {}
for m in (1, 8, 16):
    for layer in ("qkv_gate", "pooler", "unpooler", "router"):
        data = reference.generate_input(m, layer, seed=1400 + m)
        x, n = data["x"], data["config"]["n"]
        base = lambda data=data: e09.kernel_fn(data, state)
        key = f"{layer}:n{n}:m{m}"
        for cfg_spec in shape_configs(layer, m):
            cfg, fn = candidate(data, cfg_spec)
            label = f"{key} cfg={cfg} cluster={cfg_spec[-1]}"
            record = {"shape": key, "cfg": list(cfg), "cluster": bool(cfg_spec[-1])}
            if not mg.valid(cfg, m, n, x.shape[1]):
                record.update(status="invalid")
                records.append(record)
                print(label + " INVALID", flush=True)
                continue
            try:
                # Two calls are deliberate: split/cluster reductions must leave reusable state clean.
                fn()
                got = fn().clone()
                torch.cuda.synchronize()
                ok, msg = reference.check_implementation(data, got, weights)
                if not ok:
                    record.update(status="wrong", detail=msg)
                    records.append(record)
                    print(label + " WRONG " + msg[:120], flush=True)
                    continue
                ours, baseline, ratio = timer.paired(fn, base)
                margin = 100.0 * (baseline - ours) / baseline
                record.update(status="ok", ours_us=ours, e09_us=baseline,
                              speedup=ratio, margin_pct=margin)
                records.append(record)
                print(f"{label} ours {ours:6.2f} E09 {baseline:6.2f} "
                      f"speedup {ratio:6.3f}x margin {margin:+6.2f}%", flush=True)
                if key not in bests or ours < bests[key][0]:
                    bests[key] = (ours, cfg_spec, data, fn, base)
            except Exception as exc:
                record.update(status="error", detail=str(exc))
                records.append(record)
                print(label + " ERROR " + str(exc)[:160], flush=True)

# Re-measure each sweep winner at higher repetition count.  Candidate selection is based only on
# these confirmation numbers, not on the minimum of the exploratory timings.
print("\nCONFIRM WINNERS (64 paired replays)", flush=True)
confirm_timer = Timer(64)
confirmed = []
for key, (_, cfg_spec, data, fn, base) in bests.items():
    ours, baseline, ratio = confirm_timer.paired(fn, base)
    margin = 100.0 * (baseline - ours) / baseline
    item = {
        "shape": key,
        "cfg": [8 if data["x"].shape[0] <= 8 else 16, *cfg_spec[:5]],
        "cluster": bool(cfg_spec[-1]),
        "ours_us": ours,
        "e09_us": baseline,
        "speedup": ratio,
        "margin_pct": margin,
        "select": margin >= 2.0 and baseline - ours >= 0.15,
    }
    confirmed.append(item)
    print(f"{key:29s} cfg={tuple(item['cfg'])} cluster={int(item['cluster'])} "
          f"ours {ours:6.2f} E09 {baseline:6.2f} speedup {ratio:6.3f}x "
          f"margin {margin:+6.2f}% select={item['select']}", flush=True)

result = {
    "baseline": "dev/versions/e09.py (including its E08 fallbacks)",
    "selection_rule": "confirmed margin >= 2.0% and >= 0.15 us",
    "sweep_reps": 24,
    "confirm_reps": 64,
    "records": records,
    "confirmed": confirmed,
}
os.makedirs("h100_out", exist_ok=True)
with open("h100_out/bf16_h14.json", "w") as f:
    json.dump(result, f, indent=2, sort_keys=True)
