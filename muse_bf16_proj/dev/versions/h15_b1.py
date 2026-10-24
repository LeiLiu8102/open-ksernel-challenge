# okc: problem=muse_bf16_proj
"""H15/B1 H100 candidate: H14 winners over the exact E09 per-shape fallback.

This development candidate deliberately composes the immutable E09 snapshot with the tracked
H13 k-permuted CUDA implementation.  It is suitable for the repository H100 harness; before an
official judge run the two tracked modules must be flattened into one submission.py.
"""
import importlib.util
import sys

import torch


sys.path.insert(0, "muse_bf16_proj/dev")
import mma_gemv as _mg

_spec = importlib.util.spec_from_file_location("_bf16_e09", "muse_bf16_proj/dev/versions/e09.py")
_e09 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_e09)
_e09.TUNE = False

# (NTOK, R, RW, KW, U, S), cluster.  Every entry passed H14's pre-registered confirmation gate
# (>=2% and >=0.15 us vs E09 over 64 paired H100 replays).  pooler M=1 was measured but rejected.
B1_PLANS = {
    ("qkv_gate", 2304, 1): ((8, 1, 1, 8, 4, 1), False),
    ("unpooler", 1024, 1): ((8, 1, 1, 8, 4, 1), False),
    ("router", 256, 1): ((8, 1, 1, 8, 2, 8), True),
    ("qkv_gate", 2304, 8): ((8, 1, 1, 8, 4, 1), False),
    ("pooler", 4096, 8): ((8, 1, 1, 8, 4, 1), False),
    ("unpooler", 1024, 8): ((8, 1, 1, 8, 4, 1), False),
    ("router", 256, 8): ((8, 1, 1, 8, 2, 8), True),
    ("qkv_gate", 2304, 16): ((16, 1, 2, 4, 4, 4), True),
    ("pooler", 4096, 16): ((16, 1, 2, 4, 4, 2), True),
    ("unpooler", 8192, 16): ((16, 2, 1, 4, 4, 1), False),
    ("router", 256, 16): ((16, 1, 1, 8, 2, 8), True),
}


def _b1_project(x, layer, n, state, plan):
    cfg, cluster = plan
    if layer == "router":
        hi = state["b1_router_hi"]
        lo = state["b1_router_lo"]
        dtype = torch.float32
    else:
        hi = state["b1_packed"][(layer, n)]
        lo = None
        dtype = torch.bfloat16
    out = torch.empty((x.shape[0], n), dtype=dtype, device=x.device)
    return _mg.launch(x.contiguous(), hi, out, state["cuda_ws"], state["cuda_cnt"],
                      cfg, lo, cluster=cluster)


def prepare(weights):
    state = _e09.prepare(weights)
    state["b1_packed"] = {}
    for layer, n in sorted({(layer, n) for layer, n, _ in B1_PLANS if layer != "router"}):
        state["b1_packed"][(layer, n)] = _mg.Packed(state[layer][:n].contiguous(), comp=True,
                                                    kperm=True)
    state["b1_router_hi"] = _mg.Packed(state["router_hi"], comp=False, kperm=True)
    state["b1_router_lo"] = _mg.Packed(state["router_lo"], comp=False, kperm=True)

    # NVRTC compilation and all repacking stay in untimed prepare().
    for (layer, n, bucket), plan in B1_PLANS.items():
        K = state["router_hi"].shape[1] if layer == "router" else state[layer].shape[1]
        x = torch.zeros((bucket, K), dtype=torch.bfloat16, device=state["router_hi"].device)
        _b1_project(x, layer, n, state, plan)
    torch.cuda.synchronize()
    return state


def kernel_fn(data, state):
    x = data["x"]
    layer, n = data["config"]["layer"], data["config"]["n"]
    plan = B1_PLANS.get((layer, n, _e09._bucket(x.shape[0])))
    if plan is not None:
        return _b1_project(x, layer, n, state, plan)
    return _e09.kernel_fn(data, state)
