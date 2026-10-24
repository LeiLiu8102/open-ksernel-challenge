"""Mechanically build the self-contained H16 B1 snapshot from the three validated H15 sources."""
from pathlib import Path
import hashlib


HERE = Path(__file__).resolve().parent
BASE = HERE / "versions" / "e09.py"
MMA = HERE / "mma_gemv.py"
WRAPPER = HERE / "versions" / "h15_b1.py"
OUT = HERE / "versions" / "h16_b1_flat.py"

# Git blob IDs recorded at H16 preregistration.  Abort rather than silently flattening different code.
EXPECTED = {
    BASE: "f490f9d7ce0a00e8e63d80e18881374d06edd543",
    MMA: "c5f6d644c1b6a94e0f479d660da1013a63e15bfc",
    WRAPPER: "2e5cc9db65231a712c9ae534c58aa1a02b40d2a5",
}


def git_blob(data: bytes) -> str:
    return hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()


source = {}
for path, expected in EXPECTED.items():
    data = path.read_bytes()
    actual = git_blob(data)
    if actual != expected:
        raise RuntimeError(f"{path}: expected git blob {expected}, got {actual}")
    source[path] = data.decode()

mapping = r'''

# -----------------------------------------------------------------------------
# H16 mechanical flatten source map (2026-10-24 PT):
#   E09 fallback: dev/versions/e09.py
#     git commit 5305a1cfdceb1f81325aa60179dc5b06f789632c
#     git blob   f490f9d7ce0a00e8e63d80e18881374d06edd543
#   k-permuted/RW CUDA: dev/mma_gemv.py
#     git commit c22de07daa8eba4c0bac6f9bb1ddaaed7651e764
#     git blob   c5f6d644c1b6a94e0f479d660da1013a63e15bfc
#   validated dispatch: dev/versions/h15_b1.py
#     git commit b78856bb9bbcd12bc85ba990e0649f8d1549b0eb
#     git blob   2e5cc9db65231a712c9ae534c58aa1a02b40d2a5
# The block below is the full mma_gemv.py source; the final block implements only
# H15's selected dispatch.  There are no repository-local imports in this snapshot.
'''

dispatch = r'''

# ---------------------------------------------------------------- H15 B1 dispatch
_E09_PREPARE = prepare
_E09_KERNEL_FN = kernel_fn

# (NTOK, R, RW, KW, U, S), cluster.  All 11 entries passed H14's confirmation gate.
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
    return launch(x.contiguous(), hi, out, state["cuda_ws"], state["cuda_cnt"],
                  cfg, lo, cluster=cluster)


def prepare(weights):
    state = _E09_PREPARE(weights)
    state["b1_packed"] = {}
    for layer, n in sorted({(layer, n) for layer, n, _ in B1_PLANS if layer != "router"}):
        state["b1_packed"][(layer, n)] = Packed(state[layer][:n].contiguous(), comp=True,
                                                kperm=True)
    state["b1_router_hi"] = Packed(state["router_hi"], comp=False, kperm=True)
    state["b1_router_lo"] = Packed(state["router_lo"], comp=False, kperm=True)
    for (layer, n, bucket), plan in B1_PLANS.items():
        K = state["router_hi"].shape[1] if layer == "router" else state[layer].shape[1]
        x = torch.zeros((bucket, K), dtype=torch.bfloat16, device=state["router_hi"].device)
        _b1_project(x, layer, n, state, plan)
    torch.cuda.synchronize()
    return state


def kernel_fn(data, state):
    x = data["x"]
    layer, n = data["config"]["layer"], data["config"]["n"]
    plan = B1_PLANS.get((layer, n, _bucket(x.shape[0])))
    if plan is not None:
        return _b1_project(x, layer, n, state, plan)
    return _E09_KERNEL_FN(data, state)
'''

flat = source[BASE].rstrip() + mapping + source[MMA].rstrip() + dispatch
OUT.write_text(flat)
print(f"wrote {OUT} ({len(flat)} bytes, {flat.count(chr(10)) + 1} lines)")
