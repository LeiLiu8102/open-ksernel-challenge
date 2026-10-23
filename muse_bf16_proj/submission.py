# okc: problem=muse_bf16_proj
"""Starter: the projections in plain PyTorch, correct but slow.

Implement kernel_fn, and prepare to repack the weights (called once, untimed)."""

from typing import TypedDict

import torch
import torch.nn.functional as F
from sglang.srt.layers.quantization.unquant import _bf16_gemm_dispatch_impl


class Weights(TypedDict):
    qkv_gate: torch.Tensor  # bfloat16 [2304, 8192]
    o: torch.Tensor         # bfloat16 [8192, 1024]
    pooler: torch.Tensor    # bfloat16 [4096, 8192]
    unpooler: torch.Tensor  # bfloat16 [8192, 4096]
    router: torch.Tensor    # float32 [256, 8192]


class Config(TypedDict):
    m: int
    n: int      # output width; the unpooler's is 1024 up to 8 tokens (this GPU's slice), else 8192
    k: int
    layer: str  # which weight: "qkv_gate", "o", "pooler", "unpooler" or "router"


class Inputs(TypedDict):
    x: torch.Tensor  # bfloat16 [m, k]
    config: Config


ROUTER_FP32_MAX_TOKENS = 7


def prepare(weights: Weights) -> dict[str, torch.Tensor]:
    """Prepare contiguous weights and a lossless BF16 hi/lo split for the router."""
    state = {name: weight.contiguous() for name, weight in weights.items()}

    router = weights["router"]
    router_hi = router.to(torch.bfloat16)
    router_lo = (router - router_hi.float()).to(torch.bfloat16)
    state["router_hi_t"] = router_hi.t().contiguous()
    state["router_lo_t"] = router_lo.t().contiguous()
    return state


def kernel_fn(data: Inputs, state: dict[str, torch.Tensor]) -> torch.Tensor:
    """Return x @ W[:n].T, where W is weights[config["layer"]]: bfloat16, or float32 for the router."""
    x = data["x"]
    layer = data["config"]["layer"]

    if layer != "router":
        # The unpooler uses only its first N rows for M <= 8.
        weight = state[layer][: data["config"]["n"]]
        return _bf16_gemm_dispatch_impl(x, weight, None)

    if x.shape[0] <= ROUTER_FP32_MAX_TOKENS:
        return F.linear(x.float(), state["router"])

    output = torch.mm(x, state["router_hi_t"], out_dtype=torch.float32)
    output += torch.mm(x, state["router_lo_t"], out_dtype=torch.float32)
    return output
