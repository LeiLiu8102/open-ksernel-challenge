# okc: problem=muse_bf16_proj
"""Dense projections: one fused Triton kernel per call.

out[m, n] = x[m, k] @ W[n, k]^T. At decode/verify sizes the weights dominate the traffic, so
the kernel streams W once with swap-AB tiles (W rows are the MMA's M, tokens its N) and
split-K for occupancy. The split-K reduction happens in the same launch: each CTA writes
its FP32 partial to a workspace and the last CTA to arrive at a tile (an atomic counter)
sums them and writes the output. The router runs its FP32 weights as a BF16 hi + lo pair,
both dotted against the same x tile with FP32 accumulation.
"""

import statistics
import time
from typing import TypedDict

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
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


TUNE = True             # dev: autotune and self-check in prepare(), print the results
TUNE_BUDGET_S = 200.0
MAX_TRITON_M = 64       # above this, cuBLAS (E02: Triton swap-AB loses 1.2-2.5x at m >= 128)
ROUTER_FP32_MAX_TOKENS = 7  # cuBLAS router fallback: FP32 GEMV up to here, hi/lo GEMMs above (E01)
MIN_K_STEPS = 4         # split-K never leaves a CTA fewer BLOCK_K steps than this (E02)
WS_BYTES = 64 << 20
NUM_COUNTERS = 8192


@triton.jit(do_not_specialize=["M"])
def _proj_kernel(x_ptr, w_ptr, out_ptr, ws_ptr, cnt_ptr, M, N, K, stride_xm, stride_wn, stride_om,
                 BLOCK_N: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_K: tl.constexpr,
                 SPLIT_K: tl.constexpr, HI_LO: tl.constexpr):
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)
    pid_k = tl.program_id(2)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_k = tl.arange(0, BLOCK_K)
    k_len = K // SPLIT_K
    k_start = pid_k * k_len
    w_ptrs = w_ptr + offs_n[:, None] * stride_wn + (k_start + offs_k)[None, :]
    x_ptrs = x_ptr + offs_m[None, :] * stride_xm + (k_start + offs_k)[:, None]
    m_mask = offs_m[None, :] < M

    acc = tl.zeros((BLOCK_N, BLOCK_M), dtype=tl.float32)
    for _ in range(0, k_len, BLOCK_K):
        xt = tl.load(x_ptrs, mask=m_mask, other=0.0)
        w = tl.load(w_ptrs, eviction_policy="evict_first")
        acc = tl.dot(w, xt, acc)
        if HI_LO:  # the lo half of the router weight sits K columns to the right
            w_lo = tl.load(w_ptrs + K, eviction_policy="evict_first")
            acc = tl.dot(w_lo, xt, acc)
        w_ptrs += BLOCK_K
        x_ptrs += BLOCK_K

    o_ptrs = out_ptr + offs_m[None, :] * stride_om + offs_n[:, None]
    if SPLIT_K == 1:
        tl.store(o_ptrs, acc.to(out_ptr.dtype.element_ty), mask=m_mask)
    else:
        tile = pid_m * tl.num_programs(0) + pid_n
        local = tl.arange(0, BLOCK_N)[:, None] * BLOCK_M + tl.arange(0, BLOCK_M)[None, :]
        ws_tile = ws_ptr + tile * (SPLIT_K * BLOCK_N * BLOCK_M)
        tl.store(ws_tile + pid_k * (BLOCK_N * BLOCK_M) + local, acc, cache_modifier=".cg")
        tl.debug_barrier()
        arrived = tl.atomic_add(cnt_ptr + tile, 1, sem="acq_rel", scope="gpu")
        if arrived == SPLIT_K - 1:
            total = tl.zeros((BLOCK_N, BLOCK_M), dtype=tl.float32)
            for s in tl.static_range(SPLIT_K):
                total += tl.load(ws_tile + s * (BLOCK_N * BLOCK_M) + local, cache_modifier=".cg")
            tl.store(o_ptrs, total.to(out_ptr.dtype.element_ty), mask=m_mask)
            tl.atomic_xchg(cnt_ptr + tile, 0)


def _bucket(m: int) -> int:
    return max(16, triton.next_power_of_2(m))


def _launch(x, w, out, plan, state, hi_lo):
    bn, bm, bk, sk, nw, ns = plan
    m, k = x.shape
    n = out.shape[1]
    grid = (n // bn, triton.cdiv(m, bm), sk)
    _proj_kernel[grid](x, w, out, state["ws"], state["cnt"], m, n, k, x.stride(0), w.stride(0), out.stride(0),
                       BLOCK_N=bn, BLOCK_M=bm, BLOCK_K=bk, SPLIT_K=sk, HI_LO=hi_lo,
                       num_warps=nw, num_stages=ns)
    return out


def _fits(plan, m, n, k):
    bn, bm, bk, sk, _, _ = plan
    if n % bn or k % (sk * bk):
        return False
    tiles = (n // bn) * triton.cdiv(m, bm)
    return sk == 1 or (tiles <= NUM_COUNTERS and tiles * sk * bn * bm * 4 <= WS_BYTES)


def _candidates(m, n, k):
    """Plans (BLOCK_N, BLOCK_M, BLOCK_K, SPLIT_K, num_warps, num_stages) for this shape bucket."""
    bm = _bucket(m)
    bases = [(16, 256, 2, 4), (16, 512, 4, 3), (32, 256, 4, 4), (64, 128, 4, 4), (64, 256, 4, 3), (128, 128, 4, 4)]
    plans = []
    for bn, bk, nw, ns in bases:
        tiles = n // bn
        for target in (132, 264):
            sk = 1
            while (tiles * sk < 0.85 * target and k % (2 * sk * bk) == 0
                   and k // (2 * sk) >= MIN_K_STEPS * bk):
                sk *= 2
            plan = (bn, bm, bk, sk, nw, ns)
            if plan not in plans and _fits(plan, bm, n, k):
                plans.append(plan)
    return plans


def _default_plan(m, n, k):
    return _candidates(m, n, k)[0]


def _cublas(x, layer, n, state):
    if layer != "router":
        return _bf16_gemm_dispatch_impl(x, state[layer][:n], None)
    if x.shape[0] <= ROUTER_FP32_MAX_TOKENS:
        return F.linear(x.float(), state["router"])
    output = torch.mm(x, state["router_hi_t"], out_dtype=torch.float32)
    output += torch.mm(x, state["router_lo_t"], out_dtype=torch.float32)
    return output


def _project(x, layer, n, state, plan):
    hi_lo = layer == "router"
    w = state["router_hl"] if hi_lo else state[layer]
    out = torch.empty((x.shape[0], n), dtype=torch.float32 if hi_lo else torch.bfloat16, device=x.device)
    return _launch(x, w, out, plan, state, hi_lo)


# ---------------------------------------------------------------- dev-time tuning (TUNE)

LAYER_K = {"qkv_gate": 8192, "o": 1024, "pooler": 8192, "unpooler": 4096, "router": 8192}
LAYER_N = {"qkv_gate": 2304, "o": 8192, "pooler": 4096, "unpooler": 8192, "router": 256}


def _out_n(layer, m):
    return 1024 if layer == "unpooler" and m <= 8 else LAYER_N[layer]


def _bench_us(fn, flush, reps=30):
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        fn()
        fn()
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        fn()
    starts = [torch.cuda.Event(enable_timing=True) for _ in range(reps)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(reps)]
    for i in range(reps):
        flush.zero_()
        starts[i].record()
        graph.replay()
        ends[i].record()
    torch.cuda.synchronize()
    del graph
    return 1000 * statistics.median(s.elapsed_time(e) for s, e in zip(starts, ends))


def _rel_err(out, ref):
    return float((out.double() - ref).norm() / ref.norm())


def _tune(state, weights):
    t0 = time.time()
    props = torch.cuda.get_device_properties(0)
    print(f"OKC| torch {torch.__version__} triton {triton.__version__} {props.name} sms {props.multi_processor_count}", flush=True)
    flush = torch.empty(512 << 20, dtype=torch.uint8, device="cuda")
    gen = torch.Generator(device="cuda").manual_seed(1)
    # Tune on the scored shapes, keyed by (layer, n, bucket of m).
    shapes = []
    for m in (1, 8, 16, 32):
        for layer in ("router", "unpooler", "o", "qkv_gate", "pooler"):
            key = (layer, _out_n(layer, m), _bucket(m))
            if key not in [s[1] for s in shapes]:
                shapes.append((m if m != 1 else 8, key))
    plans = {}
    for m, (layer, n, bucket) in shapes:
        k = LAYER_K[layer]
        x = torch.randn((m, k), device="cuda", generator=gen).to(torch.bfloat16)
        base = _bench_us(lambda: _cublas(x, layer, n, state), flush)
        results = []
        cands = _candidates(m, n, k)
        if time.time() - t0 > TUNE_BUDGET_S:
            cands = cands[:1]
        for plan in cands:
            try:
                results.append((_bench_us(lambda: _project(x, layer, n, state, plan), flush), plan))
            except Exception as e:  # out of shared memory and the like
                print(f"OKC| skip {layer} {plan}: {type(e).__name__} {str(e)[:80]}", flush=True)
        results.sort()
        best_us, best = results[0] if results else (float("inf"), None)
        plans[(layer, n, bucket)] = best if best_us < base else None
        top = " ".join(f"{p}={t:.2f}" for t, p in results[:3])
        print(f"OKC| {layer} n{n} b{bucket} m{m}: cublas {base:.2f} | {top}", flush=True)
    print(f"OKC| tuned in {time.time() - t0:.1f}s", flush=True)
    return plans


def _self_check(state, weights, plans):
    """Check each plan against an FP64 reference at a few m; drop failures to cuBLAS."""
    gen = torch.Generator(device="cuda").manual_seed(2)
    for (layer, n, bucket), plan in list(plans.items()):
        if plan is None:
            continue
        k = LAYER_K[layer]
        tol = 2e-5 if layer == "router" else 2e-3
        worst = 0.0
        for m in sorted({bucket, max(1, bucket // 2 + 1), 1 if bucket == 16 else bucket - 3}):
            if _out_n(layer, m) != n:
                m = 8 if n == 1024 else max(m, 9)
            x = torch.randn((m, k), device="cuda", generator=gen).to(torch.bfloat16)
            w = weights[layer][:n].double()
            ref = x.double() @ w.T
            for _ in range(2):  # twice: the counters must reset between calls
                out = _project(x, layer, n, state, plan)
            worst = max(worst, _rel_err(out, ref))
        ok = worst < tol
        print(f"OKC| check {layer} n{n} b{bucket} {plan}: err {worst:.2e} {'ok' if ok else 'FAIL'}", flush=True)
        if not ok:
            plans[(layer, n, bucket)] = None
    torch.cuda.synchronize()


# ---------------------------------------------------------------- the interface

def prepare(weights: Weights) -> dict:
    state = {name: weight.contiguous() for name, weight in weights.items()}
    router = weights["router"]
    router_hi = router.to(torch.bfloat16)
    router_lo = (router - router_hi.float()).to(torch.bfloat16)
    state["router_hi_t"] = router_hi.t().contiguous()
    state["router_lo_t"] = router_lo.t().contiguous()
    state["router_hl"] = torch.cat([router_hi, router_lo], dim=1).contiguous()  # [256, 2K]: hi | lo
    state["ws"] = torch.empty(WS_BYTES // 4, dtype=torch.float32, device=router.device)
    state["cnt"] = torch.zeros(NUM_COUNTERS, dtype=torch.int32, device=router.device)
    plans = {}
    if TUNE:
        plans = _tune(state, weights)
        for layer in LAYER_N:  # the untuned 33-64 token bucket runs its default plan
            plans[(layer, LAYER_N[layer], 64)] = _default_plan(64, LAYER_N[layer], LAYER_K[layer])
        _self_check(state, weights, plans)
        print("OKC| PLANS " + repr({k: v for k, v in plans.items()}), flush=True)
    state["plans"] = plans
    return state


def kernel_fn(data: Inputs, state: dict) -> torch.Tensor:
    """Return x @ W[:n].T, where W is weights[config["layer"]]: bfloat16, or float32 for the router."""
    x = data["x"]
    layer, n = data["config"]["layer"], data["config"]["n"]
    m, k = x.shape
    if m > MAX_TRITON_M:
        return _cublas(x, layer, n, state)
    key = (layer, n, _bucket(m))
    plan = state["plans"][key] if key in state["plans"] else _default_plan(m, n, k)
    if plan is None:
        return _cublas(x, layer, n, state)
    return _project(x.contiguous(), layer, n, state, plan)
