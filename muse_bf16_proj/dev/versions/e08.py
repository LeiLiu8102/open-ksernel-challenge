# okc: problem=muse_bf16_proj
"""Dense projections: one fused Triton kernel per call.

out[m, n] = x[m, k] @ W[n, k]^T. At decode/verify sizes the weights dominate the traffic, so
the kernels stream W once with swap-AB tiles (W rows are the MMA's M, tokens its N) and
split-K for occupancy. The split-K reduction happens in the same launch: the last CTA to
arrive at a tile (an atomic counter) either sums the FP32 partials the others left in a
workspace, or (REDUCE=1) reads the tile every CTA atomically accumulated into. The router
runs its FP32 weights as a BF16 hi + lo pair, both dotted against the same x tile with FP32
accumulation.

Two kernels share that epilogue: one loads tiles through pointers (cp.async), the other
through TMA tensor descriptors.
"""

import statistics
import time
from typing import TypedDict

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from sglang.srt.layers.quantization.unquant import _bf16_gemm_dispatch_impl
from triton.tools.tensor_descriptor import TensorDescriptor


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


TUNE = False            # dev: autotune and self-check in prepare(), print the results
TUNE_BUDGET_S = 210.0
# Which (layers, scored m) to tune; every other key keeps its PLANS entry.
TUNE_GROUPS = ((("router", "unpooler", "qkv_gate", "pooler", "o"), (128, 256)),)
MAX_TRITON_M = 256      # above this, cuBLAS
ROUTER_FP32_MAX_TOKENS = 7  # cuBLAS router fallback: FP32 GEMV up to here, hi/lo GEMMs above (E01)
WS_BYTES = 64 << 20
NUM_COUNTERS = 8192

# A plan is (kind, BLOCK_N, BLOCK_M, BLOCK_K, SPLIT_K, num_warps, num_stages, REDUCE); kind "p" loads
# through pointers, "q" through pointers from a tile-packed copy of W, "t" through TMA descriptors.
# Keyed by (layer, n, bucket of m); missing keys run cuBLAS. Measured on the judge's H200 (E06).
PLANS = {
    ("router", 256, 1): ("t", 64, 16, 256, 16, 4, 3, 1),
    ("router", 256, 16): ("t", 64, 16, 128, 32, 4, 4, 1),
    ("router", 256, 32): ("t", 64, 32, 128, 32, 4, 4, 1),
    ("router", 256, 128): ("t", 64, 64, 128, 16, 4, 4, 1),
    ("router", 256, 256): ("t", 64, 128, 128, 16, 4, 3, 1),
    ("unpooler", 1024, 1): ("t", 64, 16, 128, 8, 4, 4, 1),
    ("unpooler", 1024, 16): ("q", 64, 16, 128, 8, 4, 4, 1),
    ("qkv_gate", 2304, 1): ("t", 64, 16, 128, 4, 4, 4, 1),
    ("qkv_gate", 2304, 16): ("t", 64, 16, 128, 4, 4, 4, 1),
    ("qkv_gate", 2304, 32): ("t", 64, 32, 128, 4, 4, 4, 1),
    ("pooler", 4096, 1): ("q", 32, 16, 256, 1, 4, 4, 0),
    ("pooler", 4096, 16): ("q", 32, 16, 256, 1, 4, 4, 0),
    ("pooler", 4096, 32): ("q", 64, 32, 256, 2, 4, 3, 1),
    ("o", 8192, 1): ("p", 64, 16, 128, 1, 4, 4, 0),
    ("o", 8192, 16): ("p", 64, 16, 128, 1, 4, 4, 0),
    ("o", 8192, 32): ("p", 64, 32, 128, 1, 4, 4, 0),
}


@triton.jit
def _epilogue(acc, out_ptr, ws_ptr, cnt_ptr, M, stride_om, pid_m, pid_n, pid_k,
              BLOCK_N: tl.constexpr, BLOCK_M: tl.constexpr, SPLIT_K: tl.constexpr, REDUCE: tl.constexpr):
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    o_ptrs = out_ptr + offs_m[None, :] * stride_om + offs_n[:, None]
    m_mask = offs_m[None, :] < M
    if SPLIT_K == 1:
        tl.store(o_ptrs, acc.to(out_ptr.dtype.element_ty), mask=m_mask)
    else:
        tile = pid_n * tl.num_programs(0) + pid_m
        local = tl.arange(0, BLOCK_N)[:, None] * BLOCK_M + tl.arange(0, BLOCK_M)[None, :]
        if REDUCE == 0:  # each split leaves its partial; the last one sums them
            ws_tile = ws_ptr + tile * (SPLIT_K * BLOCK_N * BLOCK_M)
            tl.store(ws_tile + pid_k * (BLOCK_N * BLOCK_M) + local, acc, cache_modifier=".cg")
        else:  # every split accumulates into one zeroed tile; the last one reads and re-zeroes it
            ws_tile = ws_ptr + tile * (BLOCK_N * BLOCK_M)
            tl.atomic_add(ws_tile + local, acc, sem="relaxed", scope="gpu")
        tl.debug_barrier()
        arrived = tl.atomic_add(cnt_ptr + tile, 1, sem="acq_rel", scope="gpu")
        if arrived == SPLIT_K - 1:
            if REDUCE == 0:
                total = tl.zeros((BLOCK_N, BLOCK_M), dtype=tl.float32)
                for s in tl.static_range(SPLIT_K):
                    total += tl.load(ws_tile + s * (BLOCK_N * BLOCK_M) + local, cache_modifier=".cg")
            else:
                total = tl.load(ws_tile + local, cache_modifier=".cg")
                tl.store(ws_tile + local, tl.zeros((BLOCK_N, BLOCK_M), dtype=tl.float32), cache_modifier=".cg")
            tl.store(o_ptrs, total.to(out_ptr.dtype.element_ty), mask=m_mask)
            tl.atomic_xchg(cnt_ptr + tile, 0)


@triton.jit(do_not_specialize=["M"])
def _proj_kernel(x_ptr, w_ptr, out_ptr, ws_ptr, cnt_ptr, M, K, stride_xm, stride_wn, stride_om, lo_off,
                 BLOCK_N: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_K: tl.constexpr,
                 SPLIT_K: tl.constexpr, HI_LO: tl.constexpr, REDUCE: tl.constexpr, PACKED: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_k = tl.program_id(2)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_k = tl.arange(0, BLOCK_K)
    k_len = K // SPLIT_K
    k_start = pid_k * k_len
    if PACKED:  # tile-contiguous layout: block (pid_n, k step) is BLOCK_N * BLOCK_K consecutive elements
        w_ptrs = (w_ptr + (pid_n * (K // BLOCK_K) + k_start // BLOCK_K) * (BLOCK_N * BLOCK_K)
                  + tl.arange(0, BLOCK_N)[:, None] * BLOCK_K + offs_k[None, :])
        w_step = BLOCK_N * BLOCK_K
    else:
        w_ptrs = w_ptr + offs_n[:, None] * stride_wn + (k_start + offs_k)[None, :]
        w_step = BLOCK_K
    x_ptrs = x_ptr + offs_m[None, :] * stride_xm + (k_start + offs_k)[:, None]
    m_mask = offs_m[None, :] < M

    acc = tl.zeros((BLOCK_N, BLOCK_M), dtype=tl.float32)
    for _ in range(0, k_len, BLOCK_K):
        xt = tl.load(x_ptrs, mask=m_mask, other=0.0)
        w = tl.load(w_ptrs, eviction_policy="evict_first")
        acc = tl.dot(w, xt, acc)
        if HI_LO:  # the router's lo half sits lo_off elements after the hi half
            w_lo = tl.load(w_ptrs + lo_off, eviction_policy="evict_first")
            acc = tl.dot(w_lo, xt, acc)
        w_ptrs += w_step
        x_ptrs += BLOCK_K
    _epilogue(acc, out_ptr, ws_ptr, cnt_ptr, M, stride_om, pid_m, pid_n, pid_k, BLOCK_N, BLOCK_M, SPLIT_K, REDUCE)


@triton.jit(do_not_specialize=["M"])
def _proj_tma_kernel(x_desc, w_desc, out_ptr, ws_ptr, cnt_ptr, M, K, stride_om,
                     BLOCK_N: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_K: tl.constexpr,
                     SPLIT_K: tl.constexpr, HI_LO: tl.constexpr, REDUCE: tl.constexpr, SWAP: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_k = tl.program_id(2)
    off_m = pid_m * BLOCK_M
    off_n = pid_n * BLOCK_N
    k_len = K // SPLIT_K
    k_start = pid_k * k_len

    if SWAP:  # W rows are the MMA's M (small m)
        acc = tl.zeros((BLOCK_N, BLOCK_M), dtype=tl.float32)
        for kk in range(0, k_len, BLOCK_K):
            k = k_start + kk
            xt = tl.trans(x_desc.load([off_m, k]))  # rows past M arrive as zeros
            acc = tl.dot(w_desc.load([off_n, k]), xt, acc)
            if HI_LO:
                acc = tl.dot(w_desc.load([off_n, k + K]), xt, acc)
    else:  # tokens are the MMA's M (large m)
        acc_mn = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for kk in range(0, k_len, BLOCK_K):
            k = k_start + kk
            xb = x_desc.load([off_m, k])
            acc_mn = tl.dot(xb, tl.trans(w_desc.load([off_n, k])), acc_mn)
            if HI_LO:
                acc_mn = tl.dot(xb, tl.trans(w_desc.load([off_n, k + K])), acc_mn)
        acc = tl.trans(acc_mn)
    _epilogue(acc, out_ptr, ws_ptr, cnt_ptr, M, stride_om, pid_m, pid_n, pid_k, BLOCK_N, BLOCK_M, SPLIT_K, REDUCE)


def _bucket(m: int) -> int:
    """Tuning key for m: 1 alone (its cuBLAS fallback differs), then powers of two from 16."""
    return 1 if m == 1 else max(16, triton.next_power_of_2(m))


def _pack(w, bn, bk):
    """[n, k] -> tile-contiguous: block (i, j) = w[i*bn:(i+1)*bn, j*bk:(j+1)*bk], row-major, blocks ordered by (i, j)."""
    n, k = w.shape
    return w.view(n // bn, bn, k // bk, bk).permute(0, 2, 1, 3).contiguous().view(-1)


def _packed(state, layer, bn, bk):
    """The packed copy of a layer's weight for this tiling; made in prepare(), never in kernel_fn."""
    key = (layer, bn, bk)
    if key not in state["packed"]:
        if layer == "router":
            state["packed"][key] = torch.cat([_pack(state["router_hi"], bn, bk), _pack(state["router_lo"], bn, bk)])
        else:
            state["packed"][key] = _pack(state[layer], bn, bk)
    return state["packed"][key]


def _launch(x, w, out, plan, state, hi_lo):
    kind, bn, bm, bk, sk, nw, ns, red = plan
    m, k = x.shape
    n = out.shape[1]
    grid = (triton.cdiv(m, bm), n // bn, sk)
    ws = state["ws_acc"] if red else state["ws_part"]
    meta = dict(BLOCK_N=bn, BLOCK_M=bm, BLOCK_K=bk, SPLIT_K=sk, HI_LO=hi_lo, REDUCE=red, num_warps=nw, num_stages=ns)
    if kind == "q":  # w is the packed copy: [hi tiles | lo tiles] for the router
        lo_off = w.numel() // 2 if hi_lo else 0
        _proj_kernel[grid](x, w, out, ws, state["cnt"], m, k, x.stride(0), 0, out.stride(0), lo_off,
                           PACKED=True, **meta)
    elif kind in ("t", "u"):  # "u": unswapped, tokens as the MMA's M
        x_desc = TensorDescriptor(x, [m, k], [x.stride(0), 1], [bm, bk])
        w_desc = TensorDescriptor(w, [n, w.shape[1]], [w.stride(0), 1], [bn, bk])
        _proj_tma_kernel[grid](x_desc, w_desc, out, ws, state["cnt"], m, k, out.stride(0), SWAP=kind == "t", **meta)
    else:
        _proj_kernel[grid](x, w, out, ws, state["cnt"], m, k, x.stride(0), w.stride(0), out.stride(0), k if hi_lo else 0,
                           PACKED=False, **meta)
    return out


def _fits(plan, m, n, k):
    kind, bn, bm, bk, sk, _, _, red = plan
    if n % bn or k % (sk * bk) or bm > max(16, triton.next_power_of_2(m)):
        return False
    tiles = (n // bn) * triton.cdiv(m, bm)
    ws_tiles = sk if red == 0 else 1
    return sk == 1 or (tiles <= NUM_COUNTERS and tiles * ws_tiles * bn * bm * 4 <= WS_BYTES)


def _candidates(m, n, k, layer):
    """Plans to time for this (layer, bucket of m), from E04's results: atomic reduction (REDUCE=1)
    for split-K, tile-packed weights ("q") for streaming, and a wider router search."""
    bucket = _bucket(m)
    tm = max(16, bucket)
    plans = []

    def add(kind, bn, bm, bk, sk, nw, ns, red):
        plan = (kind, bn, min(bm, tm), bk, sk, nw, ns, red if sk > 1 else 0)
        if plan not in plans and _fits(plan, bucket, n, k) and k // sk >= 2 * bk:
            plans.append(plan)

    if bucket >= 128:  # large m: wide W tiles to cut x re-reads from L2 (traffic ~ n / BLOCK_N), split-K for CTAs
        bases = [("u", 128, 128, 64, 8, 4), ("u", 256, 128, 64, 8, 3), ("u", 128, 64, 64, 4, 4), ("u", 256, 64, 64, 8, 4),
                 ("u", 128, 256, 64, 8, 3), ("t", 256, 128, 64, 8, 3), ("t", 128, 128, 64, 8, 4)]
        if layer == "router":
            bases += [("t", 64, 128, 64, 4, 4), ("u", 64, 128, 64, 4, 4)]
        for kind, bn, bm, bk, nw, ns in bases:
            if n % bn:
                continue
            tiles = (n // bn) * triton.cdiv(bucket, min(bm, tm))
            sk = 1
            while tiles * sk * 2 <= 160 and k // (sk * 2) >= 2 * bk:
                sk *= 2
            for split in sorted({sk, max(1, sk // 2)}):
                add(kind, bn, bm, bk, split, nw, ns, 1)
    elif layer == "router" and bucket <= 32:
        for bn, bk, sk, ns in [(64, 128, 16, 4), (64, 128, 32, 4), (64, 64, 32, 8), (64, 256, 8, 3), (64, 256, 16, 3),
                               (32, 128, 16, 6), (32, 128, 32, 4), (32, 256, 8, 4), (128, 128, 16, 4), (128, 128, 32, 4),
                               (128, 64, 64, 4)]:
            add("t", bn, tm, bk, sk, 4, ns, 1)
        add("t", 64, tm, 128, 16, 8, 4, 1)
        for bn, bk, sk, ns in [(64, 128, 16, 4), (64, 128, 32, 4), (32, 256, 8, 4), (32, 128, 16, 6)]:
            add("q", bn, tm, bk, sk, 4, ns, 1)
    elif layer == "router":
        for bn, bm, bk, sk, nw, ns in [(64, 128, 64, 32, 4, 4), (64, 128, 128, 16, 4, 3), (64, 128, 64, 16, 4, 4),
                                       (64, 128, 128, 32, 4, 3), (32, 128, 64, 32, 4, 4), (32, 128, 128, 16, 4, 4),
                                       (64, 64, 64, 32, 4, 4), (64, 64, 128, 16, 4, 4), (128, 128, 64, 32, 8, 4),
                                       (64, 256, 64, 32, 4, 3)]:
            add("t", bn, bm, bk, sk, nw, ns, 1)
    elif layer == "unpooler" and n == 1024:  # the M <= 8 slice: 8 MB, few output tiles
        for bn, bk, sk, ns in [(32, 128, 4, 6), (32, 128, 8, 4), (64, 128, 8, 4), (64, 128, 4, 4), (64, 256, 4, 3),
                               (128, 128, 8, 4), (128, 128, 16, 4), (32, 256, 4, 4), (64, 64, 16, 8)]:
            add("t", bn, tm, bk, sk, 4, ns, 1)
        for bn, bk, sk, ns in [(64, 128, 8, 4), (32, 256, 4, 4), (64, 256, 4, 3), (16, 256, 4, 4)]:
            add("q", bn, tm, bk, sk, 4, ns, 1)
    elif layer == "qkv_gate":
        for red in (0, 1):
            add("t", 64, tm, 128, 4, 4, 4, red)
            add("q", 64, tm, 128, 4, 4, 4, red)
        for kind, bn, bk, sk, ns in [("t", 64, 128, 8, 4), ("t", 128, 128, 8, 4), ("t", 32, 128, 4, 6), ("t", 64, 256, 4, 3),
                                     ("t", 64, 64, 4, 8), ("q", 64, 256, 4, 3), ("q", 32, 256, 4, 4), ("q", 128, 128, 8, 4)]:
            add(kind, bn, tm, bk, sk, 4, ns, 1)
    else:  # o, pooler, full unpooler: enough output tiles to stream without (much) split-K
        for kind in ("p", "q"):
            for bn, bk, sk, ns in [(32, 256, 1, 4), (64, 256, 1, 3), (64, 128, 1, 4), (64, 256, 2, 3), (64, 128, 2, 4)]:
                add(kind, bn, tm, bk, sk, 4, ns, 1)
        for kind, bn, bk, sk, ns in [("q", 128, 128, 1, 4), ("q", 128, 128, 2, 4), ("q", 16, 512, 1, 3), ("t", 64, 128, 2, 4)]:
            add(kind, bn, tm, bk, sk, 4, ns, 1)
    return plans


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
    if plan[0] == "q":
        w = _packed(state, layer, plan[1], plan[3])
    else:
        w = state["router_hl"] if hi_lo else state[layer]
    out = torch.empty((x.shape[0], n), dtype=torch.float32 if hi_lo else torch.bfloat16, device=x.device)
    return _launch(x, w, out, plan, state, hi_lo)


# ---------------------------------------------------------------- dev-time tuning (TUNE)

LAYER_K = {"qkv_gate": 8192, "o": 1024, "pooler": 8192, "unpooler": 4096, "router": 8192}
LAYER_N = {"qkv_gate": 2304, "o": 8192, "pooler": 4096, "unpooler": 8192, "router": 256}


def _out_n(layer, m):
    return 1024 if layer == "unpooler" and m <= 8 else LAYER_N[layer]


def _graph_times_us(fn, flush, reps=30):
    """Median time of one CUDA-graph replay of fn after an L2 flush, as the judge times it."""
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


def _tune(state, weights, incumbents):
    t0 = time.time()
    props = torch.cuda.get_device_properties(0)
    print(f"OKC| torch {torch.__version__} triton {triton.__version__} {props.name} sms {props.multi_processor_count}", flush=True)
    flush = torch.empty(512 << 20, dtype=torch.uint8, device="cuda")
    # The judge subtracts a replay's fixed cost: one tiny kernel's graph minus the second kernel's increment.
    tiny = torch.zeros(1, device="cuda")
    one = _graph_times_us(lambda: tiny.add_(1), flush, reps=60)
    two = _graph_times_us(lambda: (tiny.add_(1), tiny.add_(1)), flush, reps=60)
    overhead = 2 * one - two
    print(f"OKC| replay overhead {overhead:.2f}us (one {one:.2f} two {two:.2f}); times below are net of it", flush=True)
    gen = torch.Generator(device="cuda").manual_seed(1)
    # One key per (layer, n, bucket of m), timed at its first scored m: the router first (largest
    # expected gain), then small m, then large m, so a budget cut-off lands on large-m shapes.
    keys = {}
    for layers, ms in TUNE_GROUPS:
        for layer in layers:
            for m in ms:
                keys.setdefault((layer, _out_n(layer, m), _bucket(m)), m)
    plans, errors = {}, {}
    for (layer, n, bucket), m in keys.items():
        k = LAYER_K[layer]
        x = torch.randn((m, k), device="cuda", generator=gen).to(torch.bfloat16)
        base = _graph_times_us(lambda: _cublas(x, layer, n, state), flush) - overhead
        incumbent = incumbents.get((layer, n, bucket))
        cands = ([incumbent] if incumbent else []) + [p for p in _candidates(m, n, k, layer) if p != incumbent]
        if time.time() - t0 > TUNE_BUDGET_S:
            cands = []
        results = []
        for plan in cands:
            try:
                results.append((_graph_times_us(lambda: _project(x, layer, n, state, plan), flush) - overhead, plan))
            except Exception as e:  # out of shared memory, unsupported layout and the like
                errors.setdefault(f"{plan[0]} {type(e).__name__}: {str(e)[:120]}", []).append(plan)
            if time.time() - t0 > TUNE_BUDGET_S:
                break
        results.sort()
        best_us, best = results[0] if results else (float("inf"), None)
        # Replace cuBLAS only with a clear margin: in-prepare() ties have lost in the judge (E03).
        plans[(layer, n, bucket)] = best if best_us < 0.98 * base else None
        top = " ".join(f"{p[0]}{p[1:]}={t:.2f}" for t, p in results[:4])
        inc = next((f"{t:.2f}" for t, p in results if p == incumbent), "-")
        print(f"OKC| {layer} n{n} b{bucket} m{m}: cublas {base:.2f} inc {inc} n{len(results)} | {top}", flush=True)
    for msg, failed in errors.items():
        print(f"OKC| ERR x{len(failed)} {msg} e.g. {failed[0]}", flush=True)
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
        for m in [1] if bucket == 1 else sorted({bucket, bucket // 2 + 1, 2 if bucket == 16 else bucket - 3}):
            if _out_n(layer, m) != n:
                m = 8 if n == 1024 else max(m, 9)
            x = torch.randn((m, k), device="cuda", generator=gen).to(torch.bfloat16)
            ref = x.double() @ weights[layer][:n].double().T
            for _ in range(2):  # twice: the counters and accumulators must reset between calls
                out = _project(x, layer, n, state, plan)
            worst = max(worst, float((out.double() - ref).norm() / ref.norm()))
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
    state["router_hi"], state["router_lo"] = router_hi, router_lo
    state["router_hl"] = torch.cat([router_hi, router_lo], dim=1).contiguous()  # [256, 2K]: hi | lo
    state["packed"] = {}
    state["ws_part"] = torch.empty(WS_BYTES // 4, dtype=torch.float32, device=router.device)
    state["ws_acc"] = torch.zeros(WS_BYTES // 4, dtype=torch.float32, device=router.device)  # kept zeroed
    state["cnt"] = torch.zeros(NUM_COUNTERS, dtype=torch.int32, device=router.device)
    if TUNE:
        PLANS.update(_tune(state, weights, dict(PLANS)))
        _self_check(state, weights, PLANS)
        print("OKC| PLANS " + repr({key: plan for key, plan in PLANS.items() if plan}), flush=True)
    for (layer, n, bucket), plan in PLANS.items():  # compile every plan (and pack its weights) up front
        if plan:
            _project(torch.zeros((bucket, LAYER_K[layer]), dtype=torch.bfloat16, device=router.device), layer, n, state, plan)
    torch.cuda.synchronize()
    return state


def kernel_fn(data: Inputs, state: dict) -> torch.Tensor:
    """Return x @ W[:n].T, where W is weights[config["layer"]]: bfloat16, or float32 for the router."""
    x = data["x"]
    layer, n = data["config"]["layer"], data["config"]["n"]
    m, k = x.shape
    plan = PLANS.get((layer, n, _bucket(m))) if m <= MAX_TRITON_M else None
    if plan is None or (plan[0] == "t" and x.data_ptr() % 16):
        return _cublas(x, layer, n, state)
    return _project(x.contiguous(), layer, n, state, plan)
