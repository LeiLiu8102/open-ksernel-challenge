#!/usr/bin/env python3
"""H23: cold-L2, CUDA-graph profile of exact E04's non-expert stages.

The current expert implementation is invoked once per case only to materialize a real
``expert_output`` for the downstream stages.  It is never included in the stage timings or
target projections.  Router/top-k remain in scope as non-expert glue.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import statistics
import sys
from typing import Any, Callable

import torch
import torch.nn.functional as F


PROBLEM = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROBLEM))

H100_BYTES_S = 3.35e12
H100_BF16_FLOPS_S = 989e12
FLUSH_BYTES = 512 << 20
REPS = 9

# Exact E04/current H100 timings from H19.  Each tuple is (tokens, ours_us, TASK weight).
H19_LOADS = {
    "turn_1": ((753, 869.97, 46), (753, 1361.74, 16)),
    "turn_4": ((3012, 2386.62, 46), (3012, 3952.59, 16)),
    "first_turn": (
        (16384, 10713.79, 16),
        (16384, 10602.35, 138),
        (16384, 14431.46, 16),
        (16384, 18112.77, 16),
    ),
}

CASES = {
    753: dict(batch=1, ctx=80000, layer="sliding", q_len=753, page=1, dist="soft"),
    3012: dict(batch=4, ctx=80000, layer="sliding", q_len=753, page=1, dist="soft",
               spread="agentic"),
    16384: dict(batch=1, ctx=32768, layer="sliding", q_len=16384, page=1, dist="soft"),
}


def load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


reference = load(PROBLEM / "reference.py", "h23_reference")
sub = load(PROBLEM / "submission.py", "h23_submission")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def graph(fn: Callable[[], Any]) -> tuple[torch.cuda.CUDAGraph, Any]:
    warm = torch.cuda.Stream()
    warm.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(warm):
        keep = fn()
        keep = fn()
    torch.cuda.current_stream().wait_stream(warm)
    torch.cuda.synchronize()
    captured = torch.cuda.CUDAGraph()
    with torch.cuda.graph(captured):
        keep = fn()
    torch.cuda.synchronize()
    return captured, keep


def replay_us(g: torch.cuda.CUDAGraph, flush: torch.Tensor, flush_out: torch.Tensor) -> float:
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    torch.sum(flush, 0, out=flush_out)
    begin.record()
    g.replay()
    end.record()
    end.synchronize()
    return 1000.0 * begin.elapsed_time(end)


def graph_overhead(flush: torch.Tensor, flush_out: torch.Tensor) -> float:
    tiny = torch.zeros(1, device="cuda")
    one, keep1 = graph(lambda: tiny.add_(1))
    two, keep2 = graph(lambda: (tiny.add_(1), tiny.add_(1)))
    t1 = statistics.median(replay_us(one, flush, flush_out) for _ in range(30))
    t2 = statistics.median(replay_us(two, flush, flush_out) for _ in range(30))
    del one, two, keep1, keep2, tiny
    return 2 * t1 - t2


def cuda_kernel_profile(g: torch.cuda.CUDAGraph, flush: torch.Tensor,
                        flush_out: torch.Tensor) -> list[dict[str, Any]]:
    # Complete the flush before entering the profiler so it does not appear as a stage kernel.
    torch.sum(flush, 0, out=flush_out)
    torch.cuda.synchronize()
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
        g.replay()
        torch.cuda.synchronize()
    kernels: dict[str, float] = {}
    for event in prof.events():
        if event.device_type != torch.autograd.DeviceType.CUDA:
            continue
        us = getattr(event, "device_time_total", None)
        if us is None:
            us = getattr(event, "cuda_time_total", 0.0)
        kernels[event.name] = kernels.get(event.name, 0.0) + float(us)
    return [
        {"kernel": name[:240], "us": value}
        for name, value in sorted(kernels.items(), key=lambda item: -item[1])[:8]
    ]


def stage_bench(name: str, fn: Callable[[], Any], compulsory_bytes: int, flops: int,
                model: str, overhead_us: float, flush: torch.Tensor,
                flush_out: torch.Tensor) -> dict[str, Any]:
    g, keep = graph(fn)
    samples = [max(0.0, replay_us(g, flush, flush_out) - overhead_us) for _ in range(REPS)]
    kernels = cuda_kernel_profile(g, flush, flush_out)
    torch.cuda.synchronize()
    del g, keep
    torch.cuda.empty_cache()
    med = statistics.median(samples)
    byte_floor = compulsory_bytes / H100_BYTES_S * 1e6
    flop_floor = flops / H100_BF16_FLOPS_S * 1e6
    floor = max(byte_floor, flop_floor)
    result = {
        "stage": name,
        "median_us": med,
        "range_us": [min(samples), max(samples)],
        "samples_us": samples,
        "compulsory_bytes": compulsory_bytes,
        "flops": flops,
        "byte_floor_us": byte_floor,
        "flop_floor_us": flop_floor,
        "roofline_floor_us": floor,
        "headroom_to_floor_us": max(0.0, med - floor),
        "model": model,
        "kernels": kernels,
    }
    tops = ", ".join(f"{k['us']:.1f}us {k['kernel'][:70]}" for k in kernels[:3])
    print(
        f"OKC| {name:20s} {med:8.2f}us [{min(samples):.2f},{max(samples):.2f}] "
        f"floor={floor:.2f}us bytes={compulsory_bytes / 2**20:.1f}MiB "
        f"flops={flops / 1e9:.1f}G | {tops}",
        flush=True,
    )
    return result


def gemm_model(tokens: int, k: int, n: int) -> tuple[int, int, str]:
    compulsory = 2 * (tokens * k + k * n + tokens * n)
    flops = 2 * tokens * k * n
    return compulsory, flops, f"BF16 GEMM [{tokens},{k}] x [{k},{n}], one read/write"


def attention_model(data: dict[str, Any]) -> tuple[int, int, str]:
    cfg = data["config"]
    batch, length = cfg["batch"], cfg["q_len"]
    window = cfg["window"]
    cached = [int(v) for v in data["seq_lens"].cpu().tolist()]
    pairs = 0
    unique_keys = 0
    for prefix in cached:
        if window:
            pairs += sum(min(window, prefix + j + 1) for j in range(length))
            unique_keys += min(prefix + length, window + length - 1)
        else:
            pairs += length * (prefix + 1) + length * (length - 1) // 2
            unique_keys += prefix + length
    hq, hkv, d = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"]
    tokens = cfg["tokens"]
    # Optimistic bytes: each cached K/V row once, plus FP8 Q and BF16 output once.
    compulsory = unique_keys * hkv * d * 2 + tokens * hq * d * 3
    flops = 4 * hq * d * pairs
    return compulsory, flops, f"FA3 optimistic unique-KV traffic; {pairs} causal query-key pairs"


def materialize_case(data: dict[str, Any], state: dict[str, Any]) -> dict[str, Any]:
    """Run exact current operations once and retain every non-expert stage boundary."""
    cfg = data["config"]
    batch, length, tokens = cfg["batch"], cfg["q_len"], cfg["tokens"]
    hq, hkv, d = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"]
    dense = state["dense"]

    qkv = sub._gemm(data["attn_input"], dense["qkv_gate"])
    q, k = state["qk_norm"](qkv, data["positions"], state["cos_sin"])
    v = qkv[:, hq * d + hkv * d:hq * d + 2 * hkv * d]
    gate = qkv[:, hq * d + 2 * hkv * d:]
    k_flat = k.reshape(tokens, hkv * d)
    v_store = v
    if cfg["kv_scale"] != 1.0:
        k_flat, v_store = k_flat / data["k_scale"], v_store / data["v_scale"]
    sub.store_cache(
        k_flat.to(sub.FP8).view(torch.uint8), v_store.to(sub.FP8).view(torch.uint8),
        data["k_cache"].view(-1, hkv * d).view(torch.uint8),
        data["v_cache"].view(-1, hkv * d).view(torch.uint8), data["cache_loc"],
        reserved_skip_index=-1,
    )
    descale = {}
    if cfg["kv_scale"] != 1.0:
        descale = dict(
            k_descale=data["k_scale"].reshape(1, 1).expand(batch, hkv),
            v_descale=data["v_scale"].reshape(1, 1).expand(batch, hkv),
        )
    attn = sub.flash_attn_with_kvcache(
        q=q.view(tokens, hq, d).to(sub.FP8), k_cache=data["k_cache"],
        v_cache=data["v_cache"], page_table=data["page_table"],
        cache_seqlens=data["cache_seqlens"], cu_seqlens_q=data["cu_seqlens_q"],
        max_seqlen_q=length, softmax_scale=cfg["sm_scale"] * cfg["qk_scale_factor"],
        causal=True, window_size=(cfg["window"] - 1, 0) if cfg["window"] else (-1, -1),
        scheduler_metadata=data["scheduler_metadata"], **descale,
    )
    if isinstance(attn, tuple):
        attn = attn[0]
    o = state["o_norm_gate"](attn.reshape(tokens, hq * d).to(torch.bfloat16), gate)
    attn_output = sub._gemm(o, dense["o"])
    ffn_input, stream, router_input = state["attn_boundary"](
        data["stream"], attn_output, branch_dtype=torch.bfloat16, router_dtype=None,
    )
    expert_input = sub._gemm(ffn_input, dense["pooler"])
    logits = torch.mm(ffn_input, state["router_hi_t"], out_dtype=torch.float32)
    logits += torch.mm(ffn_input, state["router_lo_t"], out_dtype=torch.float32)
    topk_weights, topk_ids = state["routing"](None, logits, sub.TOP_K, True)
    expert_norm = state["pre_expert_norm"](expert_input)

    route = state["moe_route"].get(sub._t_bucket(tokens))
    local_ids = (topk_ids - data["local_start"]) % sub.N_EXPERTS
    if route is not None and route[0] == "dg":
        expert_output = sub._experts_dg(
            expert_norm, topk_weights, topk_ids, data["local_start"], state,
        )
    elif route is not None and route[0] == "hybrid":
        expert_output = sub._experts_hybrid(
            expert_norm, topk_weights, topk_ids, data["local_start"], state, route[1], route[2],
        )
    elif route is not None and route[0] == "cu":
        expert_output = sub._experts_cu(
            expert_norm, topk_weights, topk_ids, data["local_start"], state, route[1], route[2],
        )
    elif route is not None and route[0] == "marlin_local":
        expert_output = sub._experts_marlin_local(
            expert_norm, topk_weights, topk_ids, data["local_start"], state,
        )
    elif route is not None and route[0] == "fused":
        expert_output = sub._experts_triton(
            expert_norm, topk_weights, topk_ids, data["local_start"], state, route[1], route[2],
        )
    else:
        expert_output = sub._experts(expert_norm, topk_weights, local_ids, state)
    ffn_output = sub._gemm(expert_output, dense["unpooler"])
    next_attn, final_stream, _ = state["ffn_boundary"](
        stream, ffn_output, branch_dtype=torch.bfloat16,
    )
    torch.cuda.synchronize()

    # Validate that the decomposed pipeline is the exact current path, not a synthetic surrogate.
    full_next, full_stream, full_ids = sub.kernel_fn(data, state)
    torch.cuda.synchronize()
    next_rel = float((next_attn.float() - full_next.float()).norm() /
                     full_next.float().norm().clamp(min=1e-12))
    stream_rel = float((final_stream - full_stream).norm() /
                       full_stream.norm().clamp(min=1e-12))
    ids_equal = bool(torch.equal(topk_ids, full_ids))
    if next_rel > 3e-4 or stream_rel > 3e-4 or not ids_equal:
        raise RuntimeError(
            f"decomposed current path mismatch: next={next_rel:.3e} stream={stream_rel:.3e} "
            f"ids={ids_equal}"
        )

    return {
        "qkv": qkv, "q": q, "k": k, "v": v, "gate": gate, "attn": attn, "o": o,
        "attn_output": attn_output, "ffn_input": ffn_input, "stream": stream,
        "router_input": router_input, "expert_input": expert_input, "logits": logits,
        "topk_weights": topk_weights, "topk_ids": topk_ids, "expert_norm": expert_norm,
        "expert_output": expert_output, "ffn_output": ffn_output, "next_attn": next_attn,
        "final_stream": final_stream, "descale": descale,
        "validation": {"next_rel_l2": next_rel, "stream_rel_l2": stream_rel,
                       "ids_equal": ids_equal},
    }


def profile_case(tokens: int, data: dict[str, Any], state: dict[str, Any], overhead_us: float,
                 flush: torch.Tensor, flush_out: torch.Tensor) -> dict[str, Any]:
    cfg = data["config"]
    hq, hkv, d = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"]
    dense = state["dense"]
    x = materialize_case(data, state)
    print(f"OKC| T={tokens} exact-path validation={x['validation']}", flush=True)

    def kv_store():
        kk = x["k"].reshape(tokens, hkv * d)
        vv = x["v"]
        if cfg["kv_scale"] != 1.0:
            kk, vv = kk / data["k_scale"], vv / data["v_scale"]
        return sub.store_cache(
            kk.to(sub.FP8).view(torch.uint8), vv.to(sub.FP8).view(torch.uint8),
            data["k_cache"].view(-1, hkv * d).view(torch.uint8),
            data["v_cache"].view(-1, hkv * d).view(torch.uint8), data["cache_loc"],
            reserved_skip_index=-1,
        )

    def attention():
        return sub.flash_attn_with_kvcache(
            q=x["q"].view(tokens, hq, d).to(sub.FP8), k_cache=data["k_cache"],
            v_cache=data["v_cache"], page_table=data["page_table"],
            cache_seqlens=data["cache_seqlens"], cu_seqlens_q=data["cu_seqlens_q"],
            max_seqlen_q=cfg["q_len"],
            softmax_scale=cfg["sm_scale"] * cfg["qk_scale_factor"], causal=True,
            window_size=(cfg["window"] - 1, 0) if cfg["window"] else (-1, -1),
            scheduler_metadata=data["scheduler_metadata"], **x["descale"],
        )

    def router_logits():
        out = torch.mm(x["ffn_input"], state["router_hi_t"], out_dtype=torch.float32)
        out += torch.mm(x["ffn_input"], state["router_lo_t"], out_dtype=torch.float32)
        return out

    stages: list[tuple[str, Callable[[], Any], int, int, str]] = []
    stages.append(("qkv_gemm", lambda: sub._gemm(data["attn_input"], dense["qkv_gate"]),
                   *gemm_model(tokens, 8192, 2304)))
    qk_bytes = tokens * (2304 + 1152) * 2 + tokens * 8
    stages.append((
        "qk_norm_rope",
        lambda: state["qk_norm"](x["qkv"], data["positions"], state["cos_sin"]),
        qk_bytes, 0, "minimum q/k read+write bytes; elementwise/rope FLOPs omitted",
    ))
    kv_bytes = tokens * (2 * hkv * d * 2 + 2 * hkv * d + 8)
    stages.append(("kv_quant_store", kv_store, kv_bytes, 0,
                   "BF16 k/v read, FP8 cache write, int64 location read"))
    attn_bytes, attn_flops, attn_desc = attention_model(data)
    stages.append(("attention", attention, attn_bytes, attn_flops, attn_desc))
    norm_gate_bytes = tokens * hq * d * 6
    stages.append((
        "attn_norm_gate",
        lambda: state["o_norm_gate"](
            x["attn"].reshape(tokens, hq * d).to(torch.bfloat16), x["gate"]),
        norm_gate_bytes, 0, "attention+gate BF16 reads and BF16 output; FLOPs omitted",
    ))
    stages.append(("o_gemm", lambda: sub._gemm(x["o"], dense["o"]),
                   *gemm_model(tokens, 1024, 8192)))
    boundary_bytes = tokens * 8192 * 12
    stages.append((
        "attn_boundary",
        lambda: state["attn_boundary"](
            data["stream"], x["attn_output"], branch_dtype=torch.bfloat16, router_dtype=None),
        boundary_bytes, 0, "FP32 stream + BF16 branch read; FP32 stream + BF16 norm output write",
    ))
    stages.append(("pooler_gemm", lambda: sub._gemm(x["ffn_input"], dense["pooler"]),
                   *gemm_model(tokens, 8192, 4096)))
    router_bytes = 2 * (tokens * 8192 * 2 + 8192 * 256 * 2) + tokens * 256 * 12
    router_flops = 4 * tokens * 8192 * 256
    stages.append(("router_logits", router_logits, router_bytes, router_flops,
                   "two BF16-split router GEMMs with FP32 output/accumulate"))
    topk_bytes = tokens * (256 * 4 + 8 * 4 + 8 * 4)
    stages.append((
        "routing_topk",
        lambda: state["routing"](None, x["logits"], sub.TOP_K, True),
        topk_bytes, 0, "FP32 logits read plus top-8 weight/id writes; selection FLOPs omitted",
    ))
    pre_bytes = tokens * 4096 * 4 + 4096 * 2
    stages.append(("pre_expert_norm", lambda: state["pre_expert_norm"](x["expert_input"]),
                   pre_bytes, 0, "BF16 activation read/write plus norm weight; FLOPs omitted"))
    stages.append(("unpooler_gemm", lambda: sub._gemm(x["expert_output"], dense["unpooler"]),
                   *gemm_model(tokens, 4096, 8192)))
    stages.append((
        "ffn_boundary",
        lambda: state["ffn_boundary"](
            x["stream"], x["ffn_output"], branch_dtype=torch.bfloat16),
        boundary_bytes, 0, "FP32 stream + BF16 branch read; FP32 stream + BF16 norm output write",
    ))

    results = []
    for name, fn, compulsory_bytes, flops, model in stages:
        results.append(stage_bench(name, fn, compulsory_bytes, flops, model, overhead_us,
                                   flush, flush_out))

    local = ((x["topk_ids"] - data["local_start"]) % sub.N_EXPERTS) < sub.LOCAL_EXPERTS
    routes = int(local.sum())
    del x
    torch.cuda.empty_cache()
    return {
        "tokens": tokens,
        "case": CASES[tokens],
        "local_start": int(data["local_start"]),
        "local_routes": routes,
        "stages": results,
    }


def project_targets(cases: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_t = {case["tokens"]: {stage["stage"]: stage for stage in case["stages"]} for case in cases}
    names = list(by_t[753])
    projections = []
    for name in names:
        savings = {}
        for tokens, stages in by_t.items():
            raw = stages[name]["headroom_to_floor_us"]
            if name in ("pooler_gemm", "router_logits", "routing_topk"):
                pooler = stages["pooler_gemm"]["median_us"]
                router = stages["router_logits"]["median_us"] + stages["routing_topk"]["median_us"]
                before = max(pooler, router)
                if name == "pooler_gemm":
                    after = max(pooler - raw, router)
                else:
                    after = max(pooler, router - raw)
                raw = max(0.0, before - after)
            savings[tokens] = raw
        ratios = {}
        for load, shapes in H19_LOADS.items():
            old = sum(us * weight for _, us, weight in shapes)
            new = sum((us - savings[tokens]) * weight for tokens, us, weight in shapes)
            ratios[load] = old / new
        gm = math.prod(ratios.values()) ** (1 / len(ratios))
        eligible = name not in {
            "attention", "qkv_gemm", "o_gemm", "pooler_gemm", "router_logits", "unpooler_gemm"
        }
        projections.append({
            "target": name,
            "eligible_glue_or_norm": eligible,
            "saving_us_by_tokens": savings,
            "load_improvement": ratios,
            "projected_geomean_improvement": gm,
        })
    projections.sort(key=lambda row: row["projected_geomean_improvement"], reverse=True)
    for row in projections:
        print(
            f"OKC| target {row['target']:20s} eligible={row['eligible_glue_or_norm']} "
            f"max_score={row['projected_geomean_improvement']:.5f}x "
            f"saving={{{', '.join(f'{k}: {v:.2f}' for k, v in row['saving_us_by_tokens'].items())}}}",
            flush=True,
        )
    return projections


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokens", default="753,3012,16384")
    args = parser.parse_args()
    tokens_list = [int(value) for value in args.tokens.split(",")]
    if tokens_list != [753, 3012, 16384]:
        raise SystemExit("H23 preregistered exact token order is 753,3012,16384")

    current_hash = sha256(PROBLEM / "submission.py")
    e04_hash = sha256(PROBLEM / "dev" / "versions" / "e04_submission.py")
    if current_hash != e04_hash:
        raise SystemExit(f"current/E04 mismatch: {current_hash} != {e04_hash}")
    print(f"OKC| exact current/E04 sha256={current_hash}", flush=True)
    print(
        f"OKC| device={torch.cuda.get_device_name()} nominal_roofs="
        f"{H100_BYTES_S / 1e12:.2f}TB/s,{H100_BF16_FLOPS_S / 1e12:.0f}TFLOP/s",
        flush=True,
    )

    weights = reference.generate_weights(reference.WEIGHTS_SEED, device="cuda")
    state = sub.prepare(weights)
    flush = torch.ones(FLUSH_BYTES, dtype=torch.uint8, device="cuda")
    flush_out = torch.empty((), dtype=torch.int64, device="cuda")
    overhead = graph_overhead(flush, flush_out)
    print(f"OKC| calibrated graph overhead={overhead:.3f}us", flush=True)

    cases = []
    for tokens in tokens_list:
        case = dict(CASES[tokens])
        case.update(reference.case_fields({**case, "seed": 1}, weights))
        data = reference.generate_input(**case, seed=1)
        print(f"OKC| begin T={tokens} case={case}", flush=True)
        cases.append(profile_case(tokens, data, state, overhead, flush, flush_out))
        del data
        torch.cuda.empty_cache()

    projections = project_targets(cases)
    eligible = [row for row in projections if row["eligible_glue_or_norm"]]
    selected = eligible[0] if eligible and eligible[0]["projected_geomean_improvement"] >= 1.02 else None
    print(
        "OKC| H23 " + (f"TARGET {selected['target']}" if selected else "NO >=2% GLUE/NORM TARGET"),
        flush=True,
    )
    result = {
        "experiment": "H23",
        "current_sha256": current_hash,
        "e04_sha256": e04_hash,
        "device": torch.cuda.get_device_name(),
        "nominal_roofs": {"bytes_per_s": H100_BYTES_S, "bf16_flops_per_s": H100_BF16_FLOPS_S},
        "flush_bytes": FLUSH_BYTES,
        "repetitions": REPS,
        "graph_overhead_us": overhead,
        "moe_exclusion": (
            "Expert call from pre-expert-normalized input through expert_output is materialized once "
            "and excluded; router/top-k and pre/post glue remain in scope."
        ),
        "cases": cases,
        "projections": projections,
        "selected_target": selected,
        "limitations": [
            "Isolated cold-L2 stages remove inter-stage cache warmth, so headroom is an upper bound.",
            "Nominal roofline uses optimistic compulsory traffic and omits elementwise FLOP counts.",
            "Sliding representatives do not support selecting the context-dependent attention stage.",
            "Router/pooler projection accounts for their parallel-stream critical path via max().",
        ],
    }
    out = Path("h100_out/h23_prefill_non_moe.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
