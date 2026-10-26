#!/usr/bin/env python3
"""H31: overlap the disjoint hot-DG and cold-CUDA halves of the hybrid MoE.

This is a stage-only architecture gate and does not modify the submission.  It
reconstructs H27's deterministic load-only router proxy, then compares the exact
current serial ``_experts_hybrid`` against one fixed schedule: the cold CUDA
branch runs on ``state["dq_stream"]`` while the unchanged hot DG branch runs on
the calling stream, and the calling stream waits immediately before the
unchanged hybrid finalizer.

The probe is the smallest faithful traffic/synchronization gate for this
schedule.  Both branches execute their production kernels and iteration counts;
only full-layer integration and a second turn-4 shape are intentionally left to
a separately preregistered follow-up.
"""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import statistics
import sys
import time
from typing import Any, Callable

import torch


PROBLEM = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROBLEM))


def load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


reference = load(PROBLEM / "reference.py", "h31_reference")
sub = load(PROBLEM / "submission.py", "h31_submission")
sub.BENCH = False

# Public scored metadata plus the recoverable router_load targets.  As in H27,
# this is deliberately a load-only proxy: router_distinct and the judge's
# per-run seed are unavailable, so the script never claims official parity.
CASES = [
    {"seed": 1001, "load": "turn 1", "batch": 1, "ctx": 80000, "layer": "sliding",
     "q_len": 753, "page": 1, "dist": "soft", "weight": 46, "router_load": 1358},
    {"seed": 1002, "load": "turn 1", "batch": 1, "ctx": 80000, "layer": "full",
     "q_len": 753, "page": 1, "dist": "soft", "weight": 16, "router_load": 1314},
    {"seed": 1003, "load": "turn 4", "batch": 4, "ctx": 80000, "layer": "sliding",
     "q_len": 753, "page": 1, "dist": "soft", "weight": 46, "router_load": 5543},
    {"seed": 1004, "load": "turn 4", "batch": 4, "ctx": 80000, "layer": "full",
     "q_len": 753, "page": 1, "dist": "soft", "weight": 16, "router_load": 5330},
    {"seed": 1006, "load": "first turn", "batch": 1, "ctx": 0, "layer": "full",
     "q_len": 16384, "page": 1, "dist": "soft", "weight": 16, "router_load": 30420},
    {"seed": 1007, "load": "first turn", "batch": 1, "ctx": 32768, "layer": "sliding",
     "q_len": 16384, "page": 1, "dist": "soft", "weight": 138, "router_load": 30498},
    {"seed": 1008, "load": "first turn", "batch": 1, "ctx": 32768, "layer": "full",
     "q_len": 16384, "page": 1, "dist": "soft", "weight": 16, "router_load": 30002},
    {"seed": 1010, "load": "first turn", "batch": 1, "ctx": 65536, "layer": "full",
     "q_len": 16384, "page": 1, "dist": "soft", "weight": 16, "router_load": 28878},
]

SEARCH_SEED = 20261024
CASE_INDEX = 2
SPEC = (6, 2, 8, 1)
TAU = 512
REPS = 15
REL_GATE = 1e-6
REF_GATE = 1e-2
ABS_SAVING_GATE_US = 180.0
SPEEDUP_GATE = 1.15


def dual_stream_hybrid(
    x: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    local_start: torch.Tensor,
    state: dict[str, Any],
) -> torch.Tensor:
    """The exact current hybrid computation with only the two branch streams changed."""
    tb, cu = state["tbank"], state["cu"]
    tokens = x.shape[0]
    cap = tokens * sub.TOP_K
    dev = x.device
    ids = topk_ids.to(torch.int32).contiguous()
    tw = topk_weights.to(torch.float32).contiguous()
    order, off, slot_ids = sub._route_prep_triton(ids, local_start, tb)

    cnt = torch.empty(sub.LOCAL_EXPERTS, dtype=torch.int32, device=dev)
    routes = torch.empty(sub.LOCAL_EXPERTS * tokens, dtype=torch.int32, device=dev)
    order_big = torch.empty((cap,), dtype=torch.int32, device=dev)
    off_big = torch.empty((sub.LOCAL_EXPERTS + 1,), dtype=torch.int32, device=dev)
    sub._hybrid_split_kernel[(sub.LOCAL_EXPERTS,)](
        order,
        off,
        cnt,
        routes,
        order_big,
        off_big,
        tokens,
        TAU=TAU,
        NUM_E=sub.LOCAL_EXPERTS,
        CH=1024,
        num_warps=4,
    )

    # Allocate and initialize all cross-stream storage on the calling stream.
    # The side-stream wait below makes the split results and ss zero visible to
    # the unchanged CUDA branch before it starts.
    ss = torch.zeros((cap,), dtype=torch.float32, device=dev)
    inter_cu = torch.empty((cap, sub.D_EXPERT), dtype=torch.bfloat16, device=dev)
    y_cu = torch.empty((cap, sub.D_EXPERT), dtype=torch.float32, device=dev)
    main_stream = torch.cuda.current_stream()
    side_stream = state["dq_stream"]
    side_stream.wait_stream(main_stream)

    # Cold experts: exact current family-B kernels and production loop count.
    with torch.cuda.stream(side_stream):
        kernel = cu["k"]
        for mode, packed, scales, global_scales, src, ntiles in (
            (1, cu["w13q"], cu["w13s"], cu["g13"], x, 512),
            (2, cu["w2q"], cu["w2s"], cu["g2"], inter_cu, 256),
        ):
            nt, repeat, warps, ctas_per_sm = SPEC
            kernel.launch(
                f"gb{mode}_n{nt}_r{repeat}_w{warps}",
                cu["sms"] * ctas_per_sm,
                32 * warps,
                (
                    sub._p(packed),
                    sub._p(scales),
                    sub._p(global_scales),
                    sub._p(src),
                    sub._p(cnt),
                    sub._p(routes),
                    sub._i(tokens),
                    sub._i(ntiles),
                    sub._p(inter_cu),
                    sub._p(y_cu),
                    sub._p(ss),
                    sub._p(cu["nw1"]),
                ),
                sub._cu_smem(nt),
            )

    # Hot experts: exact current routed-only dequant, gather, two grouped GEMMs
    # and SiLU on the calling stream.
    w13, w2 = sub._dequant_bank(state, off_big)
    gathered = torch.empty((cap, sub.D_EXPERT), dtype=torch.bfloat16, device=dev)
    inv = torch.empty((cap,), dtype=torch.int32, device=dev)
    br, bc, warps = sub.GATHER_TILE
    sub._gather_kernel[(sub.triton.cdiv(cap, br), sub.D_EXPERT // bc)](
        x,
        order_big,
        off_big,
        gathered,
        inv,
        K=sub.D_EXPERT,
        NUM_E=sub.LOCAL_EXPERTS,
        TOPK=sub.TOP_K,
        BR=br,
        BC=bc,
        num_warps=warps,
    )
    ends = off_big[1:]
    hidden = torch._grouped_mm(gathered, w13.transpose(1, 2), offs=ends)
    inter_dg = torch.empty((cap, sub.D_EXPERT), dtype=torch.bfloat16, device=dev)
    br, bc, warps = sub.SILU_TILE
    sub._silu_kernel[(sub.triton.cdiv(cap, br), sub.D_EXPERT // bc)](
        hidden,
        tb["w13_gs"],
        off_big,
        inter_dg,
        N=sub.D_EXPERT,
        NUM_E=sub.LOCAL_EXPERTS,
        BR=br,
        BC=bc,
        num_warps=warps,
    )
    y_dg = torch._grouped_mm(inter_dg, w2.transpose(1, 2), offs=ends)

    # The only cross-branch join.  The unchanged finalizer reads both outputs.
    main_stream.wait_stream(side_stream)
    out = torch.empty((tokens, sub.D_EXPERT), dtype=torch.bfloat16, device=dev)
    sub._hybrid_finalize_kernel[(tokens,)](
        slot_ids,
        tw,
        off,
        inv,
        y_dg,
        tb["w2_gs"],
        y_cu,
        ss,
        state["post_expert_w"],
        out,
        sub.POST_NORM_EPS,
        H=sub.D_EXPERT,
        TOPK=sub.TOP_K,
        TAU=TAU,
        num_warps=8,
    )
    return out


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


def replay_us(graph_obj: torch.cuda.CUDAGraph, flush: torch.Tensor, flush_out: torch.Tensor) -> float:
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    torch.sum(flush, 0, out=flush_out)
    begin.record()
    graph_obj.replay()
    end.record()
    end.synchronize()
    return 1000.0 * begin.elapsed_time(end)


def graph_overhead(flush: torch.Tensor, flush_out: torch.Tensor) -> float:
    tiny = torch.zeros(1, device="cuda")
    one, keep_one = graph(lambda: tiny.add_(1))
    two, keep_two = graph(lambda: (tiny.add_(1), tiny.add_(1)))
    one_us = statistics.median(replay_us(one, flush, flush_out) for _ in range(30))
    two_us = statistics.median(replay_us(two, flush, flush_out) for _ in range(30))
    del one, two, keep_one, keep_two, tiny
    return 2.0 * one_us - two_us


def kernel_attrs(fn: Any) -> dict[str, int]:
    return {
        "num_regs": int(fn.num_regs),
        "local_size_bytes": int(fn.local_size_bytes),
        "max_dynamic_shared_size_bytes": int(fn.max_dynamic_shared_size_bytes),
    }


def traffic_model(counts: list[int], state: dict[str, Any]) -> dict[str, int]:
    """Exact fixed-route branch counts and compulsory packed/dequant traffic."""
    hot = [count for count in counts if count >= TAU]
    cold = [count for count in counts if 0 < count < TAU]
    hot_experts = len(hot)
    cold_chunks = sum((count + 47) // 48 for count in cold)  # SPEC NT=6 -> 48 routes/pass.

    tb = state["tbank"]
    hot_source_per_expert = sum(
        tensor.numel() * tensor.element_size() // sub.LOCAL_EXPERTS
        for tensor in (tb["w13_v4"], tb["w13_sf"], tb["w2_v4"], tb["w2_sf"])
    )
    # The routed-only dequant writes exact BF16 banks for each selected expert.
    hot_dequant_store_per_expert = (2 * sub.D_EXPERT + sub.D_EXPERT) * sub.D_EXPERT * 2

    cu = state["cu"]
    cold_source_per_chunk = sum(
        tensor.numel() * tensor.element_size() // sub.LOCAL_EXPERTS
        for tensor in (cu["w13q"], cu["w13s"], cu["w2q"], cu["w2s"])
    )
    return {
        "hot_experts": hot_experts,
        "hot_routes": sum(hot),
        "cold_experts": len(cold),
        "cold_routes": sum(cold),
        "cold_48_route_chunks": cold_chunks,
        "hot_dequant_source_bytes": hot_experts * hot_source_per_expert,
        "hot_dequant_store_bytes": hot_experts * hot_dequant_store_per_expert,
        "cold_packed_weight_source_bytes": cold_chunks * cold_source_per_chunk,
        "explicit_cross_stream_handoffs": 2,
    }


def main() -> None:
    t0 = time.perf_counter()
    provisional = reference.generate_weights(reference.WEIGHTS_SEED, device="cuda")
    torch.cuda.synchronize()
    weights_seconds = time.perf_counter() - t0

    t0 = time.perf_counter()
    fields = reference.weights_fields(provisional, CASES, SEARCH_SEED)
    torch.cuda.synchronize()
    search_seconds = time.perf_counter() - t0
    if "router_seed" not in fields:
        raise RuntimeError(f"weights_fields did not select a router: {fields}")
    selected_seed = int(fields["router_seed"])
    del provisional
    torch.cuda.empty_cache()

    weights = reference.generate_weights(reference.WEIGHTS_SEED, device="cuda", router_seed=selected_seed)
    state = sub.prepare(weights)
    if state["cu"] is None:
        raise RuntimeError("current CUDA MoE path is unavailable")

    case = dict(CASES[CASE_INDEX])
    case.update(reference.case_fields(case, weights))
    data = reference.generate_input(**case)
    front = reference.ref_front(data, weights)
    ids = front["biased"].topk(reference.TOP_K, dim=-1).indices.to(torch.int32).contiguous()
    picked = front["scores"].gather(1, ids.long())
    topk_weights = (
        picked / (picked.sum(-1, keepdim=True) + reference.ROUTE_EPS) * reference.ROUTE_SCALE
    ).contiguous()
    start = data["local_start"]
    expert_input = sub._gemm(front["h"].to(torch.bfloat16), state["dense"]["pooler"])
    x = state["pre_expert_norm"](expert_input).contiguous()

    local_ids = ((ids - start) % reference.N_EXPERTS).to(torch.int32)
    local = local_ids < reference.LOCAL_EXPERTS
    counts_tensor = torch.bincount(local_ids[local].long(), minlength=reference.LOCAL_EXPERTS)
    counts = [int(value) for value in counts_tensor.cpu().tolist()]
    traffic = traffic_model(counts, state)
    print(
        f"OKC| proxy router_seed={selected_seed} local_start={int(start.item())} "
        f"routes={sum(counts)} counts={sorted(counts, reverse=True)}",
        flush=True,
    )
    print(f"OKC| traffic={json.dumps(traffic, sort_keys=True)}", flush=True)

    serial_fn = lambda: sub._experts_hybrid(x, topk_weights, ids, start, state, SPEC, TAU)
    dual_fn = lambda: dual_stream_hybrid(x, topk_weights, ids, start, state)
    serial = serial_fn()
    dual_a = dual_fn()
    dual_b = dual_fn()
    torch.cuda.synchronize()

    finite = bool(torch.isfinite(serial.float()).all() and torch.isfinite(dual_a.float()).all())
    repeat = bool(torch.equal(dual_a, dual_b))
    rel_serial = float((dual_a.float() - serial.float()).norm() / serial.float().norm().clamp(min=1e-12))
    max_abs = float((dual_a.float() - serial.float()).abs().max())
    sample_tokens = torch.arange(0, x.shape[0], max(1, x.shape[0] // 12), device="cuda")[:12]
    expected = sub._ref_tokens(x, local_ids, topk_weights, weights, state["post_expert_w"], sample_tokens)
    rel_reference = sub._rel(dual_a[sample_tokens], expected)
    print(
        f"OKC| correctness finite={finite} repeat={repeat} rel_serial={rel_serial:.3e} "
        f"max_abs={max_abs:.3e} sampled_rel_reference={rel_reference:.3e}",
        flush=True,
    )

    cu_kernel = state["cu"]["k"]
    attrs = {
        "gb1_n6_r2_w8": kernel_attrs(cu_kernel.fn["gb1_n6_r2_w8"]),
        "gb2_n6_r2_w8": kernel_attrs(cu_kernel.fn["gb2_n6_r2_w8"]),
        "dynamic_shared_bytes": sub._cu_smem(SPEC[0]),
        "threads_per_cta": 32 * SPEC[2],
        "ctas_per_sm": SPEC[3],
    }
    resources_ok = all(attrs[name]["local_size_bytes"] == 0 for name in ("gb1_n6_r2_w8", "gb2_n6_r2_w8"))
    print(f"OKC| resources={json.dumps(attrs, sort_keys=True)}", flush=True)

    flush = torch.ones(128 << 20, dtype=torch.int32, device="cuda")  # 512 MiB, larger than H100 L2.
    flush_out = torch.empty((), dtype=torch.int64, device="cuda")
    overhead_us = graph_overhead(flush, flush_out)
    serial_graph, keep_serial = graph(serial_fn)
    dual_graph, keep_dual = graph(dual_fn)
    serial_samples: list[float] = []
    dual_samples: list[float] = []
    paired_speedups: list[float] = []
    paired_savings: list[float] = []
    for rep in range(REPS):
        if rep % 2 == 0:
            candidate_us = replay_us(dual_graph, flush, flush_out) - overhead_us
            incumbent_us = replay_us(serial_graph, flush, flush_out) - overhead_us
        else:
            incumbent_us = replay_us(serial_graph, flush, flush_out) - overhead_us
            candidate_us = replay_us(dual_graph, flush, flush_out) - overhead_us
        incumbent_us = max(0.0, incumbent_us)
        candidate_us = max(0.0, candidate_us)
        serial_samples.append(incumbent_us)
        dual_samples.append(candidate_us)
        paired_speedups.append(incumbent_us / max(candidate_us, 1e-6))
        paired_savings.append(incumbent_us - candidate_us)

    serial_us = statistics.median(serial_samples)
    dual_us = statistics.median(dual_samples)
    paired_speedup = statistics.median(paired_speedups)
    paired_saving_us = statistics.median(paired_savings)
    print(
        f"OKC| timing overhead={overhead_us:.2f}us serial={serial_us:.2f}us "
        f"dual={dual_us:.2f}us paired_speedup={paired_speedup:.4f}x "
        f"paired_saving={paired_saving_us:.2f}us",
        flush=True,
    )
    print(f"OKC| serial_samples={[round(value, 2) for value in serial_samples]}", flush=True)
    print(f"OKC| dual_samples={[round(value, 2) for value in dual_samples]}", flush=True)

    correct = finite and repeat and rel_serial <= REL_GATE and rel_reference <= REF_GATE
    fast = paired_saving_us >= ABS_SAVING_GATE_US and paired_speedup >= SPEEDUP_GATE
    passed = correct and resources_ok and fast
    result = {
        "experiment": "H31",
        "stage": "A complete hybrid-stage traffic/synchronization gate",
        "proxy": "partial load-only TASK-metadata proxy; not official router parity",
        "limitations": [
            "router_distinct targets are unavailable",
            "public case seeds are not mixed with the judge's unknown per-run seed",
            "full-layer and second turn-4 shape integration are reserved for a separately preregistered H32",
        ],
        "weights_seed": reference.WEIGHTS_SEED,
        "search_seed": SEARCH_SEED,
        "selected_router_seed": selected_seed,
        "weights_seconds": weights_seconds,
        "weights_fields_seconds": search_seconds,
        "case": case,
        "spec": SPEC,
        "tau": TAU,
        "counts": counts,
        "traffic": traffic,
        "correctness": {
            "finite": finite,
            "bitwise_repeat": repeat,
            "rel_l2_vs_serial": rel_serial,
            "max_abs_vs_serial": max_abs,
            "sampled_rel_l2_vs_fp32": rel_reference,
        },
        "resources": attrs,
        "resources_ok": resources_ok,
        "timing": {
            "graph_overhead_us": overhead_us,
            "serial_median_us": serial_us,
            "dual_median_us": dual_us,
            "paired_speedup": paired_speedup,
            "paired_saving_us": paired_saving_us,
            "serial_samples_us": serial_samples,
            "dual_samples_us": dual_samples,
            "paired_speedups": paired_speedups,
            "paired_savings_us": paired_savings,
        },
        "gates": {
            "rel_l2_vs_serial_max": REL_GATE,
            "sampled_rel_l2_vs_fp32_max": REF_GATE,
            "paired_saving_us_min": ABS_SAVING_GATE_US,
            "paired_speedup_min": SPEEDUP_GATE,
        },
        "passed": passed,
    }
    out_path = Path("h100_out/h31_dual_stream_hybrid.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(
        f"OKC| H31 {'PASSED' if passed else 'FAILED'} correct={correct} "
        f"resources={resources_ok} fast={fast}",
        flush=True,
    )

    # Retain graph-owned allocations through the final replay and report write.
    del keep_serial, keep_dual
    if not passed:
        raise SystemExit(3)


if __name__ == "__main__":
    main()
