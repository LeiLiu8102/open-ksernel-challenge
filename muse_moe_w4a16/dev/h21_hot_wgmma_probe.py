#!/usr/bin/env python3
"""H21 fixed hot-expert m64n32 WGMMA stage gate.

Stage ``smoke`` proves the exact m64n32 descriptor, natural-K register-A decode and fragment
mapping on one synthetic tile.  Stage ``full`` runs the pre-registered real-route hybrid gate.
Every invocation is expected to run under tools/h100/run.sh --lock.
"""

from __future__ import annotations

import argparse
import importlib.util
import math
import statistics
import sys
from pathlib import Path

import cupy as cp
import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[2]
PROBLEM = ROOT / "muse_moe_w4a16"
sys.path.insert(0, str(PROBLEM))
import reference  # noqa: E402


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


h21 = _load(PROBLEM / "dev/versions/h21_hot_wgmma.py", "moe_h21_candidate")
base = h21.base

SEEDS = (101, 202, 303, 404, 505)
INCUMBENT = ("b", 4, 2, 2)
GEMM2 = ("b", 2, 1, 4)


class Timer:
    def __init__(self, reps: int = 30):
        self.reps = reps
        props = torch.cuda.get_device_properties(0)
        l2 = getattr(props, "L2_cache_size", 50 << 20)
        self.flush = torch.ones(max(4 * l2, 256 << 20) // 4, dtype=torch.int32, device="cuda")
        self.flush_out = torch.empty((), dtype=torch.int64, device="cuda")
        tiny = torch.zeros(1, device="cuda")
        one = self.graph(lambda: tiny.add_(1))
        two = self.graph(lambda: (tiny.add_(1), tiny.add_(1)))
        t1 = statistics.median(self.replay(one, 80))
        t2 = statistics.median(self.replay(two, 80))
        self.overhead = 2 * t1 - t2
        print(f"OKC| replay_overhead_us={self.overhead:.3f}", flush=True)

    @staticmethod
    def graph(fn):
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
        torch.cuda.synchronize()
        return graph

    def replay(self, graph, reps: int) -> list[float]:
        events = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
                  for _ in range(reps)]
        for start, end in events:
            torch.sum(self.flush, 0, out=self.flush_out)
            start.record()
            graph.replay()
            end.record()
        torch.cuda.synchronize()
        return [1000.0 * start.elapsed_time(end) for start, end in events]

    def paired(self, incumbent, candidate) -> tuple[float, float, float, list[float], list[float]]:
        gi = self.graph(incumbent)
        gc = self.graph(candidate)
        ti: list[float] = []
        tc: list[float] = []
        for rep in range(self.reps):
            order = ((gi, ti), (gc, tc)) if rep % 2 == 0 else ((gc, tc), (gi, ti))
            for graph, out in order:
                out.append(self.replay(graph, 1)[0] - self.overhead)
        ratios = [c / max(i, 1e-3) for i, c in zip(ti, tc)]
        return statistics.median(ti), statistics.median(tc), statistics.median(ratios), ti, tc


def _smoke_source(smoke) -> str:
    source = smoke.CUDA_SRC
    replacements = (
        ("#define NVAL 64", "#define NVAL 32"),
        ("#define ATOM 8192", "#define ATOM 4096"),
        ("#define STAGE 65536", "#define STAGE 32768"),
        ("float acc[32];", "float acc[16];"),
        ("for (int i = 0; i < 32; ++i) acc[i] = 0.f;",
         "for (int i = 0; i < 16; ++i) acc[i] = 0.f;"),
        ("for (int n = 0; n < 8; ++n)", "for (int n = 0; n < 4; ++n)"),
        ("for (int nt = 0; nt < 8; ++nt)", "for (int nt = 0; nt < 4; ++nt)"),
    )
    for old, new in replacements:
        if old not in source:
            raise RuntimeError(f"smoke source anchor missing: {old}")
        source = source.replace(old, new)
    return source.replace("WGMMA", h21._wgmma32_asm())


def run_smoke() -> None:
    smoke = _load(ROOT / "muse_prefill_layer/dev/wgmma_nvfp4_smoke.py", "h21_smoke_source")
    source = _smoke_source(smoke)
    module = cp.RawModule(code=source, options=("--std=c++17", "-arch=sm_90a"))
    kw = module.get_function("wgmma_nvfp4")
    km = module.get_function("mma_nvfp4")
    smem = 2 * 32768
    for fn in (kw, km):
        fn.max_dynamic_shared_size_bytes = smem

    gen = torch.Generator(device="cuda").manual_seed(20261024)
    codes = torch.randint(0, 16, (1, 64, 4096), dtype=torch.uint8,
                          device="cuda", generator=gen)
    choices = torch.tensor((0.25, 0.5, 1.0, 2.0), dtype=torch.float32, device="cuda")
    pick = torch.randint(0, choices.numel(), (1, 64, 256), dtype=torch.long,
                         device="cuda", generator=gen)
    scale_f = choices[pick]
    sf = scale_f.to(torch.float8_e4m3fn).view(torch.uint8).contiguous()
    q = smoke.pack_codes_natural(codes)
    gs = torch.tensor((0.875,), dtype=torch.float32, device="cuda")
    x = (torch.randn((1, 32, 4096), dtype=torch.float32, device="cuda", generator=gen) / 8).to(
        torch.bfloat16
    )
    out_w = torch.empty((1, 64, 32), dtype=torch.float32, device="cuda")
    out_m = torch.empty_like(out_w)
    ptr = lambda tensor: np.uint64(tensor.data_ptr())
    args_w = (ptr(q), ptr(sf), ptr(gs), ptr(x), ptr(out_w), np.int32(1), np.int32(1))
    args_m = (ptr(q), ptr(sf), ptr(gs), ptr(x), ptr(out_m), np.int32(1), np.int32(1))
    with cp.cuda.ExternalStream(torch.cuda.current_stream().cuda_stream):
        kw((1,), (128,), args_w, shared_mem=smem)
        km((1,), (128,), args_m, shared_mem=smem)
    first = out_w.clone()
    with cp.cuda.ExternalStream(torch.cuda.current_stream().cuda_stream):
        kw((1,), (128,), args_w, shared_mem=smem)
    second = out_w.clone()
    torch.cuda.synchronize()

    e2m1 = torch.tensor((0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
                         -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0),
                        dtype=torch.float32, device="cuda")
    scales = sf.view(torch.float8_e4m3fn).float().repeat_interleave(16, dim=-1)
    w_bf16 = (e2m1[codes.long()] * scales).to(torch.bfloat16)
    ref = (w_bf16[0].float() @ x[0].float().T) * gs[0]
    rel = lambda a, b: float((a.float() - b.float()).norm() / b.float().norm())
    err_ref = rel(second[0], ref)
    err_pair = rel(second, out_m)
    repeat = bool(torch.equal(first, second))
    attrs = {
        "regs": int(kw.attributes.get("num_regs", kw.num_regs)),
        "local": int(kw.attributes.get("local_size_bytes", -1)),
        "static_smem": int(kw.attributes.get("shared_size_bytes", -1)),
        "dynamic_smem": smem,
    }
    print(f"OKC| smoke attrs={attrs}", flush=True)
    print(f"OKC| smoke ref_rel_l2={err_ref:.3e} mma_pair_rel_l2={err_pair:.3e} "
          f"repeat_exact={repeat}", flush=True)
    passed = err_ref <= 3e-3 and err_pair <= 1e-5 and repeat and attrs["local"] == 0
    print(f"OKC| smoke {'PASSED' if passed else 'FAILED'}", flush=True)
    if not passed:
        raise SystemExit(2)


def _route_counts(data) -> torch.Tensor:
    ids = data["topk_ids"].long()
    local = ids[(ids >= 0) & (ids < base.N_LOCAL)]
    return torch.bincount(local, minlength=base.N_LOCAL)


def _chunk_stats(counts: torch.Tensor) -> tuple[int, int, int, int]:
    values = counts.cpu().tolist()
    incumbent_chunks = sum((c + 15) // 16 for c in values)
    cold_chunks = sum(1 for c in values if 0 < c <= 16)
    hot_chunks = sum((c + 31) // 32 for c in values if c > 16)
    padded_slots = 16 * cold_chunks + 32 * hot_chunks
    return incumbent_chunks, cold_chunks, hot_chunks, padded_slots


def _candidate_g1(state, kernels, natural_q, natural_sf, inp, bufs) -> None:
    kernels.launch_candidate(state, natural_q, natural_sf, inp, bufs)


def _check_case(state, kernels, natural_q, natural_sf, weights, bs: int, seed: int) -> bool:
    data = reference.generate_input(bs, "ep8", seed=seed)
    inp = base._prep_inputs(data)
    bufs = base._alloc(bs, inp[0].device)
    base._launch_route(state, inp, bufs)
    _candidate_g1(state, kernels, natural_q, natural_sf, inp, bufs)
    first = bufs["inter"].clone()
    _candidate_g1(state, kernels, natural_q, natural_sf, inp, bufs)
    second = bufs["inter"].clone()
    torch.cuda.synchronize()
    ids = data["topk_ids"].flatten()
    valid = (ids >= 0) & (ids < base.N_LOCAL)
    repeat = bool(torch.equal(first[valid], second[valid]))

    incumbent = base._alloc(bs, inp[0].device)
    base._launch_route(state, inp, incumbent)
    base._launch_gemm(state, 1, INCUMBENT, inp, incumbent)
    torch.cuda.synchronize()
    denom = incumbent["inter"][valid].float().norm().clamp(min=1e-12)
    pair_err = float((second[valid].float() - incumbent["inter"][valid].float()).norm() / denom)

    def full_candidate():
        base._launch_route(state, inp, bufs)
        _candidate_g1(state, kernels, natural_q, natural_sf, inp, bufs)
        base._launch_gemm(state, 2, GEMM2, inp, bufs)
        base._launch_fin(state, inp, bufs)

    full_candidate()
    out1 = bufs["out"].clone()
    full_candidate()
    out2 = bufs["out"].clone()
    torch.cuda.synchronize()
    ok, msg = reference.check_implementation(data, out2, weights)
    counts = _route_counts(data)
    chunks = _chunk_stats(counts)
    print(f"OKC| check bs={bs} seed={seed} counts={counts.cpu().tolist()} chunks={chunks} "
          f"g1_repeat_exact={repeat} g1_vs_b422_rel_l2={pair_err:.3e} "
          f"full_repeat_max={float((out1.float() - out2.float()).abs().max()):.3e} "
          f"official={'PASS' if ok else 'FAIL'} {msg}", flush=True)
    return ok and repeat and pair_err <= 5e-3


def run_full() -> None:
    weights = reference.generate_weights(reference.WEIGHTS_SEED)
    state, kernels, natural_q, natural_sf = h21.prepare(weights)
    attrs = kernels.attrs(kernels.hot)
    cold_attrs = kernels.attrs(kernels.cold)
    hot_occ = kernels.occupancy(kernels.hot, h21.THREADS, h21.HOT_SMEM_BYTES)
    cold_occ = kernels.occupancy(kernels.cold, 128, h21.COLD_SMEM_BYTES)
    incumbent_fn = state["k"].fn[base._kname(1, INCUMBENT)]
    incumbent_attrs = {
        "regs": incumbent_fn.num_regs,
        "local": incumbent_fn.local_size_bytes,
        "smem": base._smem_bytes(INCUMBENT),
        "occupancy": state["k"].occupancy(base._kname(1, INCUMBENT), base._smem_bytes(INCUMBENT)),
    }
    min_resident, resident = kernels.actual_residency(state["sms"])
    hist = {v: resident.count(v) for v in sorted(set(resident))}
    print(f"OKC| attrs hot={attrs} occupancy={hot_occ} smem={h21.HOT_SMEM_BYTES}", flush=True)
    print(f"OKC| attrs cold={cold_attrs} occupancy={cold_occ} smem={h21.COLD_SMEM_BYTES}", flush=True)
    print(f"OKC| attrs incumbent_b422={incumbent_attrs}", flush=True)
    print(f"OKC| actual_residency min={min_resident} histogram={hist}", flush=True)

    resources_ok = (
        attrs["local_size_bytes"] == 0
        and h21.HOT_SMEM_BYTES <= 70 * 1024
        and hot_occ >= 2
        and min_resident >= 2
    )
    correctness_ok = _check_case(state, kernels, natural_q, natural_sf, weights, 257, 803)
    correctness_ok &= _check_case(state, kernels, natural_q, natural_sf, weights, 256, 505)
    if not resources_ok or not correctness_ok:
        print(f"OKC| pre_timing FAILED resources={resources_ok} correctness={correctness_ok}", flush=True)
        raise SystemExit(3)

    timer = Timer(reps=30)
    incumbent_times: list[float] = []
    candidate_times: list[float] = []
    paired_ratios: list[float] = []
    for seed in SEEDS:
        data = reference.generate_input(256, "ep8", seed=seed)
        inp = base._prep_inputs(data)
        bi = base._alloc(256, inp[0].device)
        bc = base._alloc(256, inp[0].device)
        base._launch_route(state, inp, bi)
        base._launch_route(state, inp, bc)
        torch.cuda.synchronize()

        incumbent = lambda: base._launch_gemm(state, 1, INCUMBENT, inp, bi)
        candidate = lambda: _candidate_g1(state, kernels, natural_q, natural_sf, inp, bc)
        ti, tc, ratio, samples_i, samples_c = timer.paired(incumbent, candidate)
        incumbent_times.append(ti)
        candidate_times.append(tc)
        paired_ratios.append(ratio)
        counts = _route_counts(data)
        chunks = _chunk_stats(counts)
        print(f"OKC| seed={seed} active={int((counts > 0).sum())} max={int(counts.max())} "
              f"counts={counts.cpu().tolist()} chunks={chunks} b422_us={ti:.3f} "
              f"candidate_us={tc:.3f} paired_ratio={ratio:.5f} "
              f"p10_p90_candidate=({np.percentile(samples_c, 10):.3f},{np.percentile(samples_c, 90):.3f})",
              flush=True)
        del bi, bc, data, inp, samples_i, samples_c

    candidate_gm = math.exp(statistics.fmean(math.log(v) for v in candidate_times))
    incumbent_gm = math.exp(statistics.fmean(math.log(v) for v in incumbent_times))
    ratio_gm = math.exp(statistics.fmean(math.log(v) for v in paired_ratios))
    passed = candidate_gm <= 185.0 and ratio_gm <= 0.86
    print(f"OKC| SUMMARY b422_gm_us={incumbent_gm:.3f} candidate_gm_us={candidate_gm:.3f} "
          f"paired_ratio_gm={ratio_gm:.5f} stage_gate={'PASS' if passed else 'FAIL'}", flush=True)
    if not passed:
        raise SystemExit(4)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("smoke", "full"), required=True)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required")
    if args.phase == "smoke":
        run_smoke()
    else:
        run_full()


if __name__ == "__main__":
    main()
