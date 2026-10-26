"""H23 fixed gate: lossless five-bit E4M3 scale stream versus exact E04 family M."""

from __future__ import annotations

import importlib.util
import math
import os
import statistics
import sys

import torch


HERE = os.path.dirname(os.path.abspath(__file__))
PROBLEM = os.path.dirname(HERE)
sys.path.insert(0, PROBLEM)
import reference  # noqa: E402
import submission as base  # noqa: E402


candidate_path = os.path.join(HERE, "versions", "h23_scale5.py")
spec = importlib.util.spec_from_file_location("h23_scale5", candidate_path)
h23 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(h23)
base.TUNE = False

LOADS = (1, 16, 32, 8, 128, 256)
SEEDS = (101, 303, 505)
REPS = 24
PERF_GATE = 1.0 / 1.02


class Timer:
    def __init__(self, reps: int = REPS):
        self.reps = reps
        props = torch.cuda.get_device_properties(0)
        l2 = getattr(props, "L2_cache_size", 50 << 20)
        self.flush = torch.ones(max(4 * l2, 256 << 20) // 4, dtype=torch.int32, device="cuda")
        self.flush_out = torch.empty((), dtype=torch.int64, device="cuda")
        tiny = torch.zeros(1, device="cuda")
        one = self.graph(lambda: tiny.add_(1))
        two = self.graph(lambda: (tiny.add_(1), tiny.add_(1)))
        t1 = statistics.median(self.replay(one, 100))
        t2 = statistics.median(self.replay(two, 100))
        self.overhead = 2 * t1 - t2
        print(f"replay overhead {self.overhead:.3f} us", flush=True)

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

    def replay(self, graph, reps):
        events = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(reps)]
        for start, end in events:
            torch.sum(self.flush, 0, out=self.flush_out)
            start.record()
            graph.replay()
            end.record()
        torch.cuda.synchronize()
        return [1000.0 * start.elapsed_time(end) for start, end in events]

    def paired(self, incumbent, candidate):
        incumbent_graph = self.graph(incumbent)
        candidate_graph = self.graph(candidate)
        incumbent_times, candidate_times = [], []
        for rep in range(self.reps):
            order = ((incumbent_graph, incumbent_times), (candidate_graph, candidate_times))
            if rep & 1:
                order = tuple(reversed(order))
            for graph, out in order:
                out.append(self.replay(graph, 1)[0] - self.overhead)
        ratios = [candidate_time / max(incumbent_time, 1e-3)
                  for incumbent_time, candidate_time in zip(incumbent_times, candidate_times)]
        return (statistics.median(incumbent_times), statistics.median(candidate_times),
                statistics.median(ratios))


def codec_report(name: str, scales: torch.Tensor) -> dict:
    hist = torch.bincount(scales.reshape(-1).to(torch.int64), minlength=256).cpu()
    nonzero = [(i, int(v)) for i, v in enumerate(hist.tolist()) if v]
    print(f"{name} scale histogram " + " ".join(f"{i}:{v}" for i, v in nonzero), flush=True)
    codec = h23.pack_scale5(scales)
    decoded = h23.unpack_scale5(codec)
    exact = bool(torch.equal(decoded, scales))
    bad_scalars = int(((scales < 96) | (scales > 126)).sum())
    bad_packets = int(codec["exception_packets"])
    sizes = h23.allocation_bytes(codec)
    common_bytes = sizes["main"] + sizes["masks"]
    original_bytes = scales.numel()
    print(f"{name} codec exact={exact} values={original_bytes} bad_scalars={bad_scalars} "
          f"exception_packets={bad_packets} original={original_bytes} main={sizes['main']} "
          f"mask={sizes['masks']} offset={sizes['offsets']} escape={sizes['exceptions']} "
          f"common_ratio={common_bytes / original_bytes:.6f} "
          f"allocated_ratio={sum(sizes.values()) / original_bytes:.6f}", flush=True)
    del decoded
    if not exact:
        raise RuntimeError(f"{name} scale codec is not byte exact")
    return codec


def make_path(data, state, kernels, codecs, compressed: bool):
    inp = base._prep_inputs(data)
    m = inp[0].shape[0]
    incumbent = state["plans"][base._bucket(m)]["m"]
    nt, r, bps = incumbent[1:]
    plan = ("s5", nt, r, bps)
    token_chunk = 8 * nt
    ndone = base.N_LOCAL * ((m + token_chunk - 1) // token_chunk)
    bufs = base._alloc(m, inp[0].device, ndone)

    def run():
        base._launch_route(state, inp, bufs)
        if compressed:
            h23.launch_merged5(state, kernels, codecs, plan, inp, bufs)
        else:
            base._launch_merged(state, incumbent, inp, bufs)
        base._launch_fin(state, inp, bufs)

    return run, bufs["out"], incumbent, plan


def check_candidate(state, kernels, codecs, bs: int, seed: int) -> None:
    data = reference.generate_input(bs, "ep8", seed=seed)
    incumbent, incumbent_out, incumbent_plan, _ = make_path(data, state, kernels, codecs, False)
    candidate, candidate_out, _, candidate_plan = make_path(data, state, kernels, codecs, True)
    incumbent()
    candidate()
    candidate()
    torch.cuda.synchronize()
    cand = candidate_out.clone()
    inc = incumbent_out.clone()
    ok, message = reference.check_implementation(data, cand, state["weights"])
    denom = inc.float().square().sum().sqrt().clamp_min(1e-12)
    rel = float((cand.float() - inc.float()).square().sum().sqrt() / denom)
    print(f"check bs{bs} seed{seed} {incumbent_plan}->{candidate_plan}: "
          f"{'PASS' if ok else 'FAIL'} {message} candidate_vs_incumbent_rel_l2={rel:.3e}", flush=True)
    if not ok:
        raise RuntimeError(f"candidate correctness failed at bs{bs}: {message}")


def main() -> None:
    weights = reference.generate_weights(reference.WEIGHTS_SEED)
    state = base.prepare(weights)
    if not state.get("mine") or not state.get("merged"):
        raise RuntimeError("incumbent fast path or persistent path unavailable")
    state["pdl"] = False

    codecs = {
        "w13": codec_report("w13", state["w13s"]),
        "w2": codec_report("w2", state["w2s"]),
    }
    kernels = h23.Kernels5()
    print(f"compiled H23 kernels in {kernels.compile_s:.2f}s", flush=True)
    resources = {nt: h23.resource(kernels, nt) for nt in (1, 2)}
    for nt, values in resources.items():
        print(f"resource s5_n{nt}_r1 " + " ".join(f"{key}={value}" for key, value in values.items()), flush=True)
    if any(values["local"] != 0 or values["occupancy"] < 4 for values in resources.values()):
        raise RuntimeError(f"resource gate failed: {resources}")

    check_candidate(state, kernels, codecs, 1, 901)
    check_candidate(state, kernels, codecs, 257, 803)

    timer = Timer()
    load_ratios = []
    for bs in LOADS:
        seed_ratios = []
        incumbent_times, candidate_times = [], []
        for seed in SEEDS:
            data = reference.generate_input(bs, "ep8", seed=seed)
            incumbent, _, incumbent_plan, _ = make_path(data, state, kernels, codecs, False)
            candidate, _, _, candidate_plan = make_path(data, state, kernels, codecs, True)
            incumbent_time, candidate_time, ratio = timer.paired(incumbent, candidate)
            incumbent_times.append(incumbent_time)
            candidate_times.append(candidate_time)
            seed_ratios.append(ratio)
            print(f"bs{bs} seed{seed} {incumbent_plan}={incumbent_time:.3f}us "
                  f"{candidate_plan}={candidate_time:.3f}us candidate/incumbent={ratio:.5f}", flush=True)
        load_ratio = math.exp(statistics.fmean(math.log(value) for value in seed_ratios))
        load_ratios.append(load_ratio)
        print(f"bs{bs} SUMMARY incumbent_mean={statistics.fmean(incumbent_times):.3f}us "
              f"candidate_mean={statistics.fmean(candidate_times):.3f}us geo_ratio={load_ratio:.5f}", flush=True)

    total_ratio = math.exp(statistics.fmean(math.log(value) for value in load_ratios))
    score_multiplier = 1.0 / total_ratio
    passed = total_ratio <= PERF_GATE
    print("SUMMARY load_ratios=" + ",".join(f"{value:.5f}" for value in load_ratios)
          + f" candidate/incumbent_gm={total_ratio:.6f} score_multiplier={score_multiplier:.6f}x "
          + f"gate={PERF_GATE:.6f} {'PASS' if passed else 'FAIL'}", flush=True)
    if not passed:
        raise RuntimeError("H23 performance gate failed; stop without layout/base-range sweep")


if __name__ == "__main__":
    main()
