"""H17: contiguous persistent consumers with L1 weight reuse at bs256."""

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


candidate_path = os.environ.get("SUB", os.path.join(PROBLEM, "dev/versions/h17_contiguous_l1.py"))
spec = importlib.util.spec_from_file_location("h17_candidate", candidate_path)
sub = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sub)
sub.TUNE = False

SEEDS = (101, 202, 303, 404, 505)
INCUMBENT = ("m", 2, 1, 4)
BASE_STAGE = ("b", 2, 1, 4)
CANDIDATES = {
    "d214": ("d", 2, 1, 4),
    "d212": ("d", 2, 1, 2),
}


class Timer:
    def __init__(self, reps=30):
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
        gi = self.graph(incumbent)
        gc = self.graph(candidate)
        ti, tc = [], []
        for rep in range(self.reps):
            order = ((gi, ti), (gc, tc)) if rep % 2 == 0 else ((gc, tc), (gi, ti))
            for graph, out in order:
                out.append(self.replay(graph, 1)[0] - self.overhead)
        ratios = [c / max(i, 1e-3) for i, c in zip(ti, tc)]
        return statistics.median(ti), statistics.median(tc), statistics.median(ratios)


def check(state, bs, seed, plan):
    data = reference.generate_input(bs, "ep8", seed=seed)
    out = sub._run_mine(data, state, {"g1": plan, "g2": plan})
    out = sub._run_mine(data, state, {"g1": plan, "g2": plan})
    ok, message = reference.check_implementation(data, out, state["weights"])
    print(f"check bs{bs} seed{seed} {plan}: {'PASS' if ok else 'FAIL'} {message}", flush=True)
    if not ok:
        raise RuntimeError(f"correctness failed for bs{bs}: {message}")


def make_stage(data, state, mode, stage_spec):
    inp = sub._prep_inputs(data)
    bufs = sub._alloc(inp[0].shape[0], inp[0].device)
    sub._launch_route(state, inp, bufs)
    if mode == 2:
        sub._launch_gemm(state, 1, BASE_STAGE, inp, bufs)
    torch.cuda.synchronize()
    return lambda: sub._launch_gemm(state, mode, stage_spec, inp, bufs)


def make_full(data, state, plan):
    inp = sub._prep_inputs(data)
    m = inp[0].shape[0]
    if plan[0] == "m":
        tm = 8 * plan[1]
        bufs = sub._alloc(m, inp[0].device, sub.N_LOCAL * ((m + tm - 1) // tm))

        def run():
            sub._launch_route(state, inp, bufs)
            sub._launch_merged(state, plan, inp, bufs)
            sub._launch_fin(state, inp, bufs)
    else:
        bufs = sub._alloc(m, inp[0].device)

        def run():
            sub._launch_route(state, inp, bufs)
            sub._launch_gemm(state, 1, plan, inp, bufs)
            sub._launch_gemm(state, 2, plan, inp, bufs)
            sub._launch_fin(state, inp, bufs)
    return run


def main():
    weights = reference.generate_weights(reference.WEIGHTS_SEED)
    state = sub.prepare(weights)
    if not state.get("mine") or not state.get("merged"):
        raise RuntimeError("candidate fast path or persistent path unavailable")
    state["pdl"] = False

    smem = sub._smem_bytes(BASE_STAGE)
    for label, prefix in (("b214", "gb"), ("d214", "gd")):
        for mode in (1, 2):
            kernel = f"{prefix}{mode}_n2_r1"
            fn = state["k"].fn[kernel]
            occupancy = state["k"].occupancy(kernel, smem)
            print(f"{label}.g{mode}: smem={smem} occupancy={occupancy} regs={fn.num_regs} "
                  f"local={fn.local_size_bytes}", flush=True)

    check(state, 257, 817, CANDIDATES["d214"])
    check(state, 256, 818, CANDIDATES["d212"])

    timer = Timer(reps=30)
    stage_data = reference.generate_input(256, "ep8", seed=505)
    for mode in (1, 2):
        incumbent_stage = make_stage(stage_data, state, mode, BASE_STAGE)
        for label, plan in CANDIDATES.items():
            candidate_stage = make_stage(stage_data, state, mode, plan)
            ti, tc, ratio = timer.paired(incumbent_stage, candidate_stage)
            print(f"STAGE g{mode} {label}: b214={ti:.3f}us candidate={tc:.3f}us ratio={ratio:.4f}", flush=True)

    ratios = {label: [] for label in CANDIDATES}
    incumbent_times = {label: [] for label in CANDIDATES}
    candidate_times = {label: [] for label in CANDIDATES}
    for seed in SEEDS:
        data = reference.generate_input(256, "ep8", seed=seed)
        ids = data["topk_ids"].long()
        local_ids = ids[(ids >= 0) & (ids < 32)]
        counts = torch.bincount(local_ids, minlength=32)
        incumbent = make_full(data, state, INCUMBENT)
        line = []
        for label, plan in CANDIDATES.items():
            candidate = make_full(data, state, plan)
            ti, tc, ratio = timer.paired(incumbent, candidate)
            incumbent_times[label].append(ti)
            candidate_times[label].append(tc)
            ratios[label].append(ratio)
            line.append(f"{label}={tc:.2f}us ratio={ratio:.4f}")
        print(f"seed {seed}: active={int((counts > 0).sum())} max={int(counts.max())} "
              f"routes={int(local_ids.numel())} m214={incumbent_times['d214'][-1]:.2f}us " + " ".join(line),
              flush=True)

    for label in CANDIDATES:
        geo_ratio = math.exp(statistics.fmean(math.log(v) for v in ratios[label]))
        score_gain = (1.0 / geo_ratio) ** (1.0 / 6.0)
        print(f"SUMMARY {label}: incumbent_mean={statistics.fmean(incumbent_times[label]):.2f}us "
              f"candidate_mean={statistics.fmean(candidate_times[label]):.2f}us "
              f"geo_candidate_over_incumbent={geo_ratio:.4f} implied_score_gain={score_gain:.4f}x", flush=True)


if __name__ == "__main__":
    main()
