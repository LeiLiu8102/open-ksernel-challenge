"""H16: match the incumbent and expert-interleaved persistent schedules at bs1."""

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


candidate_path = os.environ.get("SUB", os.path.join(PROBLEM, "dev/versions/h16_interleaved.py"))
spec = importlib.util.spec_from_file_location("h16_candidate", candidate_path)
sub = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sub)
sub.TUNE = False

SEEDS = (101, 202, 303, 404, 505)
INCUMBENT = ("m", 1, 1, 3)
CANDIDATE = ("mi", 1, 1, 3)


class Timer:
    def __init__(self, reps=40):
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


def make_path(data, state, plan):
    inp = sub._prep_inputs(data)
    m = inp[0].shape[0]
    tm = 8 * plan[1]
    bufs = sub._alloc(m, inp[0].device, sub.N_LOCAL * ((m + tm - 1) // tm))

    def run():
        sub._launch_route(state, inp, bufs)
        if plan[0] == "m":
            sub._launch_merged(state, plan, inp, bufs)
        else:
            sub._launch_interleaved(state, plan, inp, bufs)
        sub._launch_fin(state, inp, bufs)

    return run


def check(state, bs, seed):
    data = reference.generate_input(bs, "ep8", seed=seed)
    out = sub._run_mine(data, state, {"mi": CANDIDATE})
    out = sub._run_mine(data, state, {"mi": CANDIDATE})
    ok, message = reference.check_implementation(data, out, state["weights"])
    print(f"check bs{bs} seed{seed}: {'PASS' if ok else 'FAIL'} {message}", flush=True)
    if not ok:
        raise RuntimeError(f"correctness failed for bs{bs}: {message}")


def main():
    weights = reference.generate_weights(reference.WEIGHTS_SEED)
    state = sub.prepare(weights)
    if not state.get("mine") or not state.get("merged"):
        raise RuntimeError("candidate fast path or persistent path unavailable")
    state["pdl"] = False

    smem = sub._smem_bytes(("b", 1, 1, 1))
    for name, kernel, grid in (
        ("m113", "gm_n1_r1", sub._merged_grid(state, 1, 1, 3)),
        ("mi113", "gmi_n1_r1", sub._interleaved_grid(state, 3)),
    ):
        fn = state["k"].fn[kernel]
        occupancy = state["k"].occupancy(kernel, smem)
        print(f"{name}: smem={smem} occupancy={occupancy} grid={grid} regs={fn.num_regs} local={fn.local_size_bytes}",
              flush=True)

    check(state, 1, 701)
    check(state, 4, 704)

    timer = Timer(reps=40)
    incumbent_times, candidate_times, ratios = [], [], []
    for seed in SEEDS:
        data = reference.generate_input(1, "ep8", seed=seed)
        ids = data["topk_ids"].long()
        local_ids = ids[(ids >= 0) & (ids < 32)]
        active = int(torch.unique(local_ids).numel())
        incumbent = make_path(data, state, INCUMBENT)
        candidate = make_path(data, state, CANDIDATE)
        ti, tc, ratio = timer.paired(incumbent, candidate)
        incumbent_times.append(ti)
        candidate_times.append(tc)
        ratios.append(ratio)
        print(f"seed {seed}: active={active} routes={int(local_ids.numel())} m113={ti:.3f}us "
              f"mi113={tc:.3f}us ratio={ratio:.4f}", flush=True)

    geo_ratio = math.exp(statistics.fmean(math.log(v) for v in ratios))
    score_gain = (1.0 / geo_ratio) ** (1.0 / 6.0)
    print(f"SUMMARY incumbent_mean={statistics.fmean(incumbent_times):.3f}us "
          f"candidate_mean={statistics.fmean(candidate_times):.3f}us "
          f"geo_candidate_over_incumbent={geo_ratio:.4f} implied_score_gain={score_gain:.4f}x", flush=True)


if __name__ == "__main__":
    main()
