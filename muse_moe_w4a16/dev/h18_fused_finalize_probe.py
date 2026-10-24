"""H18: paired incumbent merged path versus merged + fused finalize."""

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


candidate_path = os.environ.get("SUB", os.path.join(PROBLEM, "dev/versions/h18_fused_finalize.py"))
spec = importlib.util.spec_from_file_location("h18_candidate", candidate_path)
sub = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sub)
sub.TUNE = False

SEEDS = (101, 202, 303)
PLANS = {
    1: (("m", 1, 1, 3), ("mf", 1, 1, 3, 2)),
    8: (("m", 1, 1, 4), ("mf", 1, 1, 4, 2)),
    16: (("m", 1, 1, 4), ("mf", 1, 1, 4, 2)),
    128: (("m", 2, 1, 4), ("mf", 2, 1, 4, 2)),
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
        incumbent_graph = self.graph(incumbent)
        candidate_graph = self.graph(candidate)
        incumbent_times, candidate_times = [], []
        for rep in range(self.reps):
            order = ((incumbent_graph, incumbent_times), (candidate_graph, candidate_times))
            if rep % 2:
                order = tuple(reversed(order))
            for graph, out in order:
                out.append(self.replay(graph, 1)[0] - self.overhead)
        ratios = [candidate / max(incumbent, 1e-3)
                  for incumbent, candidate in zip(incumbent_times, candidate_times)]
        return (statistics.median(incumbent_times), statistics.median(candidate_times),
                statistics.median(ratios))


def make_path(data, state, plan):
    inp = sub._prep_inputs(data)
    m = inp[0].shape[0]
    token_chunk = 8 * plan[1]
    nchunks = (m + token_chunk - 1) // token_chunk
    bufs = sub._alloc(m, inp[0].device, 2 * sub.N_LOCAL * nchunks)

    def run():
        sub._launch_route(state, inp, bufs)
        sub._launch_merged(state, plan, inp, bufs)
        if plan[0] == "m":
            sub._launch_fin(state, inp, bufs)

    return run


def check(state, bs, plan):
    data = reference.generate_input(bs, "ep8", seed=900 + bs)
    out = sub._run_mine(data, state, {"m": plan})
    out = sub._run_mine(data, state, {"m": plan})
    ok, message = reference.check_implementation(data, out, state["weights"])
    print(f"check bs{bs} {plan}: {'PASS' if ok else 'FAIL'} {message}", flush=True)
    if not ok:
        raise RuntimeError(f"correctness failed for bs{bs}: {message}")


def main():
    weights = reference.generate_weights(reference.WEIGHTS_SEED)
    state = sub.prepare(weights)
    if not state.get("mine") or not state.get("merged"):
        raise RuntimeError("candidate fast path or persistent path unavailable")
    state["pdl"] = False

    for bs, (_, candidate) in PLANS.items():
        check(state, bs, candidate)

    timer = Timer(reps=30)
    load_ratios = []
    for bs, (incumbent_plan, candidate_plan) in PLANS.items():
        seed_ratios = []
        incumbent_times, candidate_times = [], []
        for seed in SEEDS:
            data = reference.generate_input(bs, "ep8", seed=seed)
            incumbent = make_path(data, state, incumbent_plan)
            candidate = make_path(data, state, candidate_plan)
            incumbent_time, candidate_time, ratio = timer.paired(incumbent, candidate)
            incumbent_times.append(incumbent_time)
            candidate_times.append(candidate_time)
            seed_ratios.append(ratio)
            print(f"bs{bs} seed{seed}: m={incumbent_time:.3f}us mf={candidate_time:.3f}us "
                  f"candidate/incumbent={ratio:.4f}", flush=True)
        load_ratio = math.exp(statistics.fmean(math.log(value) for value in seed_ratios))
        load_ratios.append(load_ratio)
        print(f"bs{bs} SUMMARY m_mean={statistics.fmean(incumbent_times):.3f}us "
              f"mf_mean={statistics.fmean(candidate_times):.3f}us geo_ratio={load_ratio:.4f}", flush=True)

    changed_speedup = math.exp(statistics.fmean(-math.log(value) for value in load_ratios))
    projected_score = math.exp(sum(-math.log(value) for value in load_ratios) / 6.0)
    print(f"SUMMARY changed_load_speedup={changed_speedup:.4f}x "
          f"projected_six_load_score={projected_score:.4f}x gate={'PASS' if projected_score >= 1.020 else 'FAIL'}",
          flush=True)


if __name__ == "__main__":
    main()
