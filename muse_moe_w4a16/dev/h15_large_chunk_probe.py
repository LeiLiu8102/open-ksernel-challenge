"""H15: matched bs256 A/B for 16-, 32-, and 64-token merged MoE chunks.

Run from the repository root with SUB pointing at the versioned candidate. The outer
``tools/h100/run.sh --lock`` invocation owns GPU serialization.
"""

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


candidate_path = os.environ.get("SUB", os.path.join(PROBLEM, "dev/versions/h15_large_chunk.py"))
spec = importlib.util.spec_from_file_location("h15_candidate", candidate_path)
sub = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sub)
sub.TUNE = False

SEEDS = (101, 202, 303, 404, 505)
PLANS = {
    "m214": ("m", 2, 1, 4),
    "m414": ("m", 4, 1, 4),
    "m814": ("m", 8, 1, 4),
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


def make_full_path(data, state, merged_spec):
    inp = sub._prep_inputs(data)
    m = inp[0].shape[0]
    tm = 8 * merged_spec[1]
    bufs = sub._alloc(m, inp[0].device, sub.N_LOCAL * ((m + tm - 1) // tm))

    def run():
        sub._launch_route(state, inp, bufs)
        sub._launch_merged(state, merged_spec, inp, bufs)
        sub._launch_fin(state, inp, bufs)

    return run


def check_plan(state, bs, seed, merged_spec):
    data = reference.generate_input(bs, "ep8", seed=seed)
    out = sub._run_mine(data, state, {"m": merged_spec})
    out = sub._run_mine(data, state, {"m": merged_spec})
    ok, message = reference.check_implementation(data, out, state["weights"])
    print(f"check bs{bs} seed{seed} {merged_spec}: {'PASS' if ok else 'FAIL'} {message}", flush=True)
    if not ok:
        raise RuntimeError(f"correctness failed for bs{bs}: {message}")


def main():
    weights = reference.generate_weights(reference.WEIGHTS_SEED)
    state = sub.prepare(weights)
    if not state.get("mine") or not state.get("merged"):
        raise RuntimeError("candidate fast path or merged path unavailable")
    state["pdl"] = False

    for name, merged_spec in PLANS.items():
        nt, r, bps = merged_spec[1:]
        kernel = f"gm_n{nt}_r{r}"
        smem = sub._smem_bytes(("b", nt, r, 1))
        occupancy = state["k"].occupancy(kernel, smem)
        regs = state["k"].fn[kernel].num_regs
        local = state["k"].fn[kernel].local_size_bytes
        grid = sub._merged_grid(state, nt, r, bps)
        print(f"{name}: smem={smem} occupancy={occupancy} grid={grid} regs={regs} local={local}", flush=True)

    # The official boundary test catches the partial final 64-token chunk; bs256 checks the scored shape.
    check_plan(state, 257, 803, PLANS["m814"])
    check_plan(state, 256, 505, PLANS["m814"])

    timer = Timer(reps=30)
    ratios = {name: [] for name in PLANS if name != "m214"}
    times = {name: [] for name in PLANS}
    for seed in SEEDS:
        data = reference.generate_input(256, "ep8", seed=seed)
        ids = data["topk_ids"].long()
        local_ids = ids[(ids >= 0) & (ids < 32)]
        counts = torch.bincount(local_ids, minlength=32)
        active = int((counts > 0).sum())
        maximum = int(counts.max())
        total = int(local_ids.numel())
        incumbent = make_full_path(data, state, PLANS["m214"])
        line = []
        # Pair every candidate independently with the same incumbent and input.
        for name in ("m414", "m814"):
            candidate = make_full_path(data, state, PLANS[name])
            ti, tc, ratio = timer.paired(incumbent, candidate)
            times["m214"].append(ti)
            times[name].append(tc)
            ratios[name].append(ratio)
            line.append(f"{name} {tc:.2f}us ratio={ratio:.4f}")
        print(f"seed {seed}: active={active} max={maximum} routes={total} m214={times['m214'][-1]:.2f}us "
              + " ".join(line), flush=True)

    for name in ("m414", "m814"):
        geo_ratio = math.exp(statistics.fmean(math.log(v) for v in ratios[name]))
        mean_i = statistics.fmean(times["m214"][1::2] if name == "m814" else times["m214"][0::2])
        mean_c = statistics.fmean(times[name])
        score_gain = (1.0 / geo_ratio) ** (1.0 / 6.0)
        print(f"SUMMARY {name}: incumbent_mean={mean_i:.2f}us candidate_mean={mean_c:.2f}us "
              f"geo_candidate_over_incumbent={geo_ratio:.4f} implied_score_gain={score_gain:.4f}x", flush=True)


if __name__ == "__main__":
    main()
