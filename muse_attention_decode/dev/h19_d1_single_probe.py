"""H100 H19: fixed one-program V3 gate for official decode-1 sliding.

The candidate differs from H08 only at the target plan key.  Correctness checks
the complete output and new FP8 cache entries, then timing uses the same cold-L2
CUDA-graph replay and replay-overhead subtraction as ``tools/h100/bench.py``.
"""

from __future__ import annotations

import argparse
import os
import statistics
import sys

import torch


HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
import h08  # noqa: E402
import reference  # noqa: E402
from versions import h19_d1_single as candidate  # noqa: E402


ABSOLUTE_GATE_US = 6.5407
RELATIVE_GATE = 0.799
SEED = 20261023


def make_input() -> dict[str, object]:
    return reference.generate_input(
        batch=1,
        ctx=80000,
        heads="tp8",
        layer="sliding",
        page=1,
        q_len=1,
        spread="fixed",
        dist="soft",
        seed=SEED,
    )


def correctness(data: dict[str, object]) -> bool:
    out = candidate.kernel_fn(data)
    torch.cuda.synchronize()
    first = reference.collect(data, out).clone()
    out = candidate.kernel_fn(data)
    torch.cuda.synchronize()
    second = reference.collect(data, out).clone()
    repeat = bool(torch.equal(first, second))
    ok, msg = reference.check_implementation(data, second)
    print(f"OKC| reference_check {'PASSED' if ok else 'FAILED'}: {msg}")
    print(f"OKC| exact_repeat {'PASSED' if repeat else 'FAILED'}")
    return bool(ok and repeat)


def kernel_resources() -> tuple[object, dict[str, int]]:
    compiled = candidate.compiled_kernel()
    attrs = {
        "num_regs": int(compiled.n_regs),
        "num_spills": int(compiled.n_spills),
        "shared_size_bytes": int(compiled.metadata.shared),
        "wgmma": compiled.asm.get("ptx", "").count("wgmma.mma_async"),
        "mma_sync": compiled.asm.get("ptx", "").count("mma.sync"),
    }
    print(f"OKC| attrs candidate={attrs}")
    return compiled, attrs


def identical_inputs(a: dict[str, object], b: dict[str, object]) -> bool:
    names = (
        "qkv", "positions", "cache_loc", "cache_seqlens", "cu_seqlens_q",
        "k_cache", "v_cache", "k_scale", "v_scale", "page_table", "seq_lens",
    )
    same = all(bool(torch.equal(a[name], b[name])) for name in names)
    same = same and a["config"] == b["config"]
    print(f"OKC| identical_timing_inputs {'PASSED' if same else 'FAILED'}")
    return same


class Timer:
    def __init__(self, reps: int) -> None:
        self.reps = reps
        props = torch.cuda.get_device_properties(0)
        l2 = getattr(props, "L2_cache_size", 50 << 20)
        self.flush = torch.ones(
            max(4 * l2, 256 << 20) // 4, dtype=torch.int32, device="cuda"
        )
        self.flush_out = torch.empty((), dtype=torch.int64, device="cuda")
        tiny = torch.zeros(1, device="cuda")
        one = self.graph(lambda: tiny.add_(1))
        two = self.graph(lambda: (tiny.add_(1), tiny.add_(1)))
        t_one = statistics.median(self.replays(one, 100))
        t_two = statistics.median(self.replays(two, 100))
        self.overhead = 2 * t_one - t_two
        print(
            f"OKC| replay_overhead_us={self.overhead:.3f} "
            f"one_replay_us={t_one:.3f} two_replay_us={t_two:.3f}"
        )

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

    def replays(self, graph, reps: int) -> list[float]:
        events = [
            (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
            for _ in range(reps)
        ]
        for start, end in events:
            torch.sum(self.flush, 0, out=self.flush_out)
            start.record()
            graph.replay()
            end.record()
        torch.cuda.synchronize()
        return [1000.0 * start.elapsed_time(end) for start, end in events]

    def paired(self, candidate_fn, h08_fn) -> tuple[list[float], list[float]]:
        candidate_graph = self.graph(candidate_fn)
        h08_graph = self.graph(h08_fn)
        ours: list[float] = []
        baseline: list[float] = []
        for rep in range(self.reps):
            order = ((candidate_graph, ours), (h08_graph, baseline))
            if rep & 1:
                order = tuple(reversed(order))
            for graph, output in order:
                output.append(self.replays(graph, 1)[0] - self.overhead)
        return ours, baseline


def median_mad(values: list[float]) -> tuple[float, float]:
    med = statistics.median(values)
    return med, statistics.median(abs(x - med) for x in values)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reps", type=int, default=40)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required")
    torch.manual_seed(0)

    check_data = make_input()
    ok = correctness(check_data)
    _, attrs = kernel_resources()
    if not ok:
        raise SystemExit(2)
    if attrs["num_spills"] != 0:
        print("OKC| zero_spill_gate FAILED")
        raise SystemExit(3)
    print("OKC| zero_spill_gate PASSED")

    candidate_data = make_input()
    h08_data = make_input()
    if not identical_inputs(candidate_data, h08_data):
        raise SystemExit(5)
    timer = Timer(args.reps)
    ours, baseline = timer.paired(
        lambda: candidate.kernel_fn(candidate_data),
        lambda: h08.kernel_fn(h08_data),
    )
    ours_med, ours_mad = median_mad(ours)
    base_med, base_mad = median_mad(baseline)
    paired_ratios = [o / max(b, 1.0e-3) for o, b in zip(ours, baseline)]
    ratio = statistics.median(paired_ratios)
    print(
        f"OKC| timing candidate_us={ours_med:.4f} mad={ours_mad:.4f} "
        f"samples={[round(v, 4) for v in ours]}"
    )
    print(
        f"OKC| timing h08_us={base_med:.4f} mad={base_mad:.4f} "
        f"samples={[round(v, 4) for v in baseline]}"
    )
    passed = ours_med <= ABSOLUTE_GATE_US and ratio <= RELATIVE_GATE
    print(
        f"OKC| candidate_over_h08={ratio:.4f} "
        f"absolute_under_{ABSOLUTE_GATE_US:.4f}={ours_med <= ABSOLUTE_GATE_US} "
        f"relative_under_{RELATIVE_GATE:.3f}={ratio <= RELATIVE_GATE} "
        f"gate={'PASSED' if passed else 'FAILED'}"
    )
    if not passed:
        raise SystemExit(4)


if __name__ == "__main__":
    main()
