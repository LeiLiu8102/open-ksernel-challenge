"""H19 production-shape gate for NT=2 cluster/TMA multicast GEMM1.

This intentionally tests one registered configuration only. It stops before any
GEMM2/merged integration unless the real-route GEMM1 candidate meets every gate.
"""

import importlib.util
import os
import statistics
import sys

import torch


HERE = os.path.dirname(os.path.abspath(__file__))
PROBLEM = os.path.dirname(HERE)
sys.path.insert(0, PROBLEM)
import reference  # noqa: E402


candidate_path = os.environ.get(
    "SUB", os.path.join(PROBLEM, "dev/versions/h19_cluster_multicast.py")
)
spec = importlib.util.spec_from_file_location("h19_candidate", candidate_path)
sub = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sub)
sub.TUNE = False

BASE_STAGE = ("b", 2, 1, 4)


class Timer:
    def __init__(self, reps=40):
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

    def paired(self, incumbent, candidate):
        incumbent_graph = self.graph(incumbent)
        candidate_graph = self.graph(candidate)
        incumbent_times, candidate_times = [], []
        for rep in range(self.reps):
            order = (
                ((incumbent_graph, incumbent_times), (candidate_graph, candidate_times))
                if rep % 2 == 0
                else ((candidate_graph, candidate_times), (incumbent_graph, incumbent_times))
            )
            for graph, output in order:
                output.append(self.replay(graph, 1)[0] - self.overhead)
        ratios = [
            candidate / max(incumbent, 1e-3)
            for incumbent, candidate in zip(incumbent_times, candidate_times)
        ]
        return (
            statistics.median(incumbent_times),
            statistics.median(candidate_times),
            statistics.median(ratios),
        )


def _make_g1(data, state, candidate):
    inp = sub._prep_inputs(data)
    buffers = sub._alloc(inp[0].shape[0], inp[0].device)
    sub._launch_route(state, inp, buffers)
    torch.cuda.synchronize()
    if candidate:
        return lambda: sub._launch_cluster_g1(state, inp, buffers)
    return lambda: sub._launch_gemm(state, 1, BASE_STAGE, inp, buffers)


def _check_g1_repeat(data, state):
    inp = sub._prep_inputs(data)
    buffers = sub._alloc(inp[0].shape[0], inp[0].device)
    sub._launch_route(state, inp, buffers)
    sub._launch_cluster_g1(state, inp, buffers)
    torch.cuda.synchronize()
    ids = data["topk_ids"].long()
    local = (ids >= 0) & (ids < sub.N_LOCAL)
    first = buffers["inter"][local.flatten()].clone()
    sub._launch_cluster_g1(state, inp, buffers)
    torch.cuda.synchronize()
    second = buffers["inter"][local.flatten()]
    exact = torch.equal(first, second)
    maximum = float((first.float() - second.float()).abs().max()) if first.numel() else 0.0
    print(
        f"G1 repeat routes={int(local.sum())} bitwise={'PASS' if exact else 'FAIL'} max_abs={maximum:.3e}",
        flush=True,
    )
    if not exact:
        raise RuntimeError("candidate GEMM1 is not bitwise deterministic")


def _check_full(state, bs, seed):
    data = reference.generate_input(bs, "ep8", seed=seed)
    first = sub._run_h19(data, state)
    first_snapshot = first.clone()
    second = sub._run_h19(data, state)
    torch.cuda.synchronize()
    first_ok, first_message = reference.check_implementation(
        data, first_snapshot, state["weights"]
    )
    second_ok, second_message = reference.check_implementation(data, second, state["weights"])
    repeat = torch.equal(first_snapshot, second)
    repeat_max = float((first_snapshot.float() - second.float()).abs().max())
    print(
        f"check bs{bs} seed{seed}: first={'PASS' if first_ok else 'FAIL'} {first_message}; "
        f"second={'PASS' if second_ok else 'FAIL'} {second_message}; "
        f"full-repeat-bitwise={repeat} max_abs={repeat_max:.3e}",
        flush=True,
    )
    if not first_ok or not second_ok:
        raise RuntimeError(f"correctness failed for bs{bs}")
    return data


def main():
    weights = reference.generate_weights(reference.WEIGHTS_SEED)
    state = sub.prepare(weights)
    if not state.get("mine") or not state.get("merged"):
        raise RuntimeError("candidate fast path or incumbent persistent path unavailable")
    state["pdl"] = False

    incumbent_smem = sub._smem_bytes(BASE_STAGE)
    resources = []
    for label, kernel, smem in (
        ("b214", "gb1_n2_r1", incumbent_smem),
        ("h19", sub.H19_NAME, sub.H19_SMEM),
    ):
        fn = state["k"].fn[kernel]
        occupancy = state["k"].occupancy(kernel, smem)
        local = fn.local_size_bytes
        regs = fn.num_regs
        resources.append((label, occupancy, local))
        print(
            f"RESOURCE {label}: smem={smem} occupancy={occupancy} "
            f"regs={regs} local={local}",
            flush=True,
        )
    candidate_occupancy = resources[1][1]
    candidate_local = resources[1][2]
    if candidate_local != 0:
        raise RuntimeError(f"resource gate failed: candidate local bytes {candidate_local} != 0")
    if candidate_occupancy < 3:
        raise RuntimeError(
            f"resource gate failed: candidate occupancy {candidate_occupancy} < 3 CTA/SM"
        )

    # bs257 exercises every partial-cluster tail; bs256 is the scored production shape.
    data257 = _check_full(state, 257, 803)
    _check_g1_repeat(data257, state)
    data256 = _check_full(state, 256, 505)
    _check_g1_repeat(data256, state)

    ids = data256["topk_ids"].long()
    local_ids = ids[(ids >= 0) & (ids < sub.N_LOCAL)]
    counts = torch.bincount(local_ids, minlength=sub.N_LOCAL)
    print(
        f"ROUTE bs256 seed505: routes={int(local_ids.numel())} "
        f"active={int((counts > 0).sum())} max={int(counts.max())}",
        flush=True,
    )

    timer = Timer(reps=40)
    incumbent = _make_g1(data256, state, candidate=False)
    candidate = _make_g1(data256, state, candidate=True)
    incumbent_us, candidate_us, ratio = timer.paired(incumbent, candidate)
    performance_ok = candidate_us <= 200.0
    print(
        f"STAGE G1 real-route bs256 seed505: b214={incumbent_us:.3f}us "
        f"h19={candidate_us:.3f}us ratio={ratio:.4f}",
        flush=True,
    )
    print(
        f"GATE {'PASS' if performance_ok else 'FAIL'}: correctness=PASS repeat=PASS "
        f"local={candidate_local} occupancy={candidate_occupancy} "
        f"candidate_us={candidate_us:.3f} threshold_us=200.000",
        flush=True,
    )
    if not performance_ok:
        raise RuntimeError(
            f"performance gate failed: candidate {candidate_us:.3f} us > 200.000 us"
        )


if __name__ == "__main__":
    main()
