"""A local stand-in for the okc judge, for the rented H100 (see AGENTS.md, Tools).

    python tools/h100/bench.py <problem_dir> [--file submission.py] [--scored] [--tests] [--case 'k=v,...']
                               [--no-time] [--reps 40]

For each case it checks the submission against the problem's reference.check_implementation, then
times CUDA-graph replays of the submission and of baseline.py the way TASK.md says the judge does:
a cold L2 before every replay (a read of a buffer larger than L2), the replay's fixed cost
subtracted (one tiny kernel's graph minus the increment of a second), and the speedup as the
median of paired ratios with the order alternating. --scored takes the cases, loads and weights from
TASK.md's table and reports per-load and geometric-mean speedups as the judge does; --tests takes
TASK.md's correctness tests.

The GPU is an H100 SXM (3.35 TB/s, 50 MB L2), not the judge's H200 (4.8 TB/s): absolute times and
speedups differ, rankings of configurations mostly carry over. Holds the shared GPU lock (gpu_lock.py) for
the whole run, so concurrent users do not disturb each other's timings.
"""

import argparse
import importlib.util
import inspect
import math
import os
import re
import statistics
import sys
import time

import torch

LOCK_PATH = "/tmp/okc_gpu.lock"


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _value(text):
    for cast in (int, float):
        try:
            return cast(text)
        except ValueError:
            pass
    return text


def _parse_kv(text, sep):
    """'m 1, layer o' (sep ' ') or 'm=1,layer=o' (sep '=') -> {'m': 1, 'layer': 'o'}."""
    case = {}
    for item in text.split(","):
        item = item.strip()
        if item:
            key, value = item.split(sep, 1)
            case[key.strip()] = _value(value.strip())
    return case


def _scored_cases(task_md):
    """TASK.md's table rows '| load | shape | weight | floor |' -> [(load, case, weight)]."""
    rows = []
    for line in open(task_md):
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) == 4 and re.fullmatch(r"\d+", cells[2]) and cells[0] != "load":
            rows.append((cells[0], _parse_kv(cells[1], " "), int(cells[2])))
    return rows


def _test_cases(task_md):
    """The fenced block after 'pass these N tests' in TASK.md -> [case]."""
    text = open(task_md).read()
    match = re.search(r"pass these \d+ tests.*?```\n(.*?)```", text, re.S)
    return [_parse_kv(line, " ") for line in match.group(1).splitlines() if line.strip()] if match else []


def _call(fn, *args):
    """Call fn with as many of args as it takes (kernel_fn(data) vs kernel_fn(data, state), ...)."""
    params = inspect.signature(fn).parameters.values()
    if any(p.kind == p.VAR_POSITIONAL for p in params):
        return fn(*args)
    return fn(*args[: len(params)])


class Timer:
    def __init__(self, reps):
        self.reps = reps
        props = torch.cuda.get_device_properties(0)
        l2 = getattr(props, "L2_cache_size", 50 << 20)
        self.flush = torch.ones(max(4 * l2, 256 << 20) // 4, dtype=torch.int32, device="cuda")
        self.flush_out = torch.empty((), dtype=torch.int64, device="cuda")
        tiny = torch.zeros(1, device="cuda")
        one = self._graph(lambda: tiny.add_(1))
        two = self._graph(lambda: (tiny.add_(1), tiny.add_(1)))
        t_one = statistics.median(self._replays(one, 100))
        t_two = statistics.median(self._replays(two, 100))
        self.overhead = 2 * t_one - t_two
        print(f"replay overhead {self.overhead:.2f} us (one {t_one:.2f}, two {t_two:.2f})", flush=True)

    def _graph(self, fn):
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

    def _replays(self, graph, reps):
        events = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(reps)]
        for start, end in events:
            torch.sum(self.flush, 0, out=self.flush_out)  # cold L2: read a buffer larger than L2
            start.record()
            graph.replay()
            end.record()
        torch.cuda.synchronize()
        return [1000 * s.elapsed_time(e) for s, e in events]

    def paired(self, fn_sub, fn_base):
        """(our median us, baseline median us, speedup = median of paired baseline/ours ratios)."""
        g_sub, g_base = self._graph(fn_sub), self._graph(fn_base)
        ours, base = [], []
        for i in range(self.reps):
            order = [(g_sub, ours), (g_base, base)] if i % 2 == 0 else [(g_base, base), (g_sub, ours)]
            for graph, out in order:
                out.append(self._replays(graph, 1)[0] - self.overhead)
        ratios = [b / max(o, 1e-3) for o, b in zip(ours, base)]
        return statistics.median(ours), statistics.median(base), statistics.median(ratios)


def _run_locked(args, problem, reference, cases):
    """Run every CUDA-facing step while the caller holds the shared GPU lock."""
    submission = _load(os.path.join(problem, args.file), "submission")
    baseline = _load(os.path.join(problem, args.baseline), "baseline") if not args.no_time else None
    weights = None
    if hasattr(reference, "generate_weights"):
        weights = reference.generate_weights(getattr(reference, "WEIGHTS_SEED", 5151))
    t0 = time.time()
    state = submission.prepare(weights) if hasattr(submission, "prepare") else None
    torch.cuda.synchronize()
    print(f"prepare {time.time() - t0:.1f}s", flush=True)
    base_state = baseline.prepare(weights) if baseline is not None and hasattr(baseline, "prepare") else None
    timer = Timer(args.reps) if not args.no_time and any(timed for *_, timed in cases) else None

    loads, failures = {}, 0
    for i, (load, case, weight, timed) in enumerate(cases):
        case = dict(case)
        if weights is not None and hasattr(reference, "case_fields"):
            case.update(reference.case_fields({**case, "seed": args.seed + i}, weights))
        data = reference.generate_input(**case, seed=args.seed + i)
        out = _call(submission.kernel_fn, data, state)
        if hasattr(reference, "collect"):  # the layer problems check raw bytes, as the judge collects them
            out = reference.collect(data, out)
        ok, msg = _call(reference.check_implementation, data, out, weights)
        failures += not ok
        label = ", ".join(f"{k} {v}" for k, v in case.items())
        line = f"{'pass' if ok else 'FAIL'} {label}: {msg}"
        if ok and timed and timer is not None:
            ours, base, speedup = timer.paired(lambda: _call(submission.kernel_fn, data, state),
                                               lambda: _call(baseline.kernel_fn, data, base_state))
            line = f"{label:<46s} ours {ours:8.2f} us  sglang {base:8.2f} us  {speedup:6.3f}x"
            if load is not None:
                entry = loads.setdefault(load, [0.0, 0.0])
                entry[0] += weight * ours
                entry[1] += weight * base
        print(line, flush=True)

    if loads:
        print("\nload            ours (us)   sglang (us)   speedup")
        for load, (ours, base) in loads.items():
            print(f"{load:<14s} {ours:11.1f} {base:13.1f}   {base / ours:7.3f}x")
        geo = math.exp(statistics.fmean(math.log(b / o) for o, b in loads.values()))
        print(f"geometric mean speedup over loads: {geo:.4f}x (H100; the judge's H200 will differ)")
    print(f"{failures} failure(s)" if failures else "all checks passed")
    return 1 if failures else 0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("problem_dir")
    parser.add_argument("--file", default="submission.py")
    parser.add_argument("--baseline", default="baseline.py")
    parser.add_argument("--case", action="append", default=[], help="generate_input kwargs, e.g. 'm=1,layer=o'")
    parser.add_argument("--scored", action="store_true", help="every scored shape in TASK.md, with load geomeans")
    parser.add_argument("--tests", action="store_true", help="TASK.md's correctness tests (no timing)")
    parser.add_argument("--no-time", action="store_true")
    parser.add_argument("--reps", type=int, default=40)
    parser.add_argument("--seed", type=int, default=20261023)
    args = parser.parse_args()

    problem = os.path.abspath(args.problem_dir)
    sys.path.insert(0, problem)
    task_md = os.path.join(problem, "TASK.md")
    reference = _load(os.path.join(problem, "reference.py"), "reference")
    cases = [(None, _parse_kv(c, "="), 1, True) for c in args.case]
    if args.tests:
        cases += [(None, c, 1, False) for c in _test_cases(task_md)]
    if args.scored:
        cases += [(load, c, w, True) for load, c, w in _scored_cases(task_md)]

    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from gpu_lock import gpu_lock
    with gpu_lock(f"bench.py {os.path.basename(problem)}"):
        return _run_locked(args, problem, reference, cases)


if __name__ == "__main__":
    sys.exit(main())
