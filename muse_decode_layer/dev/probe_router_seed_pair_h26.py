"""Paired exact H25/H23 layer timing under H26's weights_fields-selected router."""
import importlib.util
import json
import math
import os
import statistics
import sys
import time

import torch


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


sys.path.insert(0, "muse_decode_layer")
ref = load("muse_decode_layer/reference.py", "reference_h26_pair")
h25 = load("muse_decode_layer/dev/versions/submission_h25_bf16_b1.py", "submission_h25_pair")
h23 = load("muse_decode_layer/dev/versions/submission_h23_attn_h08.py", "submission_h23_pair")

ROUTER_SEED = 6608006631505695762
INPUT_SEED = 20261023
REPS = 40

CASES = []
for load_name, batch, q_len, spread in (
        ("decode 1", 1, 1, "fixed"),
        ("decode 16", 16, 1, "agentic"),
        ("decode 32", 32, 1, "agentic"),
        ("verify 1", 1, 8, "fixed"),
        ("verify 16", 16, 8, "agentic"),
        ("verify 32", 32, 8, "agentic")):
    for layer, weight in (("sliding", 46), ("full", 16)):
        case = {"batch": batch, "ctx": 80000, "layer": layer, "page": 1, "dist": "soft",
                "load": load_name, "weight": weight, "q_len": q_len, "spread": spread}
        if q_len == 1:
            case.pop("q_len")
        if spread == "fixed":
            case.pop("spread")
        CASES.append(case)


class Timer:
    def __init__(self):
        props = torch.cuda.get_device_properties(0)
        l2 = getattr(props, "L2_cache_size", 50 << 20)
        self.flush = torch.ones(max(4 * l2, 256 << 20) // 4, dtype=torch.int32, device="cuda")
        self.flush_out = torch.empty((), dtype=torch.int64, device="cuda")
        tiny = torch.zeros(1, device="cuda")
        one = self.graph(lambda: tiny.add_(1))
        two = self.graph(lambda: (tiny.add_(1), tiny.add_(1)))
        t1 = statistics.median(self.replays(one, 100))
        t2 = statistics.median(self.replays(two, 100))
        self.overhead = 2 * t1 - t2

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

    def replays(self, graph, reps):
        events = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
                  for _ in range(reps)]
        for start, end in events:
            torch.sum(self.flush, 0, out=self.flush_out)
            start.record()
            graph.replay()
            end.record()
        torch.cuda.synchronize()
        return [1000 * start.elapsed_time(end) for start, end in events]

    def paired(self, candidate, baseline):
        gc, gb = self.graph(candidate), self.graph(baseline)
        ct, bt = [], []
        for i in range(REPS):
            order = ((gc, ct), (gb, bt)) if i % 2 == 0 else ((gb, bt), (gc, ct))
            for graph, dst in order:
                dst.append(self.replays(graph, 1)[0] - self.overhead)
        ratios = [b / max(c, 1e-3) for c, b in zip(ct, bt)]
        return statistics.median(ct), statistics.median(bt), statistics.median(ratios)


t0 = time.perf_counter()
weights = ref.generate_weights(ref.WEIGHTS_SEED, router_seed=ROUTER_SEED)
state25 = h25.prepare(weights)
state23 = h23.prepare(weights)
torch.cuda.synchronize()
prepare_s = time.perf_counter() - t0
timer = Timer()
loads = {}
rows = []
for i, raw_case in enumerate(CASES):
    case = dict(raw_case)
    case.update(ref.case_fields({**case, "seed": INPUT_SEED + i}, weights))
    data = ref.generate_input(**case, seed=INPUT_SEED + i)
    candidate_us, baseline_us, ratio = timer.paired(lambda: h25.kernel_fn(data, state25),
                                                     lambda: h23.kernel_fn(data, state23))
    rows.append({"load": case["load"], "layer": case["layer"], "weight": case["weight"],
                 "tokens": case["batch"] * case.get("q_len", 1), "local_start": case["local_start"],
                 "h25_us": candidate_us, "h23_us": baseline_us, "paired_ratio": ratio})
    total = loads.setdefault(case["load"], [0.0, 0.0])
    total[0] += case["weight"] * candidate_us
    total[1] += case["weight"] * baseline_us
    print(f"{case['load']} {case['layer']}: H25 {candidate_us:.2f} us H23 {baseline_us:.2f} us {ratio:.4f}x",
          flush=True)
    del data
    torch.cuda.empty_cache()

load_ratios = {name: base / candidate for name, (candidate, base) in loads.items()}
geomean = math.exp(statistics.fmean(math.log(ratio) for ratio in load_ratios.values()))
report = {"router_seed": ROUTER_SEED, "input_seed": INPUT_SEED, "reps": REPS,
          "prepare_seconds": prepare_s, "replay_overhead_us": timer.overhead,
          "cases": rows, "load_ratios": load_ratios, "geometric_mean": geomean}
os.makedirs("h100_out", exist_ok=True)
with open("h100_out/decode_h26_router_seed_pair.json", "w") as f:
    json.dump(report, f, indent=2, sort_keys=True)
print(json.dumps(report, indent=2, sort_keys=True), flush=True)
