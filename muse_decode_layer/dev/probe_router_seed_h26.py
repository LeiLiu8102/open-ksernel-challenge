"""Exercise reference.weights_fields and quantify router-seed sensitivity on scored cases.

The public task metadata omits the judge's router_load/router_distinct targets.  This diagnostic
therefore uses the fixed reference router's observed case metrics as explicit proxy targets: it
reproduces the exact search implementation and measures its cost and seed sensitivity without
claiming to recover the private target table.
"""
import importlib.util
import json
import os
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
ref = load("muse_decode_layer/reference.py", "reference_h26")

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

INPUT_SEED = 20261023
SEARCH_SEED = 20261023


def case_hidden(case, weights, index):
    tokens = case["batch"] * case.get("q_len", 1)
    inputs = ref.ROUTE_SAMPLES if tokens <= ref.SAMPLE_TOKENS else 1
    seed = INPUT_SEED + index
    seeds = [seed] + [(seed + j * 0x2545F4914F6CDD1D) % (2**63 - 1)
                      for j in range(1, inputs)]
    hs = []
    for sample_seed in seeds:
        data = ref.generate_input(**{**case, "seed": sample_seed, "local_start": 0})
        hs.append(ref.ref_front(data, weights)["h"])
        del data
    return torch.cat(hs), inputs


def metric(h, router, inputs):
    return [float(x) for x in ref._mean_busiest_load(h, router, inputs).cpu()]


def weighted(rows, key):
    out = {}
    for row in rows:
        entry = out.setdefault(row["load"], [0.0, 0.0, 0.0])
        weight = row["weight"]
        entry[0] += weight * row[key][0]
        entry[1] += weight * row[key][1]
        entry[2] += weight
    return {name: {"routes": total[0] / total[2], "distinct": total[1] / total[2]}
            for name, total in out.items()}


t0 = time.perf_counter()
weights = ref.generate_weights(ref.WEIGHTS_SEED)
torch.cuda.synchronize()
weights_s = time.perf_counter() - t0

t0 = time.perf_counter()
hidden = [case_hidden(case, weights, i) for i, case in enumerate(CASES)]
fixed = [metric(h, weights, n) for h, n in hidden]
torch.cuda.synchronize()
inputs_s = time.perf_counter() - t0

target_cases = []
for i, (case, values) in enumerate(zip(CASES, fixed)):
    target_cases.append({**case, "seed": INPUT_SEED + i,
                         "router_load": values[0], "router_distinct": values[1]})

t0 = time.perf_counter()
fields = ref.weights_fields(weights, target_cases, SEARCH_SEED)
torch.cuda.synchronize()
search_s = time.perf_counter() - t0
if "router_seed" not in fields:
    raise RuntimeError(f"weights_fields did not search: {fields}")

router = ref._router(torch.Generator(device="cuda").manual_seed(fields["router_seed"]),
                     "cuda", weights["pre_ffn_norm"])
selected = [metric(h, router, n) for h, n in hidden]
rows = []
for case, before, after in zip(CASES, fixed, selected):
    rows.append({"load": case["load"], "layer": case["layer"], "weight": case["weight"],
                 "tokens": case["batch"] * case.get("q_len", 1),
                 "fixed": before, "selected": after,
                 "route_ratio": after[0] / before[0], "distinct_delta": after[1] - before[1]})

report = {
    "target_source": "fixed-router proxy; public judge targets unavailable",
    "weights_seed": ref.WEIGHTS_SEED,
    "input_seed": INPUT_SEED,
    "search_seed": SEARCH_SEED,
    "weights_seconds": weights_s,
    "input_metrics_seconds": inputs_s,
    "search_seconds": search_s,
    "selected_router_seed": fields["router_seed"],
    "cases": rows,
    "fixed_loads": weighted(rows, "fixed"),
    "selected_loads": weighted(rows, "selected"),
}
os.makedirs("h100_out", exist_ok=True)
with open("h100_out/decode_h26_router_seed.json", "w") as f:
    json.dump(report, f, indent=2, sort_keys=True)
print(json.dumps(report, indent=2, sort_keys=True), flush=True)
