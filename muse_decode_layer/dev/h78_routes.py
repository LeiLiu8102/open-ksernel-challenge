"""H78(b) groundwork: routing statistics of the reference input generator per scored case (reference weights,
default router), local_start by case_fields; per case and seed: local routes, distinct local experts, top-3 share
of local routes, max routes on one expert. Also the same stats for the decode harness's _gen_layer_data routing.
    OKC_WS=decode-d19 tools/h100/run.sh --lock python muse_decode_layer/dev/h78_routes.py"""
import importlib.util
import statistics
import sys

import torch

sys.path.insert(0, "muse_decode_layer")


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


ref = load("muse_decode_layer/reference.py", "reference")
weights = ref.generate_weights(ref.WEIGHTS_SEED)
SHAPES = [("d1", 1, 1, "fixed"), ("d16", 16, 1, "agentic"), ("d32", 32, 1, "agentic"),
          ("v1", 1, 8, "fixed"), ("v16", 16, 8, "agentic"), ("v32", 32, 8, "agentic")]


def stats(ids, start):
    loc = (ids.long() - start) % ref.N_EXPERTS
    loc = loc[loc < ref.LOCAL_EXPERTS]
    c = torch.bincount(loc.flatten(), minlength=ref.LOCAL_EXPERTS)
    routes = int(c.sum())
    top = c.sort(descending=True).values
    return routes, int((c > 0).sum()), float(top[:3].sum()) / max(routes, 1), int(top[0]), top[:6].tolist()


for name, batch, q_len, spread in SHAPES:
    for layer in ("sliding", "full"):
        rows = []
        for seed in range(4):
            case = {"batch": batch, "ctx": 80000, "layer": layer, "page": 1, "dist": "soft", "q_len": q_len,
                    "spread": spread, "seed": 1000 + seed}
            start = ref.case_fields(case, weights)["local_start"]
            data = ref.generate_input(**{**case, "local_start": start})
            ids = ref.ref_front(data, weights)["biased"].topk(ref.TOP_K, dim=-1).indices
            rows.append((start,) + stats(ids, start))
        r = [x[1] for x in rows]
        a = [x[2] for x in rows]
        t3 = [x[3] for x in rows]
        print(f"{name}{layer[0]} T{batch * q_len}: routes {r} active {a} top3 {[round(v, 2) for v in t3]} "
              f"max {[x[4] for x in rows]} start {[x[0] for x in rows]} top6(seed0) {rows[0][5]} | "
              f"median routes {statistics.median(r)} active {statistics.median(a)} top3 {statistics.median(t3):.2f}",
              flush=True)
