"""H36: one fixed two-stage 32-route activation ring versus H31.

Reduce the NT4 activation ring footprint enough to test the H15 residency
explanation. No stage/chunk/grid sweep; retain credible gains of any size.
"""
from __future__ import annotations

import ast
import hashlib
import math
from pathlib import Path
import random
import statistics
import sys

HERE = Path(__file__).resolve().parent
BASE = HERE / "versions/h18_fused_finalize.py"
SEEDS = (505, 303, 777)
REPS = 32


def source(original: str) -> str:
    start = original.index("template <int MODE, int NT, int R>\n__device__ __forceinline__ void b_item(")
    end = original.index("// Per-expert item prefix", start)
    body = original[start:end]
    replacements = (
        ("constexpr int STAGE = TM * RS;", "constexpr int STAGE = TM * RS;\n  constexpr int PIPE = NT == 4 ? 2 : 3;"),
        ("smem + 3 * STAGE", "smem + PIPE * STAGE"),
        ("  cp_commit();\n#pragma unroll\n  for (int j = 0; j < 4 * NT; ++j) {\n    if (j < 4 * ntl) cp_async16(sdst + STAGE + 2 * j * RS, src + goff[j] + 512);\n  }\n  cp_commit();",
         "  cp_commit();\n  if constexpr (PIPE == 3) {\n#pragma unroll\n    for (int j = 0; j < 4 * NT; ++j) {\n      if (j < 4 * ntl) cp_async16(sdst + STAGE + 2 * j * RS, src + goff[j] + 512);\n    }\n    cp_commit();\n  }"),
        ("cp_wait<1>();", "cp_wait<PIPE - 2>();"),
        ("if (sg + 2 < 8) {\n      const u32 sd = sdst + ((sg + 2) % 3) * STAGE;",
         "if (sg + PIPE - 1 < 8) {\n      const u32 sd = sdst + ((sg + PIPE - 1) % PIPE) * STAGE;"),
        ("src + goff[j] + (sg + 2) * 512", "src + goff[j] + (sg + PIPE - 1) * 512"),
        ("(sg % 3) * STAGE", "(sg % PIPE) * STAGE"),
    )
    for old, new in replacements:
        assert body.count(old) == 1, old
        body = body.replace(old, new)
    return original[:start] + body + original[end:]


def offline_check():
    tree = ast.parse(BASE.read_text())
    original = next(ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign)
                    and any(isinstance(t, ast.Name) and t.id == "CUDA_SRC" for t in n.targets))
    transformed = source(original)
    for stages in (2, 3):
        live = list(range(stages - 1))
        issued = live.copy()
        for sg in range(8):
            assert sg in live
            if sg + stages - 1 < 8:
                future = sg + stages - 1
                assert future % stages != sg % stages
                live.append(future)
                issued.append(future)
            live.remove(sg)
        assert issued == list(range(8)) and not live
    print("H36 source and eight-stage issue/consume identities passed; no CUDA compilation")
    print("cuda_sha256=" + hashlib.sha256(transformed.encode()).hexdigest())


def confidence(samples):
    rng = random.Random(360777)
    draws = []
    for _ in range(2000):
        logs = []
        for _ in samples:
            pairs = rng.choice(samples)
            ratios = [rng.choice(pairs) for _ in pairs]
            logs.append(math.log(1 / statistics.median(1 / x for x in ratios)))
        draws.append(math.exp(statistics.fmean(logs)))
    draws.sort()
    return draws[49], draws[1949]


def main():
    import torch
    import h31_conditional_fused_finalize as h31
    from h34_item_n_specialization import production_counts
    from probe import Probe

    control = h31._load(BASE, "h36_h31")
    candidate = h31._load(BASE, "h36_two_stage")
    candidate.CUDA_SRC = source(candidate.CUDA_SRC)
    original_smem = candidate._smem_bytes
    candidate._smem_bytes = lambda spec: (2 * 32 * 1040 + 32 * 4
                                         if spec[0] == "b" and spec[1] == 4
                                         else original_smem(spec))
    candidate.DEFAULT_PLANS[256]["m"] = ("m", 4, 1, 3)
    with Probe("H36", __file__) as probe:
        weights = h31.reference.generate_weights(h31.reference.WEIGHTS_SEED)
        states = []
        for label, module in (("control", control), ("candidate", candidate)):
            state = module.prepare(weights)
            probe.check(label + "_fast", bool(state.get("mine") and state.get("merged")),
                        reason="original prepare guards and real fast path required")
            state["pdl"] = False
            state["plans"][1]["m"] = ("mf", 1, 1, 3, 2)
            state["plans"][8]["m"] = ("mf", 1, 1, 4, 2)
            states.append(state)
            nt = 2 if label == "control" else 4
            smem = module._smem_bytes(("b", nt, 1, 1))
            resource = probe.resources(label, state["k"].fn[f"gm_n{nt}_r1"],
                                       threads=128, dynamic_shared=smem)
            grid = module._merged_grid(state, nt, 1, 4 if nt == 2 else 3)
            probe.check(label + "_safe_grid", resource["block_capacity"] >= grid > 0,
                        observed={"resource": resource, "grid": grid},
                        reason="dependency spin wait requires actual co-residency; spill bytes are diagnostic")
        for module, state, label in ((control, states[0], "control"), (candidate, states[1], "candidate")):
            data = h31.reference.generate_input(257, "ep8", seed=1257)
            ok, msg = h31.reference.check_implementation(data, module.kernel_fn(data, state), weights)
            probe.check(label + "_boundary257", ok, observed=msg, reason="boundary path correctness")
        timer = h31.Timer(REPS)
        ratios, samples = [], []
        for seed in SEEDS:
            data = h31.reference.generate_input(256, "ep8", seed=seed)
            counts = production_counts(data)
            chunks32 = sum((c + 31) // 32 for c in counts["expert_counts"])
            counts["candidate_chunks32"] = chunks32
            counts["candidate_weight_bytes"] = chunks32 * 28311552
            probe.result.setdefault("work", {})[str(seed)] = counts
            with probe.phase("checking"):
                for module, state, label in ((control, states[0], "control"), (candidate, states[1], "candidate")):
                    for repeat in (0, 1):
                        ok, msg = h31.reference.check_implementation(data, module.kernel_fn(data, state), weights)
                        probe.check(f"{label}_{seed}_{repeat}", ok, observed=msg, reason="both repeats pass exact problem checker")
            timing = probe.paired(f"bs256_seed{seed}",
                                  lambda: candidate.kernel_fn(data, states[1]),
                                  lambda: control.kernel_fn(data, states[0]), reps=REPS, timer=timer)
            probe.check(f"positive_{seed}", timing["ratio_valid"], reason="positive unclamped graph times")
            ratios.append(1 / timing["speedup"])
            samples.append([a / b for a, b in zip(timing["candidate_samples_us"], timing["control_samples_us"])])
        ratio = math.exp(statistics.fmean(math.log(x) for x in ratios))
        interval = confidence(samples)
        outcome = "promising" if interval[1] < 1 else "diagnostic_complete"
        probe.result["summary"] = {"candidate_over_h31": ratio, "per_seed_ratios": ratios,
                                   "bootstrap95": interval, "score_increment_if_only_bs256": ratio ** (-1 / 6),
                                   "status": "credible_gain" if interval[1] < 1 else
                                   "credible_loss" if interval[0] > 1 else "provisional"}
        probe.save()
        probe.conclude(outcome, "preserve every credible increment; uncertain results remain provisional; full weighted gate required")


if __name__ == "__main__":
    offline_check() if sys.argv[1:] == ["--offline-check"] else main()
