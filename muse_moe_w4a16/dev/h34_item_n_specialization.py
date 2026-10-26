"""H34: specialize the active N extent once per 16-route GEMM item.

--offline-check validates source surgery and route-extent identities without
importing Torch, CuPy, or any CUDA-capable project module.
"""

from __future__ import annotations

import ast
import hashlib
import math
from pathlib import Path
import statistics
import sys


HERE = Path(__file__).resolve().parent
BASE = HERE / "versions/h18_fused_finalize.py"
SEEDS = (505, 303, 777)
REPS = 16
REQUIRED_RATIO = (1.016125 / 1.02) ** 2


def specialize(source: str) -> str:
    start = source.index("template <int MODE, int NT, int R>\n__device__ __forceinline__ void b_item(")
    end = source.index("// Per-expert item prefix", start)
    body = source[start:end]
    signature = body[:body.index(" {\n")]
    fixed = body.replace(
        "template <int MODE, int NT, int R>",
        "template <int MODE, int NT, int R, int ACTIVE_NT>", 1,
    ).replace("void b_item(", "void b_item_fixed(", 1)
    old = "const int ntl = min(NT, (ce - col0 + 7) >> 3);"
    assert fixed.count(old) == 1
    fixed = fixed.replace(old, "const int ntl = ACTIVE_NT > 0 ? ACTIVE_NT : min(NT, (ce - col0 + 7) >> 3);")
    args = "wq, wsf, gs, src, ntiles, e, tgi, col0, ce, lst, inter, yout, ss, nw1, dep, need, pol, pfd"
    wrapper = signature + " {\n  if constexpr (NT == 2) {\n"
    wrapper += f"    if (ce - col0 <= 8) b_item_fixed<MODE, NT, R, 1>({args});\n"
    wrapper += f"    else b_item_fixed<MODE, NT, R, 2>({args});\n"
    wrapper += f"  }} else b_item_fixed<MODE, NT, R, -1>({args});\n}}\n\n"
    return source[:start] + fixed + wrapper + source[end:]


def offline_check() -> None:
    tree = ast.parse(BASE.read_text())
    source = next(ast.literal_eval(node.value) for node in tree.body
                  if isinstance(node, ast.Assign)
                  and any(isinstance(target, ast.Name) and target.id == "CUDA_SRC"
                          for target in node.targets))
    result = specialize(source)
    for remaining in range(1, 17):
        assert min(2, (remaining + 7) // 8) == (1 if remaining <= 8 else 2)
    prefix = source[:source.index("template <int MODE, int NT, int R>\n__device__ __forceinline__ void b_item(")]
    suffix = source[source.index("// Per-expert item prefix"):]
    assert result.startswith(prefix) and result.endswith(suffix)
    print("H34 offline source/extent checks passed; no CUDA compilation or execution")
    print("generated_cuda_sha256=" + hashlib.sha256(result.encode()).hexdigest())


def production_counts(data) -> dict:
    import torch

    ids = data["topk_ids"].flatten()
    counts = torch.bincount(ids[(ids >= 0) & (ids < 32)].long(), minlength=32).cpu().tolist()
    chunks16 = sum((count + 15) // 16 for count in counts)
    ntiles8 = sum((count + 7) // 8 for count in counts)
    return {
        "expert_counts": counts, "routes": sum(counts), "chunks16": chunks16,
        "active_ntiles8": ntiles8,
        "single_nt_items_per_tile_group": 2 * chunks16 - ntiles8,
        "weight_bytes": chunks16 * (18874368 + 9437184),
        "cta_items": chunks16 * (128 + 64),
        "warp_hmma_instructions": ntiles8 * (512 + 256) * 64 * 4,
    }


def main() -> None:
    import torch
    import h31_conditional_fused_finalize as h31
    from probe import Probe

    control = h31._load(BASE, "h34_h31_control")
    candidate = h31._load(BASE, "h34_h31_specialized")
    candidate.CUDA_SRC = specialize(candidate.CUDA_SRC)
    with Probe("H34", __file__) as probe:
        props = torch.cuda.get_device_properties(0)
        probe.check("h100_132sms", props.multi_processor_count == 132,
                    observed=props.multi_processor_count, reason="calibrated H100 geometry")
        weights = h31.reference.generate_weights(h31.reference.WEIGHTS_SEED)
        original_check = candidate._quick_check

        def checked_prepare(state, weights):
            smem = candidate._smem_bytes(("b", 2, 1, 4))
            resources = probe.resources("gm_n2_r1", state["k"].fn["gm_n2_r1"],
                                        threads=128, dynamic_shared=smem)
            probe.check("same_resident_grid", resources["block_capacity"] >= 528,
                        observed=resources, reason="preserve four CTA/SM and 528-CTA dependency safety")
            probe.check("no_local_spill", resources["local_bytes"] == 0,
                        observed=resources["local_bytes"], reason="this branch-removal probe must not introduce spill traffic")
            return original_check(state, weights)

        candidate._quick_check = checked_prepare
        control_state = control.prepare(weights)
        candidate_state = candidate.prepare(weights)
        for label, state in (("control", control_state), ("candidate", candidate_state)):
            probe.check(label + "_fast_path", bool(state.get("mine") and state.get("merged")),
                        reason="both fast paths and their prepare guards must pass")
            state["pdl"] = False
            state["plans"][1]["m"] = ("mf", 1, 1, 3, 2)
            state["plans"][8]["m"] = ("mf", 1, 1, 4, 2)
        ratios = []
        timer = h31.Timer(REPS)
        for seed in SEEDS:
            data = h31.reference.generate_input(32, "ep8", seed=seed)
            probe.result.setdefault("production_counts", {})[str(seed)] = production_counts(data)
            with probe.phase("checking"):
                for label, module, state in (("candidate", candidate, candidate_state),
                                             ("control", control, control_state)):
                    out = module.kernel_fn(data, state)
                    ok, message = h31.reference.check_implementation(data, out, weights)
                    probe.check(f"{label}_seed{seed}", ok, observed=message,
                                reason="full problem correctness: <=1.5% relative L2, per-row gate, finite BF16")
                    repeat = module.kernel_fn(data, state)
                    ok, message = h31.reference.check_implementation(data, repeat, weights)
                    probe.check(f"{label}_repeat_seed{seed}", ok, observed=message,
                                reason="repeat must independently pass the problem checker")
                    probe.check(f"{label}_bitwise_repeat_seed{seed}", torch.equal(out, repeat),
                                kind="diagnostic", reason="report atomic-sum-order BF16 repeatability without mistaking it for index failure")
            timing = probe.paired(f"bs32_seed{seed}",
                                  lambda: candidate.kernel_fn(data, candidate_state),
                                  lambda: control.kernel_fn(data, control_state),
                                  reps=REPS, timer=timer)
            if timing["speedup"] is None:
                raise RuntimeError("non-positive net graph time")
            ratios.append(1 / timing["speedup"])
        ratio = math.exp(statistics.fmean(math.log(value) for value in ratios))
        promising = ratio <= REQUIRED_RATIO and max(ratios) <= 1.01
        probe.result["summary"] = {
            "bs32_candidate_over_h31": ratio, "per_seed_ratios": ratios,
            "diagnostic_ratio_target": REQUIRED_RATIO,
            "projected_combined_score_if_three_loads_equal": 1.016125 / math.sqrt(ratio),
            "omitted_work": "none for bs32 full path; bs1/8/16/128/256 weighted validation is deferred",
        }
        probe.save()
        probe.conclude("promising" if promising else "diagnostic_complete",
                       "run a fresh six-load combined gate" if promising
                       else "do not expand this measured specialization without new evidence")


if __name__ == "__main__":
    if sys.argv[1:] == ["--offline-check"]:
        offline_check()
    elif not sys.argv[1:]:
        main()
    else:
        raise SystemExit("usage: h34_item_n_specialization.py [--offline-check]")
