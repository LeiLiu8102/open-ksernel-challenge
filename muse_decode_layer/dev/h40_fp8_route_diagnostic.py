"""H40: diagnose actual routing-work dispersion behind provisional B16 FP8 transfer."""
from __future__ import annotations

import hashlib
import math
import statistics

import h30_conditional_finalize as common

ROOT, PROBLEM = common.ROOT, common.PROBLEM
CANDIDATE = PROBLEM / "dev/versions/submission_h39_b16_sliding_fp8.py"
CONTROL = PROBLEM / "dev/versions/submission_h33_fp8_attention.py"
SEEDS = (20261109, 20261209, 20261309)
REPS = 96


def main():
    from probe import Probe
    with Probe("H40", __file__) as probe:
        import torch
        from bench import Timer, _scored_cases
        ref = common.load(PROBLEM / "reference.py", "reference_h40")
        sub = common.load(CANDIDATE, "submission_h40")
        base = common.load(CONTROL, "control_h40")
        probe.result["source_hashes"] = {k: hashlib.sha256(p.read_bytes()).hexdigest()
                                         for k, p in (("candidate", CANDIDATE), ("control", CONTROL))}
        raw_case = _scored_cases(PROBLEM / "TASK.md")[8][1]
        rows = []
        for router, router_seed in (("fixed", None), ("selected", 6608006631505695762)):
            with probe.phase("preparing"):
                weights = ref.generate_weights(ref.WEIGHTS_SEED, router_seed=router_seed)
                state, control = sub.prepare(weights), base.prepare(weights)
                probe.check(router + "_actual_paths", state["attn_mode"][(16, 8, True)][0] == "at" and
                            control["attn_mode"][(16, 8, True)][0] == "fused")
            timer = Timer(REPS)
            for seed in SEEDS:
                case = dict(raw_case)
                case.update(ref.case_fields({**case, "seed": seed + 8}, weights))
                data = ref.generate_input(**case, seed=seed + 8)
                ids = {}
                counts = {}
                with probe.phase("checking"):
                    for side, module, prepared in (("candidate", sub, state), ("control", base, control)):
                        for repeat in range(2):
                            result = module.kernel_fn(data, prepared)
                            output = ref.collect(data, result)
                            ok, message = ref.check_implementation(data, output, weights)
                            probe.check(f"{router}_{seed}_{side}_{repeat}", ok, observed=message)
                        ids[side] = result[2].clone()
                        local = ids[side].reshape(-1).to(torch.int64) - data["local_start"].to(torch.int64)
                        local = local[(local >= 0) & (local < 32)]
                        values = torch.bincount(local, minlength=32).cpu().tolist()
                        counts[side] = {"expert_counts": values, "routes": sum(values),
                                        "active_experts": sum(x > 0 for x in values),
                                        "chunks16": sum((x + 15) // 16 for x in values)}
                    differing = int((ids["candidate"] != ids["control"]).sum())
                    qkv = sub._dense(data["attn_input"], "qkv_gate", 2304, state)
                name = f"{router}_{seed}"
                # Stage timing executes the same attention inputs and all attention/cache work;
                # it is diagnostic only, not a replacement for the complete layer measurement.
                attn = probe.paired(name + "_attention", lambda: sub._attention(qkv, data, state),
                                    lambda: base._attention(qkv, data, control), reps=REPS, timer=timer)
                full = probe.paired(name + "_full", lambda: sub.kernel_fn(data, state),
                                    lambda: base.kernel_fn(data, control), reps=REPS, timer=timer)
                probe.check(name + "_positive", attn["ratio_valid"] and full["ratio_valid"])
                rows.append({"router": router, "seed": seed, "differing_topk_entries": differing,
                             "routing_work": counts, "attention_speedup": attn["speedup"],
                             "full_speedup": full["speedup"]})
                del data, qkv, ids
            del state, control, weights, timer
            torch.cuda.empty_cache()
        probe.result["diagnostic"] = rows
        probe.save()
        probe.conclude("diagnostic_complete", "inspect stage gains against actual route-work changes; no automatic adoption or family closure")


if __name__ == "__main__":
    main()
