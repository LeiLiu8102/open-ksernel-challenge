"""H57: bs1/bs8 plan sweep with existing production kernels (no new CUDA): merged split-K (mc, KS=2/4) and
separate split-K launches (family C) at several CTAs/SM versus the committed mf plan. ncu showed the bs1
merged kernel at 13% warps active (about 8 warps/SM): the question is whether more streaming warps per
SM from in-CTA K slicing recovers bandwidth."""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROBLEM = HERE.parent
ROOT = PROBLEM.parent
sys.path.insert(0, str(PROBLEM))
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "tools" / "h100"))
BASE = HERE / "versions/submission_h40_static.py"
REPS = 20


def main() -> None:
    import torch
    import reference
    from h31_conditional_fused_finalize import _load
    from h34_item_n_specialization import production_counts
    from probe import Probe

    sub = _load(BASE, "h57_prod")
    with Probe("H57", __file__) as probe:
        weights = reference.generate_weights(reference.WEIGHTS_SEED)
        state = sub.prepare(weights)
        probe.check("production_fast_path", bool(state.get("mine") and state.get("merged")))
        plans = {
            "mf_113 (prod)": {"m": ("mf", 1, 1, 3, 2)},
            "mc_12_b3": {"m": ("mc", 1, 2, 3)}, "mc_12_b4": {"m": ("mc", 1, 2, 4)}, "mc_12_b5": {"m": ("mc", 1, 2, 5)},
            "mc_14_b3": {"m": ("mc", 1, 4, 3)}, "mc_14_b4": {"m": ("mc", 1, 4, 4)}, "mc_14_b5": {"m": ("mc", 1, 4, 5)},
            "c14_c14_b4": {"g1": ("c", 1, 4, 4), "g2": ("c", 1, 4, 4)},
            "c12_c14_b4": {"g1": ("c", 1, 2, 4), "g2": ("c", 1, 4, 4)},
            "b11_c14_b4": {"g1": ("b", 1, 1, 4), "g2": ("c", 1, 4, 4)},
            "a_x1_a0": {"g1": ("a", 1, 1, 0, 4), "g2": ("a", 1, 1, 0, 4)},
        }
        for bs, seed in ((1, 777), (1, 9001), (8, 777), (8, 9002)):
            data = reference.generate_input(bs, "ep8", seed=seed)
            ce = production_counts(data)["expert_counts"]
            ref_out = sub._run_mine(data, state).clone()
            torch.cuda.synchronize()

            def ctrl():
                sub._run_mine(data, state)

            for label, plan in plans.items():
                try:
                    out = sub._run_mine(data, state, plan=plan)
                    torch.cuda.synchronize()
                except Exception as exc:  # noqa: BLE001
                    print(f"OKC| bs{bs} seed{seed} {label}: launch failed {exc!r}", flush=True)
                    continue
                ok, msg = reference.check_implementation(data, out, weights)
                rel = ((out.float() - ref_out.float()).norm() / ref_out.float().norm()).item()
                probe.check(f"{label}_bs{bs}_s{seed}", ok, observed=msg, kind="diagnostic")
                t = probe.paired(f"{label}_bs{bs}_s{seed}", lambda plan=plan: sub._run_mine(data, state, plan=plan), ctrl, reps=REPS)
                print(f"OKC| bs{bs} seed{seed} active {sum(1 for c in ce if c)} {label:14s} {t['candidate_us']:7.1f} us vs prod "
                      f"{t['control_us']:6.1f} speedup {t['speedup']:.3f} rel {rel:.1e} ok {ok}", flush=True)
        probe.conclude("diagnostic_complete", "small-M plan sweep with existing kernels")


if __name__ == "__main__":
    main()
