"""H30: freeze H29's corrected G1 as a necessary architecture gate."""

from __future__ import annotations

import h26_persistent_x_timing as h26
import h28_persistent_g1_smoke as h28
import h29_persistent_g1_count_fix as h29
from probe import Probe


H29_CONTROL_US = 104.70400238409638
CONTROL_TOL = 0.10


def main() -> None:
    h28._core_only_source = h29._corrected_source
    with Probe("H30", __file__) as probe:
        probe.result["gate"] = {
            "complete_candidate_ceiling_us": h26.COMPLETE_CEILING_US,
            "h29_e04_g1_control_us": H29_CONTROL_US,
            "control_tolerance": CONTROL_TOL,
        }
        probe.save()
        h28._run(probe)
        timing = probe.result["timings"]["g1_stage_vs_e04_g1"]
        candidate_us = timing["candidate_us"]
        control_us = timing["control_us"]
        calibration_ok = (
            H29_CONTROL_US * (1.0 - CONTROL_TOL)
            <= control_us
            <= H29_CONTROL_US * (1.0 + CONTROL_TOL)
        )
        probe.check(
            "e04_g1_calibration",
            calibration_ok,
            observed=control_us,
            reason="standalone E04 G1 must reproduce H29 within 10%",
        )
        necessary = candidate_us <= h26.COMPLETE_CEILING_US
        probe.check(
            "complete_candidate_necessary_bound",
            necessary,
            kind="diagnostic",
            observed={
                "g1_stage_us": candidate_us,
                "complete_ceiling_us": h26.COMPLETE_CEILING_US,
                "excess_us": candidate_us - h26.COMPLETE_CEILING_US,
            },
            reason=(
                "this valid G1-only stage must fit the complete-kernel ceiling; "
                "all omitted G2/finalize/integration work is nonnegative"
            ),
        )
        if necessary:
            probe.conclude(
                "promising",
                "corrected G1-only stage fits the complete-candidate ceiling",
            )
        else:
            probe.conclude(
                "implementation_failed",
                "corrected G1 alone exceeds the complete-candidate ceiling",
            )


if __name__ == "__main__":
    main()
