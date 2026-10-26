"""H33: halve conditional fused-finalize tail items with 16 columns/thread."""

from __future__ import annotations

import math
import statistics

import torch

import h31_conditional_fused_finalize as h31
from probe import Probe


OLD_BODY = r"""      const int c0 = q * 1024 + tid * 8;
      float a[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) a[i] = 0.f;
#pragma unroll
      for (int sl = 0; sl < 8; ++sl) {
        const int p = tok * 8 + sl;
        const int l = ids[p] - start;
        if ((unsigned)l < 32u) {
          const float coef = tw[p] * rsqrtf(ld_cg_f(ss + p) * (1.f / 4096.f) + 1e-8f);
          const F4 v0 = ld_cg_f4(yout + (size_t)p * 4096 + c0);
          const F4 v1 = ld_cg_f4(yout + (size_t)p * 4096 + c0 + 4);
          a[0] += coef * v0.x; a[1] += coef * v0.y; a[2] += coef * v0.z; a[3] += coef * v0.w;
          a[4] += coef * v1.x; a[5] += coef * v1.y; a[6] += coef * v1.z; a[7] += coef * v1.w;
        }
      }
      U4 o;
      o.x = f2bf2(a[0], a[1]); o.y = f2bf2(a[2], a[3]); o.z = f2bf2(a[4], a[5]); o.w = f2bf2(a[6], a[7]);
      *(U4*)(out + (size_t)tok * 4096 + c0) = o;"""


NEW_BODY = r"""      const int c0 = q * 2048 + tid * 16;
      float a[16];
#pragma unroll
      for (int i = 0; i < 16; ++i) a[i] = 0.f;
#pragma unroll
      for (int sl = 0; sl < 8; ++sl) {
        const int p = tok * 8 + sl;
        const int l = ids[p] - start;
        if ((unsigned)l < 32u) {
          const float coef = tw[p] * rsqrtf(ld_cg_f(ss + p) * (1.f / 4096.f) + 1e-8f);
          const F4 v0 = ld_cg_f4(yout + (size_t)p * 4096 + c0);
          const F4 v1 = ld_cg_f4(yout + (size_t)p * 4096 + c0 + 4);
          const F4 v2 = ld_cg_f4(yout + (size_t)p * 4096 + c0 + 8);
          const F4 v3 = ld_cg_f4(yout + (size_t)p * 4096 + c0 + 12);
          a[0] += coef * v0.x; a[1] += coef * v0.y; a[2] += coef * v0.z; a[3] += coef * v0.w;
          a[4] += coef * v1.x; a[5] += coef * v1.y; a[6] += coef * v1.z; a[7] += coef * v1.w;
          a[8] += coef * v2.x; a[9] += coef * v2.y; a[10] += coef * v2.z; a[11] += coef * v2.w;
          a[12] += coef * v3.x; a[13] += coef * v3.y; a[14] += coef * v3.z; a[15] += coef * v3.w;
        }
      }
      U4 o0, o1;
      o0.x = f2bf2(a[0], a[1]); o0.y = f2bf2(a[2], a[3]); o0.z = f2bf2(a[4], a[5]); o0.w = f2bf2(a[6], a[7]);
      o1.x = f2bf2(a[8], a[9]); o1.y = f2bf2(a[10], a[11]); o1.z = f2bf2(a[12], a[13]); o1.w = f2bf2(a[14], a[15]);
      U4* op = (U4*)(out + (size_t)tok * 4096 + c0);
      op[0] = o0;
      op[1] = o1;"""


def _two_way_source(source: str) -> str:
    replacements = (
        ("const int total = total12 + (FIN ? M * 4 : 0);",
         "const int total = total12 + (FIN ? M * 2 : 0);", 2),
        ("const int tok = j >> 2, q = j & 3;",
         "const int tok = j >> 1, q = j & 1;", 2),
        (OLD_BODY, NEW_BODY, 2),
        ("columns [q*1024, q*1024+1024); 8 per thread",
         "columns [q*2048, q*2048+2048); 16 per thread", 1),
    )
    for old, new, expected in replacements:
        actual = source.count(old)
        if actual != expected:
            raise RuntimeError(
                f"source drift for {old[:48]!r}: expected {expected}, found {actual}"
            )
        source = source.replace(old, new)
    return source


def main() -> None:
    incumbent = h31._load(
        h31.PROBLEM / "dev/versions/submission_e04.py", "h33_e04"
    )
    candidate = h31._load(
        h31.PROBLEM / "dev/versions/h18_fused_finalize.py", "h33_finalize_2way"
    )
    candidate.CUDA_SRC = _two_way_source(candidate.CUDA_SRC)

    with Probe("H33", __file__) as probe:
        props = torch.cuda.get_device_properties(0)
        probe.check(
            "calibrated_h100",
            props.multi_processor_count == 132,
            observed=props.multi_processor_count,
            reason="H33 is registered for the calibrated 132-SM H100",
        )
        weights = h31.reference.generate_weights(h31.reference.WEIGHTS_SEED)
        incumbent_state = incumbent.prepare(weights)
        candidate_state = candidate.prepare(weights)
        for state, label in (
            (incumbent_state, "incumbent"),
            (candidate_state, "candidate"),
        ):
            probe.check(
                f"{label}_available",
                bool(state.get("mine") and state.get("merged")),
                observed={"mine": state.get("mine"), "merged": state.get("merged")},
                reason=f"{label} fast merged path must be available",
            )
            state["pdl"] = False

        candidate_state["plans"][1]["m"] = ("mf", 1, 1, 3, 2)
        candidate_state["plans"][8]["m"] = ("mf", 1, 1, 4, 2)
        smem = candidate._smem_bytes(("b", 1, 1, 1))
        resources = probe.resources(
            "gmf_n1_r1_2way",
            candidate_state["k"].fn["gmf_n1_r1"],
            threads=128,
            dynamic_shared=smem,
        )
        probe.check(
            "zero_local_memory",
            resources["local_bytes"] == 0,
            observed=resources["local_bytes"],
            reason="the fused path must not spill its enlarged accumulator",
        )
        probe.check(
            "four_ctas_per_sm",
            resources["ctas_per_sm"] >= 4,
            observed=resources["ctas_per_sm"],
            reason="bs8 requires the registered four-CTA/SM co-resident grid",
        )
        probe.result["plans"] = {
            str(bs): candidate_state["plans"][candidate._bucket(bs)]["m"]
            for bs in h31.BATCHES
        }
        probe.result["finalize_geometry"] = {
            "items_per_token": 2,
            "columns_per_item": 2048,
            "columns_per_thread": 16,
        }
        probe.save()

        with probe.phase("checking"):
            for bs, seed in ((1, 901), (8, 908), (257, 1157)):
                data = h31.reference.generate_input(bs, "ep8", seed=seed)
                out = candidate.kernel_fn(data, candidate_state)
                ok, message = h31.reference.check_implementation(data, out, weights)
                probe.check(
                    f"correctness_bs{bs}",
                    ok,
                    observed=message,
                    reason=f"two-way finalize candidate must pass bs{bs}",
                )

        timer = h31.Timer(h31.REPS)
        load_ratios = {}
        for bs in h31.BATCHES:
            ratios = []
            for seed in h31.SEEDS:
                data = h31.reference.generate_input(bs, "ep8", seed=seed)

                def candidate_fn(data=data):
                    return candidate.kernel_fn(data, candidate_state)

                def incumbent_fn(data=data):
                    return incumbent.kernel_fn(data, incumbent_state)

                timing = probe.paired(
                    f"bs{bs}_seed{seed}",
                    candidate_fn,
                    incumbent_fn,
                    reps=h31.REPS,
                    timer=timer,
                )
                if timing["speedup"] is None:
                    raise RuntimeError("non-positive timing prevents ratio")
                ratios.append(1.0 / timing["speedup"])
            load_ratios[bs] = math.exp(
                statistics.fmean(math.log(value) for value in ratios)
            )

        score_ratio = math.exp(
            statistics.fmean(math.log(value) for value in load_ratios.values())
        )
        score_speedup = 1.0 / score_ratio
        no_bad_load = all(
            value <= h31.MAX_LOAD_REGRESSION for value in load_ratios.values()
        )
        promotion = score_speedup >= 1.02 and no_bad_load
        probe.result["summary"] = {
            "candidate_over_incumbent_by_bs": load_ratios,
            "six_load_candidate_over_incumbent": score_ratio,
            "six_load_speedup": score_speedup,
        }
        probe.save()
        probe.check(
            "no_load_regression_over_1pct",
            no_bad_load,
            kind="promotion",
            observed=load_ratios,
            reason="full candidate must not hide a route-sensitive load regression",
        )
        probe.check(
            "two_percent_score_gate",
            score_speedup >= 1.02,
            kind="promotion",
            observed=score_speedup,
            reason="full-candidate H100 promotion requires at least 2% score gain",
        )
        if promotion:
            probe.conclude(
                "promotion_ready",
                "two-way fused finalize clears the H100 score gate",
            )
        else:
            probe.conclude(
                "implementation_failed",
                "two-way fused finalize does not clear the H100 score gate",
            )


if __name__ == "__main__":
    main()
