"""H32: H31 conditional finalize with a plain route on non-fused loads."""

from __future__ import annotations

import math
import statistics

import numpy as np
import torch

import h31_conditional_fused_finalize as h31
from probe import Probe


PLAIN_ROUTE_SRC = r"""
extern "C" __global__ void route_kernel_plain(
    const int* __restrict__ ids, int n, int M, int start,
    int* __restrict__ cnt, int* __restrict__ list,
    float* __restrict__ ss, int* __restrict__ done, int ndone) {
  __shared__ int sc[32];
  griddep_launch();
  if (threadIdx.x < 32) sc[threadIdx.x] = 0;
  for (int i = threadIdx.x; i < ndone; i += blockDim.x) done[i] = 0;
  __syncthreads();
  for (int i = threadIdx.x; i < n; i += blockDim.x) {
    ss[i] = 0.f;
    const int l = ids[i] - start;
    if ((unsigned)l < 32u) {
      const int k = atomicAdd(&sc[l], 1);
      list[l * M + k] = i;
    }
  }
  __syncthreads();
  if (threadIdx.x < 32) cnt[threadIdx.x] = sc[threadIdx.x];
}
"""


def _run_candidate(candidate, data, state):
    inp = candidate._prep_inputs(data)
    m = inp[0].shape[0]
    plan = state["plans"][candidate._bucket(m)]
    spec = plan["m"]
    tm = 8 * spec[1]
    nchunks = (m + tm - 1) // tm
    bufs = candidate._alloc(
        m, inp[0].device, 2 * candidate.N_LOCAL * nchunks
    )
    if spec[0] == "mf":
        candidate._launch_route(state, inp, bufs)
    else:
        x, ids, _tw, start = inp
        state["k"].launch(
            "route_kernel_plain",
            1,
            1024,
            (
                candidate._p(ids), candidate._i(m * candidate.TOP_K),
                candidate._i(m), candidate._i(start),
                candidate._p(bufs["cnt"]), candidate._p(bufs["lst"]),
                candidate._p(bufs["ss"]), candidate._p(bufs["done"]),
                candidate._i(bufs["ndone"]),
            ),
        )
    candidate._launch_merged(state, spec, inp, bufs)
    if spec[0] == "mf":
        return bufs["out"]
    candidate._launch_fin(state, inp, bufs)
    return bufs["out"]


def main() -> None:
    incumbent = h31._load(
        h31.PROBLEM / "dev/versions/submission_e04.py", "h32_e04"
    )
    candidate = h31._load(
        h31.PROBLEM / "dev/versions/h18_fused_finalize.py", "h32_plain_route"
    )
    candidate.CUDA_SRC += PLAIN_ROUTE_SRC
    candidate.KERNEL_NAMES = list(candidate.KERNEL_NAMES) + ["route_kernel_plain"]

    with Probe("H32", __file__) as probe:
        props = torch.cuda.get_device_properties(0)
        probe.check(
            "calibrated_h100",
            props.multi_processor_count == 132,
            observed=props.multi_processor_count,
            reason="H32 is registered for the calibrated 132-SM H100",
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
        probe.result["route_policy"] = {
            "fused_batches": [1, 8],
            "plain_route_batches": [16, 32, 128, 256],
        }
        probe.save()

        with probe.phase("checking"):
            for bs, seed in ((1, 901), (8, 908), (16, 916), (257, 1157)):
                data = h31.reference.generate_input(bs, "ep8", seed=seed)
                out = _run_candidate(candidate, data, candidate_state)
                ok, message = h31.reference.check_implementation(data, out, weights)
                probe.check(
                    f"correctness_bs{bs}", ok,
                    observed=message,
                    reason=f"plain-route conditional candidate must pass bs{bs}",
                )

        timer = h31.Timer(h31.REPS)
        load_ratios = {}
        for bs in h31.BATCHES:
            ratios = []
            for seed in h31.SEEDS:
                data = h31.reference.generate_input(bs, "ep8", seed=seed)

                def candidate_fn(data=data):
                    return _run_candidate(candidate, data, candidate_state)

                def incumbent_fn(data=data):
                    return incumbent.kernel_fn(data, incumbent_state)

                timing = probe.paired(
                    f"bs{bs}_seed{seed}", candidate_fn, incumbent_fn,
                    reps=h31.REPS, timer=timer,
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
            "no_load_regression_over_1pct", no_bad_load,
            kind="promotion", observed=load_ratios,
            reason="full candidate must not hide a route-sensitive load regression",
        )
        probe.check(
            "two_percent_score_gate", score_speedup >= 1.02,
            kind="promotion", observed=score_speedup,
            reason="full-candidate H100 promotion requires at least 2% score gain",
        )
        if promotion:
            probe.conclude(
                "promotion_ready",
                "conditional finalize plus plain non-fused route clears the H100 score gate",
            )
        else:
            probe.conclude(
                "diagnostic_complete",
                "plain non-fused route did not turn H31 into a full promotion candidate",
            )


if __name__ == "__main__":
    main()
