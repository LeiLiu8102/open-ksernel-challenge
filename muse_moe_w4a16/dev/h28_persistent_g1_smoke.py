"""H28: isolate H27's production G1 core from its cooperative handoff.

This corrected fresh probe compiles the frozen H27 source with one template
specialization that returns immediately after the complete G1 epilogue.  It
checks resource capacity before launch, then validates the real intermediate
against E04 and collects only a short eight-pair diagnostic timing.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import torch

import h25_persistent_x_floor as h25
import h27_persistent_x_g1_core as h27
from probe import Probe


REPS = 8


def _core_only_source() -> str:
    source = h27.CUDA_APPEND
    old = "template <bool VALIDATE>\n__device__ __forceinline__ void h27_stage("
    new = "template <bool VALIDATE, bool CORE_ONLY>\n__device__ __forceinline__ void h27_stage("
    if source.count(old) != 1:
        raise RuntimeError("H27 template signature changed")
    source = source.replace(old, new)

    handoff = """  __threadfence();
  cg::this_grid().sync();

  load_tile(isrc, bar, 1);"""
    core_return = """  if constexpr (CORE_ONLY) {
    checksums[(size_t)blockIdx.x * 128 + tid] = fold;
    if (VALIDATE && errors) atomicAdd(mismatch, errors);
    __syncthreads();
    if (tid == 0)
      asm volatile(\"mbarrier.inval.shared::cta.b64 [%0];\" :: \"r\"(bar));
    return;
  }

  __threadfence();
  cg::this_grid().sync();

  load_tile(isrc, bar, 1);"""
    if source.count(handoff) != 1:
        raise RuntimeError("H27 handoff anchor changed")
    source = source.replace(handoff, core_return)

    if source.count("h27_stage<true>(") != 1:
        raise RuntimeError("H27 validation wrapper changed")
    if source.count("h27_stage<false>(") != 1:
        raise RuntimeError("H27 timed wrapper changed")
    source = source.replace("h27_stage<true>(", "h27_stage<true, false>(")
    source = source.replace("h27_stage<false>(", "h27_stage<false, false>(")
    source += r"""

extern "C" __global__ void __launch_bounds__(128)
h28_core_validate(const int* counts, int M, const U4* packed_x,
                  const U4* w1q, const U4* w1s, const float* g1s,
                  U4* packed_inter, u32* checksums, u32* mismatch) {
  h27_stage<true, true>(counts, M, packed_x, w1q, w1s, g1s,
                        packed_inter, checksums, mismatch);
}

extern "C" __global__ void __launch_bounds__(128)
h28_core_timed(const int* counts, int M, const U4* packed_x,
               const U4* w1q, const U4* w1s, const float* g1s,
               U4* packed_inter, u32* checksums, u32* mismatch) {
  h27_stage<false, true>(counts, M, packed_x, w1q, w1s, g1s,
                         packed_inter, checksums, mismatch);
}
"""
    return h25.CUDA_SRC + source


def _run(probe: Probe) -> None:
    import cupy as cp

    props = torch.cuda.get_device_properties(0)
    probe.check(
        "calibrated_h100",
        props.multi_processor_count == h25.SMS,
        observed=props.multi_processor_count,
        reason="H28 is registered for the calibrated 132-SM H100",
    )

    weights = h25.reference.generate_weights(h25.reference.WEIGHTS_SEED)
    state = h25.base.prepare(weights)
    probe.check(
        "e04_available",
        bool(state.get("mine") and state.get("merged")),
        observed={"mine": state.get("mine"), "merged": state.get("merged")},
        reason="the exact E04 control and packed weights must be available",
    )
    state["pdl"] = False

    data = h25.reference.generate_input(h25.BS, "ep8", seed=h25.SEED)
    inp = h25.base._prep_inputs(data)
    route_bufs = h25.base._alloc(h25.BS, "cuda", h25.base.N_LOCAL * 2)
    h25.base._launch_route(state, inp, route_bufs)
    torch.cuda.synchronize()
    counts = tuple(int(v) for v in route_bufs["cnt"].cpu().tolist())
    chunks = tuple((v + h25.CHUNK - 1) // h25.CHUNK for v in counts)
    total_chunks = sum(chunks)
    grid = h25.SHARDS * total_chunks

    packed_x = torch.empty(
        (h25.base.N_LOCAL, h25.BS, h25.HIDDEN),
        dtype=torch.bfloat16,
        device="cuda",
    )
    packed_inter = torch.empty_like(packed_x)
    checksums = torch.empty(grid * h25.BLOCK, dtype=torch.int32, device="cuda")
    mismatch = torch.zeros(1, dtype=torch.int32, device="cuda")

    source = _core_only_source()
    module = probe.compile(
        source,
        options=("--std=c++17", "-arch=sm_90a"),
        enable_cooperative_groups=True,
    )
    pack_kernel = module.get_function("h25_pack")
    validate_kernel = module.get_function("h28_core_validate")
    timed_kernel = module.get_function("h28_core_timed")
    for fn in (validate_kernel, timed_kernel):
        fn.max_dynamic_shared_size_bytes = h25.DYNAMIC_SMEM_BYTES

    resources = probe.resources(
        "h28_core_timed",
        timed_kernel,
        threads=h25.BLOCK,
        dynamic_shared=h25.DYNAMIC_SMEM_BYTES,
    )
    # H27 checked these only after launch.  H28 must fail safely first.
    probe.check(
        "zero_spill_before_launch",
        resources["local_bytes"] == 0,
        observed=resources["local_bytes"],
        reason="spills would add unregistered traffic",
    )
    probe.check(
        "future_cooperative_capacity_before_launch",
        resources["block_capacity"] >= grid,
        observed={"capacity": resources["block_capacity"], "grid": grid},
        reason="the same core must remain eligible for a later cooperative handoff",
    )
    probe.check(
        "shared_padding",
        True,
        kind="diagnostic",
        observed={
            "static": resources["static_shared_bytes"],
            "dynamic": resources["dynamic_shared_bytes"],
        },
        reason="actual launch capacity is checked separately",
    )

    pack_args = (
        np.uint64(inp[0].data_ptr()),
        np.uint64(route_bufs["cnt"].data_ptr()),
        np.uint64(route_bufs["lst"].data_ptr()),
        np.int32(h25.BS),
        np.uint64(packed_x.data_ptr()),
    )
    core_args = (
        np.uint64(route_bufs["cnt"].data_ptr()),
        np.int32(h25.BS),
        np.uint64(packed_x.data_ptr()),
        np.uint64(state["w13q"].data_ptr()),
        np.uint64(state["w13s"].data_ptr()),
        np.uint64(state["g13"].data_ptr()),
        np.uint64(packed_inter.data_ptr()),
        np.uint64(checksums.data_ptr()),
        np.uint64(mismatch.data_ptr()),
    )

    def pack_fn():
        h25._launch(cp, pack_kernel, h25.base.N_LOCAL, pack_args)

    def candidate_fn():
        pack_fn()
        h25._launch(
            cp, timed_kernel, grid, core_args, h25.DYNAMIC_SMEM_BYTES
        )
        return checksums

    with probe.phase("checking"):
        mismatch.zero_()
        pack_fn()
        h25._launch(
            cp, validate_kernel, grid, core_args, h25.DYNAMIC_SMEM_BYTES
        )
        torch.cuda.synchronize()
        pack_ok = h25._pack_exact(data, counts, route_bufs["lst"], packed_x)
        validation_mismatches = int(mismatch.item())

        control = h25.base._alloc(h25.BS, "cuda")
        control["cnt"] = route_bufs["cnt"]
        control["lst"] = route_bufs["lst"]
        h25.base._launch_gemm(state, 1, ("b", 2, 1, 4), inp, control)
        torch.cuda.synchronize()
        g1_exact = h27._valid_intermediate_exact(
            counts, route_bufs["lst"], packed_inter, control["inter"]
        )

        first = candidate_fn().clone()
        second = candidate_fn().clone()
        torch.cuda.synchronize()
        repeat_exact = bool(torch.equal(first, second))

    probe.result.update({
        "composed_cuda_sha256": hashlib.sha256(source.encode()).hexdigest(),
        "frozen_h27_script_sha256": hashlib.sha256(
            Path(h27.__file__).read_bytes()
        ).hexdigest(),
        "mapping": {
            "bs": h25.BS,
            "seed": h25.SEED,
            "counts": counts,
            "chunks": chunks,
            "total_chunks": total_chunks,
            "grid_ctas": grid,
            "routes": sum(counts),
        },
    })
    probe.save()
    probe.check(
        "pack_byte_exact", pack_ok,
        observed=pack_ok,
        reason="expert-major activation pack must preserve every valid row",
    )
    probe.check(
        "first_bulk_load", validation_mismatches == 0,
        observed=validation_mismatches,
        reason="the G1 activation bulk load must reproduce packed_x",
    )
    probe.check(
        "g1_output", g1_exact,
        observed=g1_exact,
        reason="all valid BF16 intermediate rows must match E04 bit-for-bit",
    )
    probe.check(
        "repeatability", repeat_exact,
        observed=repeat_exact,
        reason="the production-core checksum must repeat bit-for-bit",
    )

    def control_fn():
        h25.base._launch_gemm(state, 1, ("b", 2, 1, 4), inp, control)
        return control["inter"]

    timing = probe.paired(
        "g1_stage_vs_e04_g1", candidate_fn, control_fn, reps=REPS
    )
    probe.check(
        "g1_stage_timing",
        True,
        kind="diagnostic",
        observed={
            "candidate_us": timing["candidate_us"],
            "e04_g1_us": timing["control_us"],
            "candidate_over_e04": timing["candidate_us"] / timing["control_us"],
        },
        reason="smoke timing localizes cost; it is not a full-candidate gate",
    )
    probe.conclude(
        "diagnostic_complete",
        "production G1 returned and was checked without the cooperative handoff",
    )


def main() -> None:
    with Probe("H28", __file__) as probe:
        _run(probe)


if __name__ == "__main__":
    main()
