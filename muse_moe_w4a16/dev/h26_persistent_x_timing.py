"""H26: obtain the timing H25 never reached.

The CUDA source, geometry, byte counts, and kernels are imported unchanged from
H25.  H26 changes only gate semantics: compiler shared-memory padding is a
diagnostic, while successful launch, zero spill, one-CTA residency, and whole
cooperative-grid capacity are validity checks.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch

import h25_persistent_x_floor as h25


COMPLETE_CEILING_US = h25.INCUMBENT_US / (1.02 ** (6.0 / 4.0))
COMPLETE_RATIO_CEILING = 1.0 / (1.02 ** (6.0 / 4.0))


def main() -> None:
    import cupy as cp

    script_hash = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    props = torch.cuda.get_device_properties(0)
    if props.multi_processor_count != h25.SMS:
        raise RuntimeError(
            f"H26 requires the calibrated 132-SM H100, got {props.multi_processor_count}"
        )

    weights = h25.reference.generate_weights(h25.reference.WEIGHTS_SEED)
    state = h25.base.prepare(weights)
    if not state.get("mine") or not state.get("merged"):
        raise RuntimeError("exact E04 merged incumbent unavailable")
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
    padded_rows = h25.CHUNK * total_chunks
    if grid > h25.SMS:
        raise RuntimeError(
            f"cooperative capacity impossible before compile: grid {grid} > {h25.SMS}"
        )

    packed_x = torch.empty(
        (h25.base.N_LOCAL, h25.BS, h25.HIDDEN),
        dtype=torch.bfloat16,
        device="cuda",
    )
    packed_inter = torch.empty_like(packed_x)
    checksums = torch.empty(
        grid * h25.BLOCK, dtype=torch.int32, device="cuda"
    )
    mismatch = torch.zeros(1, dtype=torch.int32, device="cuda")

    module = cp.RawModule(
        code=h25.CUDA_SRC,
        options=("--std=c++17", "-arch=sm_90a"),
        enable_cooperative_groups=True,
    )
    pack_kernel = module.get_function("h25_pack")
    validate_kernel = module.get_function("h25_validate")
    timed_kernel = module.get_function("h25_timed")
    for fn in (validate_kernel, timed_kernel):
        fn.max_dynamic_shared_size_bytes = h25.DYNAMIC_SMEM_BYTES

    attrs = timed_kernel.attributes
    occupancy = int(
        cp.cuda.driver.occupancyMaxActiveBlocksPerMultiprocessor(
            h25._fptr(timed_kernel), h25.BLOCK, h25.DYNAMIC_SMEM_BYTES
        )
    )
    resources = {
        "registers": int(attrs.get("num_regs", -1)),
        "local_bytes": int(attrs.get("local_size_bytes", -1)),
        "static_shared_bytes": int(attrs.get("shared_size_bytes", -1)),
        "dynamic_shared_bytes": h25.DYNAMIC_SMEM_BYTES,
        "occupancy_cta_per_sm": occupancy,
        "cooperative_capacity_ctas": occupancy * h25.SMS,
    }

    pack_args = (
        np.uint64(inp[0].data_ptr()),
        np.uint64(route_bufs["cnt"].data_ptr()),
        np.uint64(route_bufs["lst"].data_ptr()),
        np.int32(h25.BS),
        np.uint64(packed_x.data_ptr()),
    )
    floor_args = (
        np.uint64(route_bufs["cnt"].data_ptr()),
        np.int32(h25.BS),
        np.uint64(packed_x.data_ptr()),
        np.uint64(packed_inter.data_ptr()),
        np.uint64(checksums.data_ptr()),
        np.uint64(mismatch.data_ptr()),
    )

    def pack_fn():
        h25._launch(cp, pack_kernel, h25.base.N_LOCAL, pack_args)

    def validate_fn():
        pack_fn()
        h25._launch(
            cp,
            validate_kernel,
            grid,
            floor_args,
            h25.DYNAMIC_SMEM_BYTES,
        )
        return checksums

    def timed_fn():
        pack_fn()
        h25._launch(
            cp,
            timed_kernel,
            grid,
            floor_args,
            h25.DYNAMIC_SMEM_BYTES,
        )
        return checksums

    mismatch.zero_()
    validate_fn()
    torch.cuda.synchronize()
    pack_ok = h25._pack_exact(data, counts, route_bufs["lst"], packed_x)
    validation_mismatches = int(mismatch.item())
    first = timed_fn().clone()
    second = timed_fn().clone()
    torch.cuda.synchronize()
    repeat_exact = bool(torch.equal(first, second))

    mapping = {
        "bs": h25.BS,
        "seed": h25.SEED,
        "counts": counts,
        "routes": sum(counts),
        "active_experts": sum(v > 0 for v in counts),
        "chunks": chunks,
        "total_chunks": total_chunks,
        "padded_rows": padded_rows,
        "grid_ctas": grid,
        "global_bytes": 2_490_368 * total_chunks,
        "shared_read_bytes": 96 * (1 << 20) * total_chunks,
        "local_mbarrier_handoffs": 2 * grid,
        "cooperative_grid_handoffs": 1,
    }
    validity_gate = (
        pack_ok
        and validation_mismatches == 0
        and repeat_exact
        and resources["local_bytes"] == 0
        and occupancy == 1
        and resources["cooperative_capacity_ctas"] >= grid
    )
    result = {
        "experiment": "H26 persistent full-X missing timing",
        "script_sha256": script_hash,
        "h25_cuda_source_sha256": hashlib.sha256(
            h25.CUDA_SRC.encode("utf-8")
        ).hexdigest(),
        "mapping": mapping,
        "resources": resources,
        "validation": {
            "pack_byte_exact": pack_ok,
            "bulk_load_mismatches": validation_mismatches,
            "checksum_repeat_exact": repeat_exact,
        },
        "validity_gate": validity_gate,
        "diagnostics": {
            "total_shared_bytes": (
                resources["static_shared_bytes"]
                + resources["dynamic_shared_bytes"]
            ),
            "h25_registered_shared_estimate_bytes": 131_080,
        },
        "promotion_model": {
            "incumbent_h24_seed505_us": h25.INCUMBENT_US,
            "affected_load_required_speedup": 1.02 ** (6.0 / 4.0),
            "complete_bs32_ceiling_us": COMPLETE_CEILING_US,
            "complete_ratio_ceiling": COMPLETE_RATIO_CEILING,
            "note": (
                "A necessary complete-candidate ceiling, not an additive "
                "prediction for omitted work."
            ),
        },
    }
    output = h25.ROOT / "h100_out" / "moe_h26_persistent_x_timing.json"
    output.parent.mkdir(exist_ok=True)
    if not validity_gate:
        output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
        print(json.dumps(result, indent=2, sort_keys=True), flush=True)
        raise SystemExit("H26 validity/capacity gate failed")

    full_bufs = h25.base._alloc(h25.BS, "cuda", h25.base.N_LOCAL * 2)
    incumbent_spec = state["plans"][h25.base._bucket(h25.BS)]["m"]

    def incumbent_fn():
        h25.base._launch_route(state, inp, full_bufs)
        h25.base._launch_merged(state, incumbent_spec, inp, full_bufs)
        h25.base._launch_fin(state, inp, full_bufs)
        return full_bufs["out"]

    timer = h25.Timer(h25.REPS)
    stage_us, incumbent_us, _ = timer.paired(timed_fn, incumbent_fn)
    stage_ratio = stage_us / incumbent_us
    calibration_ok = (
        h25.INCUMBENT_US * (1.0 - h25.INCUMBENT_TOL)
        <= incumbent_us
        <= h25.INCUMBENT_US * (1.0 + h25.INCUMBENT_TOL)
    )
    necessary_condition = (
        calibration_ok
        and stage_us <= COMPLETE_CEILING_US
        and stage_ratio <= COMPLETE_RATIO_CEILING
    )
    result["timing"] = {
        "method": (
            f"bench.Timer({h25.REPS}), alternating stage/incumbent, cold L2"
        ),
        "stage_us": stage_us,
        "incumbent_us": incumbent_us,
        "stage_over_incumbent": stage_ratio,
        "calibration_ok": calibration_ok,
        "complete_ceiling_us": COMPLETE_CEILING_US,
        "complete_ratio_ceiling": COMPLETE_RATIO_CEILING,
    }
    result["complete_candidate_necessary_condition"] = necessary_condition
    output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, indent=2, sort_keys=True), flush=True)
    if not necessary_condition:
        raise SystemExit(
            "H26 measured stage already exceeds the complete-candidate ceiling"
        )


if __name__ == "__main__":
    main()
