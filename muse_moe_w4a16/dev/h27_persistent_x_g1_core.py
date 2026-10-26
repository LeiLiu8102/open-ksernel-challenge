"""H27: add the complete production G1 core to H26's persistent-X stage.

The 120-CTA ownership, activation pack/bulk loads, cooperative handoff, and G2
shared-read floor remain unchanged.  Each CTA shard additionally streams its
exact 64 W13 tiles, decodes all NVFP4 weights/scales, executes every production
G1 MMA, and writes the real SiLU(gate)*up intermediate.  The valid intermediate
rows are checked bit-for-bit against E04's family-B G1 before timing.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch

import h25_persistent_x_floor as h25
import h26_persistent_x_timing as h26
from probe import Probe


REPS = 40
H26_STAGE_US = 124.415997


CUDA_APPEND = r"""
__device__ __forceinline__ U4 h27_ld_stream(const U4* p) {
  U4 r;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
  return r;
}

__device__ __forceinline__ U4 h27_ld_nc(const void* p) {
  U4 r;
  asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
  return r;
}

__device__ __forceinline__ u32 h27_prmt0(u32 a, u32 sel) {
  u32 d;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(0u), "r"(sel));
  return d;
}

__device__ __forceinline__ u32 h27_bmul(u32 a, u32 b) {
  u32 d;
  asm("fma.rn.bf16x2 %0, %1, %2, %3;"
      : "=r"(d) : "r"(a), "r"(b), "r"(0x80008000u));
  return d;
}

__device__ __forceinline__ void h27_mma16816(
    float* c, u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
               "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ u16 h27_f2bf(float f) {
  u16 r;
  asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(r) : "f"(f));
  return r;
}

__device__ __forceinline__ void h27_group_scales(
    const U4& sc, int d, u32& s_lo, u32& s_hi) {
  const u32 sw = (d < 2) ? sc.x : (d < 4) ? sc.y : (d < 6) ? sc.z : sc.w;
  s_lo = h27_prmt0(sw, (d & 1) ? 0x4242u : 0x4040u) * 16u + 0x70007000u;
  s_hi = h27_prmt0(sw, (d & 1) ? 0x4343u : 0x4141u) * 16u + 0x70007000u;
}

__device__ __forceinline__ void h27_group_mma(
    float (&acc)[2][4], const U4& w, u32 s_lo, u32 s_hi,
    const U4 (&xc)[2][2], int ntl) {
  const u32 wv[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const u32 q = wv[j];
    u32 a0 = q & 0x81C081C0u;
    u32 a1 = (q << 3) & 0x81C081C0u;
    u32 a2 = ((q << 6) & 0x01C001C0u) | ((q << 2) & 0x80008000u);
    u32 a3 = ((q >> 3) & 0x01C001C0u) | ((q << 1) & 0x80008000u);
    a0 = h27_bmul(a0, s_lo);
    a2 = h27_bmul(a2, s_lo);
    a1 = h27_bmul(a1, s_hi);
    a3 = h27_bmul(a3, s_hi);
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
      if (nt < ntl) {
        const U4& xv = xc[nt][j >> 1];
        const u32 b0 = (j & 1) ? xv.z : xv.x;
        const u32 b1 = (j & 1) ? xv.w : xv.y;
        h27_mma16816(acc[nt], a0, a1, a2, a3, b0, b1);
      }
    }
  }
}

template <bool VALIDATE>
__device__ __forceinline__ void h27_stage(
    const int* __restrict__ counts, int M,
    const U4* __restrict__ packed_x,
    const U4* __restrict__ w1q, const U4* __restrict__ w1s,
    const float* __restrict__ g1s, U4* __restrict__ packed_inter,
    u32* __restrict__ checksums, u32* __restrict__ mismatch) {
  __shared__ __align__(8) u64 barrier;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int shard = blockIdx.x & 7;
  const int chunk_id = blockIdx.x >> 3;

  const int count = counts[lane];
  const int chunks = (count + 15) / 16;
  int prefix = chunks;
#pragma unroll
  for (int offset = 1; offset < 32; offset <<= 1) {
    const int value = __shfl_up_sync(0xffffffffu, prefix, offset);
    if (lane >= offset) prefix += value;
  }
  const int expert = __popc(__ballot_sync(0xffffffffu, prefix <= chunk_id));
  const int local_chunk = chunk_id - __shfl_sync(
      0xffffffffu, prefix - chunks, expert);
  const int row0 = local_chunk * 16;
  const int valid_rows = min(16, count - row0);
  const int ntl = min(2, (valid_rows + 7) >> 3);
  const size_t tile_q = ((size_t)expert * M + row0) * 512;
  const U4* xsrc = packed_x + tile_q;
  U4* isrc = packed_inter + tile_q;
  u16* inter16 = (u16*)packed_inter;
  const u32 bar = smem_u32(&barrier);
  u32 fold = 0x9e3779b9u ^ (u32)blockIdx.x ^ (u32)tid;
  u32 errors = 0;

  if (tid == 0)
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(bar));
  __syncthreads();

  load_tile(xsrc, bar, 0);
  if (VALIDATE) {
    for (int q = tid; q < 8192; q += 128)
      errors += !same(lds128(dynamic_smem + q * 16), xsrc[q]);
  }

  // Each shard owns 64 W13 tiles: 16 groups of one tile per warp.
#pragma unroll 1
  for (int tile_group = 0; tile_group < 16; ++tile_group) {
    const int tile = shard * 64 + tile_group * 4 + warp;
    const size_t tix = (size_t)expert * 512 + tile;
    const U4* wp = w1q + tix * (64 * 32) + lane;
    const U4* sp = w1s + tix * (8 * 32) + lane;
    float acc[2][4];
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
#pragma unroll
      for (int i = 0; i < 4; ++i) acc[nt][i] = 0.f;
    }
#pragma unroll 1
    for (int sg = 0; sg < 8; ++sg) {
      const U4 sc = h27_ld_nc(sp + sg * 32);
#pragma unroll
      for (int d = 0; d < 8; ++d) {
        const int group = sg * 8 + d;
        const int col = group * 64 + t * 16;
        const int q0 = (g * 4096 + col) >> 3;
        const int q1 = ((g + 8) * 4096 + col) >> 3;
        U4 xc[2][2];
        xc[0][0] = lds128(dynamic_smem + q0 * 16);
        xc[0][1] = lds128(dynamic_smem + (q0 + 1) * 16);
        if (ntl > 1) {
          xc[1][0] = lds128(dynamic_smem + q1 * 16);
          xc[1][1] = lds128(dynamic_smem + (q1 + 1) * 16);
        }
        const U4 w = h27_ld_stream(wp + group * 32);
        u32 s_lo, s_hi;
        h27_group_scales(sc, d, s_lo, s_hi);
        h27_group_mma(acc, w, s_lo, s_hi, xc, ntl);
      }
    }
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int row = nt * 8 + 2 * t + h;
        if (row < valid_rows) {
          const float gt = acc[nt][h] * g1s[expert];
          const float up = acc[nt][2 + h] * g1s[expert];
          const float hv = gt / (1.f + __expf(-gt)) * up;
          inter16[((size_t)expert * M + row0 + row) * 4096
                  + tile * 8 + g] = h27_f2bf(hv);
          fold ^= __float_as_uint(acc[nt][h]) + (u32)(tile * 131 + row);
        }
      }
    }
    // The fixed-size G2 bulk load needs initialized padding, not extra MMA.
    // Repeat the final valid BF16 row exactly as the activation pack does.
    __syncwarp();
    if (lane < 8) {
      const size_t src = ((size_t)expert * M + row0 + valid_rows - 1) * 4096
                         + tile * 8 + lane;
      for (int row = valid_rows; row < 16; ++row)
        inter16[((size_t)expert * M + row0 + row) * 4096
                + tile * 8 + lane] = inter16[src];
    }
  }

  __threadfence();
  cg::this_grid().sync();

  load_tile(isrc, bar, 1);
  if (VALIDATE) {
    for (int q = tid; q < 8192; q += 128)
      errors += !same(lds128(dynamic_smem + q * 16), isrc[q]);
  }

  // Keep H26's exact production-count G2 activation reads unchanged.
#pragma unroll 1
  for (int tile_group = 0; tile_group < 8; ++tile_group) {
#pragma unroll 1
    for (int group = 0; group < 64; ++group) {
      const int col = group * 64 + t * 16;
      const int q0 = (g * 4096 + col) >> 3;
      const int q1 = ((g + 8) * 4096 + col) >> 3;
      const U4 a = lds128(dynamic_smem + q0 * 16);
      const U4 b = lds128(dynamic_smem + (q0 + 1) * 16);
      const U4 c = lds128(dynamic_smem + q1 * 16);
      const U4 d = lds128(dynamic_smem + (q1 + 1) * 16);
      fold ^= a.w ^ b.z ^ c.y ^ d.x;
    }
  }

  checksums[(size_t)blockIdx.x * 128 + tid] = fold;
  if (VALIDATE && errors) atomicAdd(mismatch, errors);
  __syncthreads();
  if (tid == 0)
    asm volatile("mbarrier.inval.shared::cta.b64 [%0];" :: "r"(bar));
}

extern "C" __global__ void __launch_bounds__(128)
h27_validate(const int* counts, int M, const U4* packed_x,
             const U4* w1q, const U4* w1s, const float* g1s,
             U4* packed_inter, u32* checksums, u32* mismatch) {
  h27_stage<true>(counts, M, packed_x, w1q, w1s, g1s,
                  packed_inter, checksums, mismatch);
}

extern "C" __global__ void __launch_bounds__(128)
h27_timed(const int* counts, int M, const U4* packed_x,
          const U4* w1q, const U4* w1s, const float* g1s,
          U4* packed_inter, u32* checksums, u32* mismatch) {
  h27_stage<false>(counts, M, packed_x, w1q, w1s, g1s,
                   packed_inter, checksums, mismatch);
}
"""


def _valid_intermediate_exact(
    counts: tuple[int, ...], route_list: torch.Tensor,
    packed: torch.Tensor, control: torch.Tensor,
) -> bool:
    routes = route_list.view(h25.base.N_LOCAL, h25.BS)
    for expert, count in enumerate(counts):
        for row in range(count):
            pair = int(routes[expert, row].item())
            if not torch.equal(packed[expert, row], control[pair]):
                return False
    return True


def _run(probe: Probe) -> None:
    import cupy as cp

    script_hash = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    props = torch.cuda.get_device_properties(0)
    if props.multi_processor_count != h25.SMS:
        raise RuntimeError(
            f"H27 requires the calibrated 132-SM H100, got {props.multi_processor_count}"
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
    if grid > h25.SMS:
        raise RuntimeError(f"cooperative grid {grid} exceeds {h25.SMS}")

    packed_x = torch.empty(
        (h25.base.N_LOCAL, h25.BS, h25.HIDDEN),
        dtype=torch.bfloat16,
        device="cuda",
    )
    packed_inter = torch.empty_like(packed_x)
    checksums = torch.empty(grid * h25.BLOCK, dtype=torch.int32, device="cuda")
    mismatch = torch.zeros(1, dtype=torch.int32, device="cuda")

    module = probe.compile(
        h25.CUDA_SRC + CUDA_APPEND,
        options=("--std=c++17", "-arch=sm_90a"),
        enable_cooperative_groups=True,
    )
    pack_kernel = module.get_function("h25_pack")
    floor_kernel = module.get_function("h25_timed")
    validate_kernel = module.get_function("h27_validate")
    timed_kernel = module.get_function("h27_timed")
    for fn in (floor_kernel, validate_kernel, timed_kernel):
        fn.max_dynamic_shared_size_bytes = h25.DYNAMIC_SMEM_BYTES

    resources = probe.resources(
        "h27_timed",
        timed_kernel,
        threads=h25.BLOCK,
        dynamic_shared=h25.DYNAMIC_SMEM_BYTES,
    )
    occupancy = int(resources["ctas_per_sm"])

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
    stage_args = (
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
            cp, timed_kernel, grid, stage_args, h25.DYNAMIC_SMEM_BYTES
        )
        return checksums

    def floor_fn():
        pack_fn()
        h25._launch(
            cp, floor_kernel, grid, floor_args, h25.DYNAMIC_SMEM_BYTES
        )
        return checksums

    with probe.phase("checking"):
        mismatch.zero_()
        pack_fn()
        h25._launch(
            cp, validate_kernel, grid, stage_args, h25.DYNAMIC_SMEM_BYTES
        )
        torch.cuda.synchronize()
        pack_ok = h25._pack_exact(data, counts, route_bufs["lst"], packed_x)
        validation_mismatches = int(mismatch.item())

        control = h25.base._alloc(h25.BS, "cuda")
        control["cnt"] = route_bufs["cnt"]
        control["lst"] = route_bufs["lst"]
        h25.base._launch_gemm(state, 1, ("b", 2, 1, 4), inp, control)
        torch.cuda.synchronize()
        g1_exact = _valid_intermediate_exact(
            counts, route_bufs["lst"], packed_inter, control["inter"]
        )

        first = candidate_fn().clone()
        second = candidate_fn().clone()
        torch.cuda.synchronize()
        repeat_exact = bool(torch.equal(first, second))

    probe.result.update({
        "implementation": "persistent-X plus complete G1 core",
        "script_sha256_at_runtime": script_hash,
        "h25_cuda_source_sha256": hashlib.sha256(
            h25.CUDA_SRC.encode("utf-8")
        ).hexdigest(),
        "mapping": {
            "bs": h25.BS,
            "seed": h25.SEED,
            "counts": counts,
            "routes": sum(counts),
            "active_experts": sum(v > 0 for v in counts),
            "chunks": chunks,
            "total_chunks": total_chunks,
            "grid_ctas": grid,
            "g1_tiles_per_cta": 64,
            "g1_k_groups_per_tile": 64,
            "g1_hmma_per_warp_group": 4,
            "g2_floor_tile_groups_per_cta": 8,
        },
        "promotion_model": {
            "complete_bs32_ceiling_us": h26.COMPLETE_CEILING_US,
            "complete_ratio_ceiling": h26.COMPLETE_RATIO_CEILING,
            "historical_h26_stage_us": H26_STAGE_US,
            "note": (
                "H27 is still incomplete: it executes the complete G1 core "
                "and G2 activation floor, but no G2 weight/decode/MMA/epilogue."
            ),
        },
    })
    probe.save()
    probe.check(
        "pack_byte_exact", pack_ok,
        observed=pack_ok,
        reason="expert-major activation pack must preserve every valid BF16 row",
    )
    probe.check(
        "bulk_loads", validation_mismatches == 0,
        observed=validation_mismatches,
        reason="both 128-KiB bulk loads must reproduce their global sources",
    )
    probe.check(
        "g1_output", g1_exact,
        observed=g1_exact,
        reason="every valid G1 BF16 intermediate row must match E04 bit-for-bit",
    )
    probe.check(
        "repeatability", repeat_exact,
        observed=repeat_exact,
        reason="the complete per-thread checksum must repeat bit-for-bit",
    )
    probe.check(
        "zero_spill", resources["local_bytes"] == 0,
        observed=resources["local_bytes"],
        reason="local-memory spills would add unregistered traffic",
    )
    probe.check(
        "one_cta_residency", occupancy == 1,
        observed=occupancy,
        reason="the registered cooperative topology requires one CTA per SM",
    )
    probe.check(
        "cooperative_capacity", resources["block_capacity"] >= grid,
        observed={"capacity": resources["block_capacity"], "grid": grid},
        reason="all CTAs must be simultaneously resident for the grid handoff",
    )
    probe.check(
        "shared_padding", True,
        kind="diagnostic",
        observed={
            "static": resources["static_shared_bytes"],
            "dynamic": resources["dynamic_shared_bytes"],
        },
        reason="compiler padding is reported; launch capacity is the validity predicate",
    )

    full_bufs = h25.base._alloc(
        h25.BS, "cuda", h25.base.N_LOCAL * 2
    )
    incumbent_spec = state["plans"][h25.base._bucket(h25.BS)]["m"]

    def incumbent_fn():
        h25.base._launch_route(state, inp, full_bufs)
        h25.base._launch_merged(state, incumbent_spec, inp, full_bufs)
        h25.base._launch_fin(state, inp, full_bufs)
        return full_bufs["out"]

    timer = h25.Timer(REPS)
    primary = probe.paired(
        "h27_vs_e04_complete", candidate_fn, incumbent_fn,
        reps=REPS, timer=timer,
    )
    overlap = probe.paired(
        "h27_vs_h26_floor", candidate_fn, floor_fn,
        reps=REPS, timer=timer,
    )
    stage_us = primary["candidate_us"]
    incumbent_us = primary["control_us"]
    stage2_us = overlap["candidate_us"]
    floor_us = overlap["control_us"]
    stage_ratio = stage_us / incumbent_us
    calibration_ok = (
        h25.INCUMBENT_US * (1.0 - h25.INCUMBENT_TOL)
        <= incumbent_us
        <= h25.INCUMBENT_US * (1.0 + h25.INCUMBENT_TOL)
    )
    necessary_condition = (
        calibration_ok
        and stage_us <= h26.COMPLETE_CEILING_US
        and stage_ratio <= h26.COMPLETE_RATIO_CEILING
    )
    probe.result["interpretation"] = {
        "stage_us_vs_incumbent_pair": stage_us,
        "incumbent_us": incumbent_us,
        "stage_over_incumbent": stage_ratio,
        "stage_us_vs_floor_pair": stage2_us,
        "h26_floor_us_same_session": floor_us,
        "measured_g1_increment_us": stage2_us - floor_us,
        "calibration_ok": calibration_ok,
        "complete_ceiling_us": h26.COMPLETE_CEILING_US,
        "remaining_to_complete_ceiling_us": h26.COMPLETE_CEILING_US - stage_us,
    }
    probe.save()
    probe.check(
        "incumbent_calibration", calibration_ok,
        observed=incumbent_us,
        reason="E04 control must remain within 10% of H24's 157.568 us",
    )
    probe.check(
        "incomplete_stage_necessary_condition", necessary_condition,
        kind="diagnostic",
        observed={
            "stage_us": stage_us,
            "ceiling_us": h26.COMPLETE_CEILING_US,
            "ratio": stage_ratio,
            "ratio_ceiling": h26.COMPLETE_RATIO_CEILING,
        },
        reason=(
            "a miss rejects this combined G1 implementation; a pass only "
            "authorizes adding the production G2 core"
        ),
    )
    if necessary_condition:
        probe.conclude(
            "promising",
            "complete G1 plus the G2 activation floor fits the complete-candidate ceiling",
        )
    else:
        probe.conclude(
            "implementation_failed",
            "the valid incomplete stage already exceeds the complete-candidate ceiling",
        )


def main() -> None:
    with Probe("H27", __file__) as probe:
        _run(probe)


if __name__ == "__main__":
    main()
