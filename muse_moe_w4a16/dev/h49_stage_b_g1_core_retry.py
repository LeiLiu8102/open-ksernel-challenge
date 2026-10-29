"""H49 -- mechanical retry of H48 after a pure transport failure (SSH connection timeout to the
H100 endpoint before any GPU work started; see the H48 EXPERIMENTS.md entry). No source, logic,
hypothesis or gate differs from H48 -- only the experiment/module-cache labels below changed, the
same convention H45 and H47 used for their own retries.

H48 -- Stage B sub-step 1 (tools/h100/ARCHITECTURE_GATE.md): restore real NVFP4 dequant +
HMMA accumulation + SiLU(gate)*up for G1, on top of H47's read-once-per-active-expert traffic
win, gated by the full official correctness checker.

Mechanism (deliberately NOT a single CUDA launch, unlike H46/H47's diagnostic floor -- see the
H48 EXPERIMENTS.md entry for why): a host-computed hot/cold split of the SAME real per-expert
counts H44/H45/H46/H47 always used (`production_counts`), reusing production's own already-
validated device functions (`group_mma`, `group_scales`, `epilogue<1,NT>`, `b_item<MODE,NT,R>`)
completely unchanged:

- "cold" experts (routed-token count ce <= 32): the EXISTING, already-compiled `gb1_n4_r1`
  kernel (NT=4, TM=32), launched once over all 32 local experts with a cnt copy that zeroes the
  hot ones. ce<=32 always fits in exactly one `b_item` call (one weight-tile read) at NT=4.
  Zero new CUDA for this path.
- "hot" experts (ce > 32): one NEW explicit instantiation of the SAME `b_item<1, NT=8, R=1>`
  template (TM=64; not in production's compiled B_SPECS, which stop at NT=4), invoked by a
  tiny new wrapper kernel over a host-built flat item list (expert, tile-group, col0, ce).
  ce<=64 fits in one chunk (one weight-tile read); larger ce gracefully degrades to multiple
  chunks of the same kernel (same re-read cost as today, just at TM=64 instead of TM=16).

Both buckets write into the SAME `inter`/`yout`/`ss` buffers at disjoint expert-owned rows (no
race). G2 and finalize are the UNCHANGED production kernels, fed by this new G1's `inter`
output -- per H46/H47's registered scope, G2/finalize are not part of this gate.

Because `group_mma`'s K-reduction is a sequence of independent per-token-group (`nt`)
accumulators processed in the same K16-group order regardless of NT, this candidate's `inter`
output should be BYTE-IDENTICAL to the unchanged control's, not just tolerance-matched -- a much
stronger, cheaper-to-debug oracle than a fresh FP32-reference comparison. That byte-exact gate
plus the official checker on bs1/8/16/4/33/257/128-skewed (gated at bs1/8/16 per the coordinator's
instruction, plus the project's own 5 official TASK.md tests) make this a correctness-gated core,
not a diagnostic shortcut.
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROBLEM = HERE.parent
ROOT = PROBLEM.parent
sys.path.insert(0, str(PROBLEM))
sys.path.insert(0, str(ROOT / "tools" / "h100"))
BASE = HERE / "versions/submission_h40_static.py"

HOT_THRESHOLD = 32          # ce <= 32 -> cold (existing gb1_n4_r1); ce > 32 -> hot (new NT=8)
HOT_NT = 8
HOT_CAP = HOT_NT * 8        # 64 routed tokens covered by one hot chunk (one weight-tile read)
COLD_SPEC = ("b", 4, 1)     # existing compiled kernel gb1_n4_r1

HOT_KERNEL_SRC = r"""
// H48: one new explicit instantiation of production's own b_item<MODE,NT,R> template at NT=8
// (not in B_SPECS, which stops at NT=4), dispatched from a host-built flat item list instead of
// b_item's usual device-side per-expert prefix-sum scan. No new dequant/MMA/epilogue math.
extern "C" __global__ void __launch_bounds__(128) hot_g1_n8_r1(
    const U4* __restrict__ wq, const U4* __restrict__ wsf, const float* __restrict__ gsc,
    const u16* __restrict__ src, int M, const int* __restrict__ list,
    u16* __restrict__ inter, float* __restrict__ yout, float* __restrict__ ss, const float* __restrict__ nw1,
    const int* __restrict__ item_e, const int* __restrict__ item_tgi, const int* __restrict__ item_col0,
    const int* __restrict__ item_ce)
{
  const int item = blockIdx.x;
  const int e = item_e[item];
  const int tgi = item_tgi[item];
  const int col0 = item_col0[item];
  const int ce = item_ce[item];
  b_item<1, 8, 1>(wq, wsf, gsc[e], src, 512, e, tgi, col0, ce, list + (size_t)e * M, inter, yout, ss, nw1,
                  nullptr, 0);
}
"""


def _extract_cuda_src_text() -> str:
    """CPU-only (no torch/cupy): pull submission_h40_static.py's CUDA_SRC literal by text, the
    same string `sub.CUDA_SRC` holds once the module is executed."""
    text = BASE.read_text()
    marker = 'CUDA_SRC = r"""'
    start = text.index(marker) + len(marker)
    end = text.index('"""', start)
    return text[start:end]


def _build_hot_items(ce_list, active, device):
    import torch
    item_e, item_tgi, item_col0, item_ce = [], [], [], []
    for e in active:
        ce = ce_list[e]
        if ce <= HOT_THRESHOLD:
            continue
        nchunks = (ce + HOT_CAP - 1) // HOT_CAP
        for chunk in range(nchunks):
            col0 = chunk * HOT_CAP
            for tgi in range(128):  # ntiles(512) / TPC(4*R=4) = 128 tile-groups per expert
                item_e.append(e)
                item_tgi.append(tgi)
                item_col0.append(col0)
                item_ce.append(ce)

    def mk(xs):
        if not xs:
            return torch.empty(0, dtype=torch.int32, device=device)
        return torch.tensor(xs, dtype=torch.int32, device=device)

    return mk(item_e), mk(item_tgi), mk(item_col0), mk(item_ce), len(item_e)


def _run_candidate_g1(sub, state, inp, bufs, hot_fn, hot_smem, hot_items, cold_ctas):
    import torch
    from probe import Probe

    item_e, item_tgi, item_col0, item_ce, num_hot_items = hot_items
    x = inp[0]
    m = x.shape[0]
    sub._launch_route(state, inp, bufs)
    cnt_cold = torch.where(bufs["cnt"] > HOT_THRESHOLD, torch.zeros_like(bufs["cnt"]), bufs["cnt"])
    cold_bufs = dict(bufs)
    cold_bufs["cnt"] = cnt_cold
    sub._launch_gemm(state, 1, COLD_SPEC + (cold_ctas,), inp, cold_bufs)
    if num_hot_items:
        hot_args = (sub._p(state["w13q"]), sub._p(state["w13s"]), sub._p(state["g13"]), sub._p(x), sub._i(m),
                    sub._p(bufs["lst"]), sub._p(bufs["inter"]), sub._p(bufs["y"]), sub._p(bufs["ss"]),
                    sub._p(state["nw1"]), sub._p(item_e), sub._p(item_tgi), sub._p(item_col0), sub._p(item_ce))
        Probe.launch(hot_fn, (num_hot_items,), (128,), hot_args, shared_mem=hot_smem)


def main() -> None:
    import torch
    import reference
    from h31_conditional_fused_finalize import _load
    from h34_item_n_specialization import production_counts
    from probe import Probe

    sub = _load(BASE, "h49_current")
    with Probe("H49", __file__) as probe:
        weights = reference.generate_weights(reference.WEIGHTS_SEED)
        state = sub.prepare(weights)
        probe.check("current_fast", bool(state.get("mine") and state.get("merged")),
                    reason="optimized production control must be the real fast path, not an SGLang fallback")

        data = reference.generate_input(256, "ep8", seed=777)
        ok, msg = reference.check_implementation(data, sub.kernel_fn(data, state), weights)
        probe.check("full_control", ok, observed=msg, reason="current complete path correct on this exact cohort")

        counts = production_counts(data)
        ce = counts["expert_counts"]
        active = [e for e in range(32) if ce[e] > 0]
        hot = [e for e in active if ce[e] > HOT_THRESHOLD]
        cold = [e for e in active if ce[e] <= HOT_THRESHOLD]
        probe.check("representative_hot", len(hot) >= 2, observed=ce,
                    reason="registered hot coverage must match H42/H44/H46/H47's bs256/seed777 cohort")

        combined_src = sub.CUDA_SRC + HOT_KERNEL_SRC
        assert sub.CUDA_SRC == _extract_cuda_src_text(), "CUDA_SRC text extraction must match the loaded module"
        module = probe.compile(combined_src, options=("--std=c++17",))
        hot_fn = module.get_function("hot_g1_n8_r1")
        hot_smem = sub._smem_bytes(("b", HOT_NT, 1))
        hot_res = probe.resources("hot_g1_n8_r1", hot_fn, threads=128, dynamic_shared=hot_smem)
        probe.check("hot_launchable", hot_res["ctas_per_sm"] > 0, observed=hot_res,
                    reason="the new NT=8 hot-expert kernel must fit an ordinary independent launch")
        probe.check("hot_no_local_spill", hot_res["local_bytes"] == 0, kind="diagnostic", observed=hot_res,
                    reason="report local-memory spill at NT=8; not a hard gate per ARCHITECTURE_GATE.md")

        cold_smem = sub._smem_bytes(COLD_SPEC)
        cold_ctas = state["k"].occupancy("gb1_n4_r1", cold_smem)
        probe.check("cold_launchable", cold_ctas > 0, observed=cold_ctas,
                    reason="existing production gb1_n4_r1 kernel must fit an ordinary independent launch")

        inp = sub._prep_inputs(data)
        hot_items = _build_hot_items(ce, active, "cuda")
        num_hot_items = hot_items[4]

        cand_bufs = sub._alloc(256, "cuda")
        control_bufs = sub._alloc(256, "cuda")

        def candidate():
            _run_candidate_g1(sub, state, inp, cand_bufs, hot_fn, hot_smem, hot_items, cold_ctas)

        def control():
            sub._launch_route(state, inp, control_bufs)
            sub._launch_gemm(state, 1, ("b", 2, 1, 4), inp, control_bufs)

        with probe.phase("checking"):
            control()
            candidate()
            torch.cuda.synchronize()
            probe.check("cnt_matches_reference", cand_bufs["cnt"].cpu().tolist() == ce, observed=ce,
                        reason="route_kernel's per-expert counts match the CPU reference used to size hot/cold buckets")

            ids_flat = data["topk_ids"].flatten()
            local = ids_flat - data["config"]["local_start"]
            valid_idx = ((local >= 0) & (local < 32)).nonzero(as_tuple=True)[0]
            inter_match = torch.equal(cand_bufs["inter"][valid_idx], control_bufs["inter"][valid_idx])
            probe.check("inter_byte_exact_vs_control", inter_match, observed={"rows_checked": int(valid_idx.numel())},
                        reason="real dequant+HMMA+SiLU G1 output must be byte-identical to the unchanged control "
                               "(same math, same K-reduction order, only dispatch/grouping differs)")

            saved_inter = cand_bufs["inter"][valid_idx].clone()
            candidate()
            torch.cuda.synchronize()
            probe.check("g1_repeat", torch.equal(cand_bufs["inter"][valid_idx], saved_inter),
                        reason="G1 output repeats exactly across two eager calls")

            bucket = sub._bucket(256)
            sub._launch_gemm(state, 2, state["plans"][bucket]["g2"], inp, cand_bufs)
            sub._launch_fin(state, inp, cand_bufs)
            torch.cuda.synchronize()
            ok, msg = reference.check_implementation(data, cand_bufs["out"], weights)
            probe.check("composed_full_correctness", ok, observed=msg,
                        reason="new G1 core + unchanged production G2/finalize must pass the official checker "
                               "on the exact registered bs256/seed777 cohort")

            # Gated per the coordinator: at least bs1/8/16, plus the project's 5 official TASK.md tests
            # (bs4, bs33, bs257, bs128-skewed, bs1 -- bs1 shared). Correctness-only, not timed.
            extra_cases = [(1, 9001, "normal"), (8, 9002, "normal"), (16, 9003, "normal"),
                          (4, 9004, "normal"), (33, 9005, "normal"), (257, 9006, "normal"), (128, 9007, "skewed")]
            for bs, seed, dist in extra_cases:
                d2 = reference.generate_input(bs, "ep8", seed=seed, dist=dist)
                c2 = production_counts(d2)
                ce2 = c2["expert_counts"]
                active2 = [e for e in range(32) if ce2[e] > 0]
                inp2 = sub._prep_inputs(d2)
                hot_items2 = _build_hot_items(ce2, active2, "cuda")
                b2 = sub._alloc(bs, "cuda")
                _run_candidate_g1(sub, state, inp2, b2, hot_fn, hot_smem, hot_items2, cold_ctas)
                bucket2 = sub._bucket(bs)
                sub._launch_gemm(state, 2, state["plans"][bucket2]["g2"], inp2, b2)
                sub._launch_fin(state, inp2, b2)
                torch.cuda.synchronize()
                ok2, msg2 = reference.check_implementation(d2, b2["out"], weights)
                probe.check(f"correctness_bs{bs}_{dist}", ok2, observed=msg2,
                            reason=f"new G1 core composed pipeline correct at bs={bs} dist={dist} "
                                   f"(active={len(active2)}, hot_items={hot_items2[4]})")

        timing = probe.paired("stage_b_g1_core_vs_current_g1", candidate, control, reps=32)

        probe.result["work"] = {
            "expert_counts": ce, "active_experts": len(active), "hot_experts": hot, "cold_experts": cold,
            "routes": counts["routes"], "chunks16_current": counts["chunks16"],
            "num_hot_items": num_hot_items, "cold_ctas_per_sm": cold_ctas, "hot_ctas_per_sm": hot_res["ctas_per_sm"],
            "hot_dynamic_shared_bytes": hot_smem, "cold_dynamic_shared_bytes": cold_smem,
            "cuda_sha256": hashlib.sha256(combined_src.encode()).hexdigest(),
            "mechanism": "two-launch hot/cold split: existing gb1_n4_r1 for ce<=32 (1 chunk each), new NT=8 "
                         "b_item instantiation for ce>32 (1 chunk up to ce=64, graceful multi-chunk fallback "
                         "beyond that) -- not literally one CUDA launch like H46/H47's diagnostic floor, but "
                         "each active expert's weight tile is still read exactly once for this cohort",
            "reserved_omitted_work": "G2 dequant+HMMA, down-proj epilogue and finalize remain the unchanged "
                                     "production kernels fed by this G1's real output; only G1 (gate+up, "
                                     "SiLU*up) uses the new dispatch",
        }
        probe.save()
        margin_us = 211.168 - (timing.get("candidate_us") or 0.0)
        probe.result["work"]["margin_remaining_us_vs_211_168"] = margin_us
        probe.save()
        probe.conclude(
            "promising" if timing["ratio_valid"] and timing["speedup"] and timing["speedup"] > 1 else "diagnostic_complete",
            "Stage B sub-step 1 (real dequant+HMMA+SiLU G1 core, hot/cold dispatch) vs current optimized "
            "production G1 on the exact bs256/seed777 cohort, correctness-gated (byte-exact G1 vs control, "
            "full official checker on bs256 plus bs1/8/16/4/33/257/128-skewed); interpret before any further "
            "Stage B sub-step or judge job.")


if __name__ == "__main__":
    if sys.argv[1:] == ["--source-check"]:
        combined = _extract_cuda_src_text() + HOT_KERNEL_SRC
        print("H49 CUDA assembled without compilation: " + hashlib.sha256(combined.encode()).hexdigest())
    else:
        main()
