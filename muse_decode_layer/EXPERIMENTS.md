# `muse_decode_layer` experiment log

Each experiment changes one implementation choice where practical. The official H200 `okc check` is the source of correctness and performance results. A check does not enter the leaderboard. Times are per layer call (one shape) unless labelled as a load total; a load total weights the sliding shape by 46 and the full shape by 16.

## Backlog (next steps; keep current)

State after H23 on 2026-10-24: all E04–E07 checks passed; judge best is E07 at `1.5013×` (13/13 tests). There is still no scored run, so the problem is not on the board. H22 re-verified H19 at `1.5712×`; `submission.py` now adopts H23's plan-only attention sync and reaches H100 `1.5846×` (13/13 tests). H100→H200 transfer is calibrated: E04 `1.2168→1.1847×` (-2.6%), E05 `1.3764→1.3775×` (+0.1%), E06 `1.4334→1.4262×` (-0.5%), E07 `1.5150→1.5013×` (-0.9%). No judge job is queued. This layer is assembled from the component problems' kernels: `dev/sync_moe.py`, `dev/sync_bf16.py` and `dev/sync_attn.py` copy them in, and `dev/probe_layer.py` picks per-shape variants by paired in-layer A/B. Priorities: P1 = do next, P2 = next major lever, P3 = opportunistic. When an item is done or refuted, mark it with the experiment that settled it.

Open:
- **D1 (P1): get on the board after the 17:00 PT judge reset.** Submit current H23, which is H22-reverified H19 plus the accepted H08 attention-plan sync (`1.5846×` on H100, +0.85% over the immediate H22 baseline). E07 remains judge-verified at `1.5013×`, and the last three preserved states transferred to H200 within 1%.
- **D2b (P2): re-sync bf16_proj B1.** Pull the m ≤ 16 k-permuted compressed CUDA kernel and any newer router plans. This layer's router must stay exact FP32 at T ≤ 8, so only the T = 16–32 router plans apply there.
- **D3 (P2): experts at T = 128–256** (`~340 µs` vs `~200 µs` read floor at T = 256). The first GEMM is at ~64% of its floor (weights re-streamed per 16-token chunk). This depends on moe M2 / the shared wgmma component.
- **D4 (P2): verify-full attention.** H23's synchronized H08 plans raise verify-16/32 full to about `1.36×`, but they remain major opportunities. Depends on attention A2/A3. FA3's `num_splits` knob does nothing here (H13).
- **D5 (P3): dense projections at T ≥ 128** (`~100 µs` vs `~60 µs` floor at T = 256, cuBLAS). Depends on the shared wgmma component (bf16 B3).
- **D6 (P3): decode-1 fixed costs** (`~108 µs` vs `~60 µs` of bytes, spread over ~10 dependent kernels). Fuse glue kernels / cut launches; this grows on the H200, where bytes get cheaper. PDL saves only ~0.5 µs per boundary (H20).
- **D7 (tooling): `bench.py` does not replicate the judge's `weights_fields` router-seed search** (the judge picks a router seed so each load gets its target MoE load). H100 inputs may therefore carry a different expert load than the judge's; add it if H100 and judge numbers diverge.

Settled:
- **D2 (done, H23): sync attention H08's six plan changes into the layer.** The plan-only candidate passed 13/13 and improved H100 geomean `1.5712× → 1.5846×`; all four actively routed full-context shapes improved by 1.7–4.6%, while the two changed but inactive keys were structural no-ops. Adopted in `submission.py`. Future attention A2/A3 work should use the same sync-and-in-layer-A/B path.

Tried and rejected:
- Own Triton NVFP4 expert kernel: correct but slower than Marlin, ~18 instructions per weight (E01).
- L2 weight prefetch (E02–E04).
- Runner-up expert plans (H12).
- Fusing the expert finalize into the merged kernel: within noise (H21).
- Isolated kernel timings for in-layer plan choices: wrong at T = 1 (H10/H11). Use paired in-layer A/B (`dev/probe_layer.py`).

## B00 — SGLang-equivalent starting point

- Date: 2026-10-23 PT
- Code: `submission.py` = `baseline.py` plus the problem line, with `prepare()` printing the judge's software environment (versions, available libraries, `sgl_kernel` / `sglang.kernels.ops` contents).
- Hypothesis: matching SGLang's path gives a ~1.0× reference run, a per-shape timing table and the per-kernel profile that shows which of the ~30 kernels in the layer dominate at each shape.
- Setting: `okc check submission.py --json`; official NVIDIA H200, CUDA graph replay, cold L2, paired comparison with SGLang. Check job `4e7a4fd2e77e496a`.
- Result: 13/13 tests passed. Overall speedup `0.9958×` (95% interval `0.981–1.011×`); score `22716.4 µs`. Same-run SGLang per shape (sliding / full, µs): decode 1 `171.1 / 182.8`, decode 16 `252.9 / 433.7`, decode 32 `253.7 / 608.8`, verify 1 `257.0 / 271.3`, verify 16 `503.6 / 697.3`, verify 32 `719.7 / 1057.8`. Floors are 3.5–5× lower (e.g. decode 1 sliding `40.0`, verify 32 sliding `143.8`).
- Profile (GPU time per shape): the two Marlin MoE GEMMs dominate everywhere: `56.8 µs` (decode 1 sliding), `118.6` (decode 16), `147.5` (decode 32), `66.8` (verify 1), `367.8` (verify 16, 70% of the shape), `570.6` (verify 32, 75%). FA3 is next on full layers: `18.4` (decode 1), `189.4` (decode 16), `373.9` (decode 32), `378.4` (verify 32) — far from the ~136 µs it takes to stream B=32's 655 MB of KV at 4.8 TB/s. qkv + pooler cuBLAS splitK `~32 µs` at T ≤ 32, o `7`, unpooler `5`, router GEMV `5` (side stream). ~25 small kernels (norms, casts, store_cache, index arithmetic, moe_align, pads) at 2–7 µs each, e.g. the pre-expert `F.rms_norm` (`vectorized_layer_norm`) `6.8 µs`, a `reduce_kernel` `5.8 µs`.
- Environment (printed from `prepare()`): Python 3.12.3, torch 2.14.1+cu130, Triton 3.8.0, H200 132 SMs, L2 60 MB; flashinfer 0.7.0.post1, cutlass (CuTe DSL) 4.8.0, deep_gemm 0.2.1, tilelang 0.1.12, quack 0.6.5, cupy 14.2, numba 0.65, sgl_kernel 0.4.9; no vllm. `tl.extra.cuda` has `gdc_wait` / `gdc_launch_dependents` (PDL). `sglang.kernels.ops.muse_spark_v12` also ships `helion_megakernels`, `router_gemm`, `norm_fp4_quant`, `fi_trtllm_moe_finalize_with_rmsnorm_cutedsl`.
- Analysis: equivalent to SGLang, as intended. The MoE is the first target: Marlin runs 3–5× above the expert floor of the moe problem's table, and is 30–75% of every shape. Full-layer attention at B ≥ 16 is the second; launch count the third.

## E01 — Triton NVFP4 expert path + fused QK prep + sliced FFN boundary

- Date: 2026-10-23 PT
- Code: `submission.py`. (1) Experts: `moe_align_block_size` + two Marlin GEMMs + `silu_and_mul` + the pre-expert `F.rms_norm` + index arithmetic replaced by: a one-CTA Triton align kernel on the router's side stream (per-local-expert route lists and (expert, 16-route chunk) work items), a swap-AB grouped GEMM for gate/up with the pre-expert RMSNorm folded in (x·(1+w) in the K loop, 1/rms on the accumulator) and SiLU·up in the epilogue, the same kernel for down, and a post-expert norm + weighted-sum kernel. E2M1 is repacked losslessly in `prepare()` (byte j of each 256-wide K block = elements j and j+128) so activations load contiguously; codes become exact FP16 (`e2m1·2^-14`) via inline-PTX bit tricks (prmt/shl/and/or, 4 bytes per call; plain Triton fallback), times the E4M3 block scale in FP16 (exact), FP16 `tl.dot` with FP32 accumulation, tensor scale on the accumulator. (2) One Triton kernel for QK RMSNorm + RoPE (SGLang's cos/sin table) + q→FP8 + k/v FP8 cache stores (replaces FusedQKNorm, three casts, store_cache). (3) FFN boundary in Triton reading the 1024-column unpooler slice directly (no `F.pad`). Every replacement is self-checked against SGLang's kernels in `prepare()` and falls back if its error exceeds 2%; the expert path is also timed against Marlin per token count (CUDA graph, cold L2) and kept only where faster.
- Hypothesis: the expert GEMMs are weight-streaming at these sizes; a kernel that touches only the local experts with routes, streams each expert's NVFP4 bytes once per 16-route chunk and keeps dequantization cheap should get within ~1.5–2× of the expert floor, removing most of Marlin's 57–571 µs and ~5 small kernels per step. The QK-prep and boundary fusions remove ~5 more launches (~2–3 µs each).
- Setting: `okc check submission.py --json`, official protocol as in B00. Check job `f36e4473d37643f3` (queued ~2 h).
- Result: 13/13 passed. Overall `1.0153×` (95% `1.000–1.030×`), score `22280.4 µs`. Per shape (ours / same-run SGLang, µs): decode 1 `168.1/171.6` (sliding), `178.3/181.8` (full); decode 16 `250.9/254.3`, `428.2/431.7`; decode 32 `253.6/259.3`, `614.4/618.0`; verify 1 `253.2/261.0`, `264.6/272.2`; verify 16 `513.1/519.3`, `681.4/683.2`; verify 32 `704.1/707.7`, `1065.2/1071.1`. In-`prepare()` harness: QK prep `6.0` vs SGLang `10.1 µs` (T=1), `6.7` vs `14.4` (T=256), errors ≤ 1.3e-2 (FP8 rounding flips); FFN boundary `8.8` vs `10.4` (T=1, includes the removed pad), `13.9` vs `12.2` (T=256, slower). Triton experts: correct (`7e-3` vs Marlin) but slower than Marlin at every token count, so Marlin stayed everywhere: T=1 `116.6` vs `96.8`; T=8 `246.9` vs `172.3`; T=16 `331.6` vs `217.4`; T=32 `372.4` vs `211.4`; T=128 `709.3` vs `583.5`; T=256 `883.4` (BN 128) vs `745.2` (harness µs, ~8 µs above the judge's). Parts at T=1 (one expert routed): align `6.8`, gate/up `80.5`, down `32.4`, post `7.0`.
- Analysis: the run is the QK-prep and boundary fusions alone (~3–8 µs per shape, inside the noise on large shapes). The Triton expert kernel is instruction-bound, not bandwidth-bound: one expert's gate/up (17 MB) took 80 µs with 128 CTAs (one per SM), and BN=16 (twice the CTAs) was 2× slower, so per-CTA work, not occupancy, sets the time. At T=8 (9 experts, ~1150 CTAs) it moved ~1.9 G weight elements/ms, about 18 lane-instructions per weight element against a budget of ~3.5 at HBM rate: the inline-PTX unpack (~2.75/element), FP16 scale multiply, register→MMA-operand layout conversion and the per-CTA FP32 conversion of the activations (x·(1+w) then FP16) all count. Keep the QK prep; keep the FFN boundary only at T ≤ 8. The expert path needs a hand-written CUDA kernel (muse_moe_w4a16's CuPy kernel is pending) or a much leaner Triton inner loop (activations pre-converted to FP16 once, BN=128). Meanwhile SGLang's MoE glue (pre-expert `F.rms_norm` 6.2 µs, index arithmetic ~7 µs, `moe_align_block_size`) can move to the router's side stream or into one kernel.

## E02 — Fused attention option, L2 weight prefetch, whole-layer harness (queued before E01 returned)

- Date: 2026-10-23 PT
- Code: `submission.py` = E01 plus: (1) muse_attention_decode's fused Triton attention kernel (their E01, job `1bb8e15172504c51`: QK norm, RoPE, cache store, split-KV attention, in-kernel merge, RMSNorm·sigmoid(gate) in one launch) with their tuned per-shape plans hardcoded, selectable per shape instead of qk-prep + FA3 + FusedRMSNormGate; (2) an optional side-stream `prefetch.global.L2` kernel launched right after the qkv GEMM that pulls the o projection (16 MB) and the first 0 or 24 MB of the pooler into L2 while attention runs; (3) a whole-layer harness in `prepare()` that generates synthetic inputs for each scored shape (80K context, page 1, agentic spread) and times `kernel_fn` under CUDA graphs with a cold L2 for attention ∈ {FA3 path, fused} × prefetch ∈ {off, o only, o + 24 MB pooler}, checks fused vs FA3 attention outputs (rel. error < 5%), and keeps the fastest per shape (prefetch only with a 2% margin). MoE sweep trimmed to 2 plans per token count to fit the 300 s `prepare()` limit.
- Hypothesis: on decode steps and sliding layers the fused attention removes 2 launches and runs 1.3–2× faster than FA3 (their per-shape numbers: decode full B=32 `288` vs `383 µs`); on verify full layers FA3 stays (fused lost 0.82–0.9×). The L2 prefetch overlaps up to ~40 MB of weight traffic with latency-bound attention on sliding / small-batch shapes, which should take several µs off the o and pooler GEMMs.
- Setting: `okc check submission.py --json`, official protocol. Check job `f003ab9b4d3e413d`. Queued while E01 (`f36e4473d37643f3`) was still waiting (judge backlog ~1–2 h per check), so it cannot use E01's results.
- Result: 13/13 passed; `1.0131×` (95% `0.998–1.028×`), score `22327.2 µs` — same as E01 within noise. The harness disabled the fused attention on every shape: its gate compared fused vs FA3 outputs on random-byte FP8 caches and found `0.10–0.34` relative difference (> 5%). Prefetch: no gain anywhere (in-`prepare()` layer µs, off / o only / o + 24 MB: e.g. B1 sliding `188.2/187.0/189.5`, B32 full `782.4/783.0/782.0`). MoE harness reproduced E01 (Triton experts slower than Marlin).
- Analysis: the gate was wrong, not the kernel: on synthetic caches with large random magnitudes, FP8-query FA3 and FP16-query fused differ a lot, and the comparison was against FA3 instead of an FP32 reference (fixed in E04-H100: both vs an FP32 reference, judge-style bound). Prefetch confirmed useless on the H200 too (dropped).

## E03 — MoE glue off the critical path, whole-row decode attention, FFN boundary only when sliced

- Date: 2026-10-23 PT
- Code: `submission.py` = E02 plus: (1) Marlin stays (E01: the Triton expert path lost), but its routing prep moves to the router's side stream (a Triton kernel for the local expert ids, then `moe_align_block_size`), and the pre-expert `F.rms_norm` (6.2 µs) becomes a Triton row norm launched on the main stream right after the pooler; the main stream then runs only norm → Marlin → `silu_and_mul` → Marlin → post-norm. Self-checked against SGLang's order (T = 1, 9, 40, 256). (2) A second decode-attention kernel (`_attn_bd_kernel`, q_len 1): after the Triton QK prep has stored the new k/v, each program gathers whole 128-byte cache rows (both KV heads) and multiplies by a block-diagonal [16, 128] FP16 query (16 heads, each only in its KV head's 64 columns), online softmax, split-KV with in-kernel last-CTA merge and RMSNorm·sigmoid(gate). Checked in the local Triton interpreter against a PyTorch reference (full/sliding, page 1/64, kv_scale 1/64, 1–4 splits, counters reset) and on the judge against FA3 (page 64, kv_scale, 5–20K contexts). The layer harness times FA3 / fused (muse_attention_decode) / whole-row (2–3 split counts) per decode shape, then the L2 prefetch options on the winner. (3) The Triton FFN boundary only where the unpooler output is sliced (T ≤ 8); E01 measured it slower than SGLang's on full rows. The Triton expert tuning is off (dormant code).
- Hypothesis: (1) removes ~4 small kernels (~12 µs) from every shape's critical path. (2) FA3 and the per-KV-head fused kernel gather 64-byte half rows at random; whole 128-byte rows should raise the effective bandwidth of page-size-1 full-context decode (FA3 ~1.7 TB/s, fused ~2.2 TB/s).
- Setting: `okc check submission.py --json`, official protocol. Check job `4460efa158ba427f`. Queued behind E02 (`f003ab9b4d3e413d`), so it cannot use E02's results.
- Result (filled in by the main session after the pause, from `judge/4460efa158ba427f.json`): passed; overall `1.0760408×` (95% interval `1.0599–1.0922×`), the best judge result for this problem so far (E01: `1.0153×`). Loads: `decode 1` `1.085×`, `decode 16` `1.093×`, `decode 32` `1.156×`, `verify 1` `1.066×`, `verify 16` `1.035×`, `verify 32` `1.026×`.
- Code snapshot: not preserved. E03 and E04 were checked before `dev/versions/` snapshots were kept, and `submission.py` has since moved on (H19), so only the description above records this code. Analysis is left to the problem's agent at resume.

## E04 — muse_moe_w4a16's CUDA expert path (gated per token count)

- Date: 2026-10-23 PT
- Code: `submission.py` = E03 plus muse_moe_w4a16's E01 CUDA kernels (job `f98a3ea8b0a0479e`: swap-AB `mma.sync` m16n8k16 grouped GEMMs on NVFP4 repacked so one BF16x2 FMA dequantizes two codes with their E4M3 block scale; persistent warps over (expert, 16-row tile, token chunk); SiLU·up fused in GEMM1, (1+w) and per-route sum of squares in GEMM2; finalize kernel for RMSNorm + weighted sum), compiled with CuPy/NVRTC in `prepare()`. Patched to read `local_start` from device memory (it is an input tensor here). Its one-CTA route kernel runs on the router's side stream; the Triton pre-expert norm feeds GEMM1. `prepare()` checks it against SGLang's Marlin path (T = 1, 9, 40, 257, three chunk sizes, two calls each) and times it against E03's Marlin-side path per token count (their sweep of (NT, blocks/SM)); it is used only where faster.
- Hypothesis: their run measured 1.2–1.5× over SGLang's whole expert path at 1–16 and 128–256 tokens, but part of that is glue E03 already moved off the critical path, so in the layer the gain should be mainly at T ≥ 128 (Marlin GEMMs `465 µs` at T=256) and small elsewhere.
- Setting: `okc check submission.py --json`, official protocol. Check job `2fafa7af24c54d97`. Queued behind E02 and E03. (Code snapshot not preserved; see E03's note.)
- Result: 13/13 tests passed; check speedup `1.1847×` (95% interval `1.1669–1.2025×`), score `19093.40 µs`. Load speedups: decode 1 `1.318×`, decode 16 `1.265×`, decode 32 `1.110×`, verify 1 `1.242×`, verify 16 `1.087×`, verify 32 `1.107×`. Per shape, ours / SGLang (µs): d1 `129.90/172.00`, `140.22/182.35`; d16 `210.50/261.07`, `329.09/431.63`; d32 `253.69/255.07`, `482.90/611.76`; v1 `214.70/267.55`, `211.53/260.08`; v16 `444.52/484.66`, `648.12/701.09`; v32 `677.79/758.93`, `1001.87/1083.52`.
- Analysis: confirmed that the CUDA expert path transfers to H200: overall speedup improved 10.1% over E03 (`1.0760×`), and H100 over-predicted by only 2.6% (`1.2168×` → `1.1847×`). The prediction that the gain would be mainly at T ≥ 128 was wrong: gains were strongest at T ≤ 16; decode-32 sliding was still essentially baseline (`1.005×`) because that hardcoded state retained Marlin there. Keep the CUDA path, but this unsnapshotted file is superseded by the preserved E05–E07 snapshots and H19.

## E04-H100 — E04 code on the shared H100 mini-judge (`tools/h100/bench.py --tests --scored`)

- Date: 2026-10-23 PT
- Setting: H100 SXM (3.35 TB/s, 50 MB L2), judge-matched software; `bench.py` extended to call `reference.collect()` (raw-byte check as the judge does) and CuPy 14.2 installed on the node. `bench.py` applies `case_fields` (local_start) but not the judge's router-seed search, so expert loads differ from the judge's. TUNE on (harness decides per shape). Log `h100_out/dl_e04b.log`.
- Result: 13/13 tests pass. Geomean `1.2168×` (H100). Loads: decode 1 `1.410×`, decode 16 `1.239×`, decode 32 `1.293×`, verify 1 `1.182×`, verify 16 `1.100×`, verify 32 `1.106×`. Per shape (ours / SGLang µs): d1 `138.2/195.2` (sliding), `147.3/206.4` (full); d16 `285.7/347.2`, `363.0/469.3`; d32 `230.8/258.3`, `555.7/833.2`; v1 `244.6/286.8`, `262.6/317.0`; v16 `483.5/544.0`, `700.0/734.8`; v32 `638.7/717.7`, `1045.6/1123.5`.
- Harness choices: attention: muse_attention_decode's fused kernel on every decode shape except B=16/32 full, where the whole-row `bd` kernel wins (layer µs, FA3 / fused / bd: B16 full `532.7/491.0/481.1`, B32 full `767.3/655.3/628.6`); FA3 on verify full and B=32 verify sliding. L2 prefetch never helped (dropped). CUDA expert path (muse_moe_w4a16) vs E03's Marlin-side path, harness µs: T=1 `65.3` vs `98.7`, T=8 `160.2/179.9`, T=16 `212.4/237.0`, T=32 `209.1/194.6` (Marlin kept), T=128 `453.9/510.2`, T=256 `658.4/713.4`. Correctness gate: attention paths vs an FP32 PyTorch reference (fused `2e-3`, FA3/bd `2–8e-2` from FP8 queries).
- Analysis: the experts dominate every remaining shape; verify full attention (FA3) is next. These choices are now hardcoded (`HARD`, `TUNE = False`).

## E05 — muse_moe_w4a16's E02/E03 expert kernels (family A/B, per-GEMM plans, PDL), hardcoded H100 choices

- Date: 2026-10-23 PT
- Code: `dev/versions/submission_e05.py`. The expert kernels are re-synced from muse_moe_w4a16 (their E02/E03: family A per-warp items with an x ring, family B CTA-shared x tiles, per-GEMM plans, optional PDL launches via `cuLaunchKernelEx`) by `dev/sync_moe.py`, which also patches `local_start` to come from device memory. Plans per token bucket are their H100-tuned ones (E03a log). `TUNE = False`: attention modes per shape and expert plans come from `HARD` (H100 harness, E04-H100); `prepare()` keeps only the correctness gates (QK prep, FFN boundary, Marlin-side order, expert kernels vs Marlin at T = 1/9/40/257 with every plan ±PDL, attention paths vs an FP32 reference incl. page 64 and kv_scale 1/64).
- H100 result (`bench.py --tests --scored`, log `h100_out/dl_e05a.log`): 13/13 tests pass; geomean `1.3764×` (E04-H100 `1.2168×`). Loads: decode 1 `1.523×`, decode 16 `1.364×`, decode 32 `1.322×`, verify 1 `1.293×`, verify 16 `1.383×`, verify 32 `1.386×`. Per shape (ours / SGLang µs): d1 `126.6/195.5`, `140.9/206.8`; d16 `254.5/347.0`, `344.5/470.4`; d32 `229.3/259.0`, `534.9/833.5`; v1 `224.5/290.2`, `244.2/315.6`; v16 `376.6/541.1`, `572.2/733.2`; v32 `492.5/720.9`, `882.5/1112.3`.
- Hypothesis (H200): the same ranking holds on the judge; expect ~1.3–1.4×.
- Setting: `okc check submission.py --json`, official protocol. Check job `e67c0767f5b64415` (queued behind the stale E02–E04 checks).
- Result: 13/13 tests passed; check speedup `1.3775×` (95% interval `1.3569–1.3982×`), score `16420.83 µs`. Load speedups: decode 1 `1.420×`, decode 16 `1.410×`, decode 32 `1.248×`, verify 1 `1.315×`, verify 16 `1.440×`, verify 32 `1.445×`. Per shape, ours / SGLang (µs): d1 `120.40/172.35`, `131.29/182.67`; d16 `187.94/268.51`, `324.23/446.86`; d32 `231.59/275.20`, `470.97/627.12`; v1 `197.05/259.55`, `199.87/261.23`; v16 `350.85/523.84`, `526.22/704.35`; v32 `479.62/733.28`, `821.47/1070.86`.
- Analysis: confirmed completely: H200 `1.3775×` matches H100 `1.3764×` (+0.1%), and improves 16.3% over E04. Family A/B, per-GEMM plans and PDL remove the prior large-T weakness: verify-16/32 loads rose from `1.087/1.107×` to `1.440/1.445×`. Keep E05 as the first well-calibrated preserved base; E06/E07 and H19 supersede it.

## H01 — Exact-FP32 Triton router GEMV at T ≤ 8 (H100)

- Date: 2026-10-23 PT
- Hypothesis: the H100 profile of E05 at decode 1 sliding (`dev/prof_layer.py`, CUDA-graph replays, cold L2) shows the router's side stream at ~35.5 µs (cuBLAS FP32 `dot_kernel` 28.7 µs + `reduce_1Block` 2.4 + SGLang routing 2.9 + expert route lists 1.5) against ~28 µs on the main stream it overlaps (pooler 25.3 + pre-expert norm 2.9). So ~7 µs of the 8 MB FP32 router GEMV sits on the critical path at T ≤ 8 (decode 1, verify 1). 8 MB at 3.35 TB/s is 2.4 µs; a split-K Triton GEMV with FP32 FMAs (no TF32: same arithmetic class as cuBLAS's FP32 GEMV) and atomic adds into a zeroed output should take ~4–5 µs and pull the side stream under the pooler, saving ~5–7 µs on d1/v1 shapes and nothing elsewhere.
- Setting: `tools/h100/run.sh python tools/h100/bench.py muse_decode_layer --tests --scored`; `_router_gemv_kernel` (BN rows × K/SPLIT per program, [BN, 8, BK] FMA products, `atomic_add` relaxed) used for T ≤ 8 when its error vs an FP64 product is within 4× cuBLAS's; `ROUTER_TUNE` times plans (BN, BK, SPLIT) ∈ {(16,64,8), (16,128,8), (32,64,8), (16,64,16), (8,64,8), (8,128,16)} vs cuBLAS at T=8 in `prepare()`. Everything else as E05.
- Result: correct (rel. error vs FP64 `1.2e-7`, cuBLAS `1.0–3.1e-7`), but slow: in-`prepare()` T=8 timings (512 MB write flush, ~2–8 µs above bench.py) cuBLAS `27.4 µs`, Triton `31.0` (16,64,16) to `66.0` (32,64,8). Layer: decode 1 load `1.186×` (E05 `1.523×`), others unchanged within noise (geomean `1.3183×`). Log `h100_out/dl_h01.log`.
- Analysis: refuted as implemented. The kernel reduces `w[:, None, :] * x[None, :, :]` over BK inside the K loop, i.e. a cross-lane shuffle tree for all BN×8 outputs every iteration, and always computes 8 token rows (8× wasted FMAs at T=1); it is instruction-bound, and running concurrently with the pooler it also slowed the main stream (the d1 layer lost ~37 µs, more than the router's own time). The floor for 8 MB is 2.4 µs on H100, so the lever stays; next (H02): accumulate the 3-D product across the loop and reduce once at the end, size the token axis to the batch (TP = next power of two ≥ T, min 2).

## H02 — Router GEMV v2: reduce once after the K loop, token axis sized to T (H100)

- Date: 2026-10-23 PT
- Hypothesis: H01's GEMV was instruction-bound by per-iteration cross-lane reductions over 8 padded token rows. Accumulating the [BN, TP, BK] products across the loop (pure FMAs) with TP = next pow2 ≥ T (min 2) and one reduction at the end should bring the 8 MB FP32 GEMV near its 2.4 µs floor plus launch cost.
- Setting: `tools/h100/run.sh flock /tmp/okc_gpu.lock python muse_decode_layer/dev/probe_router.py` (CUDA graph per call, cold L2 by reading a 256 MB buffer, net of a one-kernel graph): cuBLAS `F.linear` FP32 vs the Triton kernel at plans (BN, BK, SPLIT).
- Result: T=1: cuBLAS `6.2 µs`; Triton best `6.4` (4,256,8) / `6.4` (8,64,32), others `6.9–8.8`. T=8: cuBLAS `21.7 µs`; Triton best `9.4` (4,256,8), others `10.4–16.4`. Errors vs FP64 `1e-7` (cuBLAS-class).
- Analysis: the rework fixed the kernel (T=8: 2.3× faster than cuBLAS); at T=1 cuBLAS's GEMV is already near the launch-bound floor. The 28.7 µs `dot_kernel` in the E05 layer profile was inflated by running concurrently with the pooler (shared HBM/SMs), so per-kernel times from a concurrent profile overstate side-stream costs. Next (H03): layer run with plan (4,256,8) at T ≤ 8.

## H03 — Layer with the router GEMV v2 at T ≤ 8 (H100)

- Date: 2026-10-23 PT
- Hypothesis: from H02, the side-stream router at T=8 drops by ~12 µs and at T=1 is unchanged; whether that shortens the layer depends on whether the side stream is on the critical path. Expect verify 1 to gain up to ~10 µs per shape (≈4%), decode 1 unchanged.
- Setting: `tools/h100/run.sh python tools/h100/bench.py muse_decode_layer --tests --scored`, E05 + Triton router (4,256,8) at T ≤ 8.
- Result: 13/13 pass; geomean `1.4172×` (E05 `1.3764×`). Verify 1: sliding `189.0` vs SGLang `290.3 µs` (E05 `224.5`), full `209.1` vs `316.3` (E05 `244.2`); load `1.529×` (E05 `1.293×`). Decode 1 `125.7` / `140.0 µs` (unchanged). Other loads unchanged within noise. Log `h100_out/dl_h03.log`.
- Analysis: confirmed and larger than predicted: ~35 µs per verify-1 shape vs ~12 µs of isolated router time, so at T=8 the side stream (two cuBLAS kernels plus routing, running against the pooler) was the critical path by more than its isolated cost. Keep. Next (H04): the same question at T=16/32, where SGLang's router is two BF16 hi/lo cuBLAS GEMMs + an add.

## H04 — Router at T = 16/32: FMA GEMV vs tensor-core hi/lo GEMV vs cuBLAS (H100 probe)

- Date: 2026-10-23 PT
- Hypothesis: above 8 tokens SGLang runs the router as two BF16 cuBLAS GEMMs on the hi/lo split plus an add (~16 µs measured here, vs a ~2.4–5 µs byte floor for 8 MB); a Triton split-K GEMV with the same arithmetic (BF16 x, hi and lo dotted on tensor cores, FP32 accumulation, atomic split-K) should reach ~6–7 µs. The CUDA-core FMA GEMV of H02 should not scale past T=8 (FMAs grow with T).
- Setting: `dev/probe_router.py` on the H100 (as H02). FMA GEMV with exact FP32 weights vs `_router_dot_kernel` (whl = [hi | lo] BF16 rows) at plans (BN, BK, SPLIT).
- Result: FMA GEMV: T=16 best `13.4 µs` vs cuBLAS hi/lo `16.0`; T=32 best `32.9` (some plans spill: `651–747 µs`) vs `16.3`. Tensor-core hi/lo: T=16 `6.2–7.3 µs` (best (64,128,16) `6.2`, (16,128,16) `6.3`), T=32 `6.4–8.8` (best (16,128,16) / (64,128,16) `6.4`) vs cuBLAS `16.0/16.6`; error vs FP64 `3e-6`, identical to cuBLAS hi/lo.
- Analysis: confirmed: 2.5× faster than cuBLAS at T=16/32 with SGLang's own arithmetic; the FMA GEMV is only for T ≤ 8 (FP32 x). Use (16,128,16) for 8 < T ≤ 32 (next: H05 layer run).

## H05 — Layer with the tensor-core hi/lo router at 8 < T ≤ 32 (H100)

- Date: 2026-10-23 PT
- Hypothesis: H03 showed the side stream on the critical path at T=8 by more than its isolated cost. At T=16/32 (decode 16/32) the router drops ~10 µs in isolation (H04); if the side stream is critical there too, decode 16/32 gain ≥ 5 µs per shape; if not, nothing changes.
- Setting: `tools/h100/run.sh python tools/h100/bench.py muse_decode_layer --tests --scored`; H03 + `_router_hilo` (16,128,16) for 8 < T ≤ 32, gated on error ≤ 4× cuBLAS hi/lo's.
- Result: 13/13 pass; geomean `1.4256×` (H03 `1.4172×`). Decode 16: sliding `249.0` (H03-era E05 `254.5`), full `341.2` (`344.5`); decode 32: sliding `221.5` (`229.3`), full `526.4` (`534.9`). Load decode 16 `1.390×` (`1.366×`), decode 32 `1.351×` (`1.323×`). Triton hi/lo errors `2.7e-6` vs cuBLAS `2.7–2.8e-6`. Log `h100_out/dl_h05.log`.
- Analysis: confirmed, ~3–8 µs per decode-16/32 shape (smaller than at T=8: the pooler hides more of the side stream at T=16/32). Keep. Decode 32 sliding (`1.166×`) is now the weakest shape; profile it next.

## H06 — Ceiling of page-size-1 KV gathers (H100 probe)

- Date: 2026-10-23 PT
- Hypothesis: full-context attention in the layer (FA3 `206.7 µs` for verify 16 full's 328 MB of KV in the H100 profile, ~1.6 TB/s; muse_attention_decode reports ~2.1–2.3 TB/s on the H200 for its kernels) is either limited by the random 128-byte gathers of page size 1 (then no kernel can do much better), or by parallelism/latency in the kernels (then more in-flight work closes the gap). A kernel that only gathers whole K and V rows through the page table and sums them decides it.
- Setting: `dev/probe_gather.py`: Triton, grid (splits, B), per program BN rows per step: page-table load, then K and V rows (32 × int32 = 128 B) gathered, summed. B=16/32 × 80K tokens (328/655 MB), random page permutation; CUDA graph, cold L2 (read flush), net of an empty graph. (First version had a 4× row-stride bug that read out of bounds; discarded.)
- Result: B=16: 128 programs (s8) `1.40 TB/s`, 256 `2.25`, 512 `2.82`, 1024 (bn64, s64, 4 warps, 4 stages) `2.94 TB/s` (`111.6 µs`). B=32: 256 programs `2.26–2.67`, 512–2048 `2.88–2.96 TB/s` (`221 µs`). Sequential pages: `2.44` (B16, 256 programs) / `3.00 TB/s` (B32) — random pages cost nothing extra.
- Analysis: page-size-1 gathers are not the limit: ~2.95 TB/s (88% of peak) is reachable with ≥ 4–8 programs per SM. The attention kernels are parallelism-limited: FA3 at ~1.6 TB/s, the layer's bd kernel at 384 programs (B16 ×24, B32 ×12 splits). Floors for the layer's full-context attention on the H100: decode/verify 16 full ≈ `112 µs`, 32 full ≈ `221 µs` (verify adds ~84 GFLOP of tensor-core work at B=32, comparable). Next: time the bd kernel at 2–4× more splits for decode full.

## H07 — Decode attention kernels vs split count (H100 probe)

- Date: 2026-10-23 PT
- Hypothesis: from H06, the bd kernel (384 programs at its current plans) should approach 2.9 TB/s with 2–4× more splits, unless its serial last-CTA merge (one program reads all S partials, 8 KB each) grows faster than the gain.
- Setting: `dev/probe_attn.py d16f d32f d1f` (reference inputs, soft keys, CUDA graph, cold L2, net of an empty graph): FA3 path (Triton QK prep + FA3 + norm-gate), muse_attention_decode's fused kernel at its plan, bd at (splits, BN, warps, stages).
- Result: decode 16 full (328 MB): FA3 `209.8 µs`, fused `165.8`, bd 24 splits `157.8` (2.08 TB/s), 48 `168.1`, 64 `190.0`, 96 `203.6`. Decode 32 full (655 MB): FA3 `414.3`, fused `320.9`, bd 12 `281.6` (2.33 TB/s), 24 `287.6`, 32 `313.7`, 48 `309.4`. Decode 1 full (20 MB): FA3 `28.3`, fused `23.5`, bd 32–128 splits `64–80`.
- Analysis: more splits make bd slower, so the serial merge, not the gather, caps it (at decode 1 full with 32–128 splits the merge dominates entirely). Next (H08): write partials and merge in a separate combine kernel with one program per (request, query head), so the split count can rise to the ~1024 programs H06 needs.

## H08 — bd decode attention with a separate parallel combine kernel (H100 probe)

- Date: 2026-10-23 PT
- Hypothesis: H07's split ceiling is the serial merge; writing partials and merging in `_attn_bd_combine_kernel` (grid (B, 16 heads), each program reads S × 64 floats + m/l) removes the tail, so more splits should approach H06's ~2.9 TB/s.
- Setting: `dev/probe_attn.py d16f d32f d1f d1s d16s d32s` as H07; plans (splits, BN, warps, stages, separate-merge). Interpreter check (`dev/interp_e03.py`) of the separate merge: 5- and 7-split cases incl. sliding window and kv_scale 1/64 pass at `3.3e-3`.
- Result (µs): decode 16 full: bd serial-merge 24 splits `155.9` → separate 24 `142.4` (2.30 TB/s), 48 `144.4`, 64 `156.5`, 96 `152.6`, (64,128) `146.6`; fused `165.9`, FA3 `210.7`. Decode 32 full: serial 12 `279.3` → separate (32,128,4,3) `269.6` (2.43 TB/s), 24 `274.9`, 48 `278.9`; fused `320.6`, FA3 `414.4`. Decode 1 full: separate 256 splits `20.9`, 128 `24.8`; fused `23.4`, FA3 `28.2`. Sliding: d1 fused `8.9` vs bd sep 32 `9.1`; d16 fused `13.6` = bd sep 16 `13.6`; d32 fused `18.3` vs bd sep 8 `17.4`.
- Analysis: confirmed in part: −12 to −15 µs on decode 16/32 full and −2.5 µs on decode 1 full, but bd still tops out at 2.3–2.4 TB/s and more than ~32–48 splits does not help, so per-program work (FP8→FP16 conversion of both 64-column halves, two dots, online softmax) now limits it, not the merge. New plans: d1 full bd (256,64,4,4,sep), d16 full (24,64,4,3,sep), d32 full (32,128,4,3,sep), d32 sliding (8,64,4,3,sep); fused stays on d1/d16 sliding. Next: H09 layer run.

## H09 — Layer with the H08 attention plans (H100)

- Date: 2026-10-23 PT
- Hypothesis: the isolated savings carry into the layer: decode 16 full ~−15 µs, decode 32 full ~−10 µs, decode 1 full ~−2.5 µs, decode 32 sliding ~−1 µs; ≈ +1–2% on the decode loads.
- Setting: `tools/h100/run.sh python tools/h100/bench.py muse_decode_layer --tests --scored`, H05 code + H08 plans.
- Result: 13/13 pass; geomean `1.4334×` (H05 `1.4256×`). Decode 16 full `325.4 µs` (H05 `341.2`), decode 32 full `514.3` (`526.4`), decode 1 full `137.7` (`140.0`), decode 32 sliding `221.9` (`221.5`). Loads: decode 16 `1.411×`, decode 32 `1.370×`, decode 1 `1.530×`. Log `h100_out/dl_h09.log`.
- Analysis: confirmed (−16, −12, −2 µs; decode 32 sliding unchanged, the bd/fused difference there is within noise). Keep.

## E06 — H200 confirmation of the H09 state (router GEMVs, bd attention with separate merge)

- Date: 2026-10-23 PT
- Code: `dev/versions/submission_e06.py` (E05 + H03/H05 router kernels + H08 attention plans + gate covering the separate merge). `TUNE = False`, `DEV = True` (correctness gates only).
- Hypothesis: the H100 gains (1.376× → 1.433×) carry over to the judge; on the H200 the dense and expert GEMMs shrink relative to fixed costs (1.43× bandwidth), so expect a similar or slightly lower ratio than E05's judge result.
- Setting: `okc check submission.py --json`. Check job `3a07d245fd774fea`.
- Result: 13/13 tests passed; check speedup `1.4262×` (95% interval `1.4048–1.4476×`), score `15861.00 µs`. Load speedups: decode 1 `1.421×`, decode 16 `1.461×`, decode 32 `1.305×`, verify 1 `1.521×`, verify 16 `1.412×`, verify 32 `1.446×`. Per shape, ours / SGLang (µs): d1 `119.15/170.11`, `127.97/179.33`; d16 `180.74/261.94`, `298.21/442.10`; d32 `212.40/261.17`, `437.53/617.18`; v1 `177.79/269.84`, `182.27/279.04`; v16 `358.88/525.46`, `531.87/697.26`; v32 `473.76/721.89`, `830.22/1094.03`.
- Analysis: confirmed: H200 is only 0.5% below H100 (`1.4334×` → `1.4262×`) and is 3.5% faster overall than E05. The exact-FP32 / hi-lo router kernels and separate attention merge chiefly improved verify 1 and decode 16/32; the E05→E06 per-shape direction agrees with the H100 experiments. Keep; E07 and H19 supersede it.

## H10 — Re-sync muse_moe_w4a16's kernels (family C) with their H04 plans (H100)

- Date: 2026-10-23 PT
- Hypothesis: muse_moe_w4a16's H04 per-GEMM timings (3 judge inputs per shape) show family C (in-CTA split-K, one warp per K slice) cutting bs1 GEMM2 from ~21 to 14.2 µs and GEMM1 to 22.8 µs, and per-bucket B plans at 84–86% of the read floor for bs8–32. In the layer that should take ~7 µs off decode 1 shapes and a few µs elsewhere.
- Setting: `dev/sync_moe.py` from their working copy (22:54), plans: 1 → g1/g2 `c144`; 8, 16 → `b114`/`b114`; 32 → `b114`/`b214`; 128, 256 → `b223`/`b223`. `tools/h100/run.sh python tools/h100/bench.py muse_decode_layer --tests --scored`. The in-`prepare()` gate checks every plan ±PDL against Marlin.
- Result: 13/13 pass; geomean `1.4335×` (H09 `1.4334×`). Decode 32 sliding `211.7` (H09 `221.9`), decode 16 `246.1/323.3` (`248.6/325.4`); verify unchanged (same T=128/256 plans); decode 1 worse: `133.3/144.1` (H09 `125.7/137.7`), load `1.452×` (`1.530×`). Log `h100_out/dl_h10.log`.
- Analysis: the T=32 plan (`b114`/`b214`) is a real gain (−10 µs); the family-C T=1 plan loses ~7 µs in the layer although it wins in isolated kernel timing (there it was −7 µs on GEMM2) — in the layer the GEMMs run right after the pooler, with the router's side stream finishing concurrently and with PDL off in this plan. Next (H11): A/B T=1 plans inside the layer with a dedicated probe instead of full bench runs.

## H11 — T=1 expert plans A/B inside the layer (H100 probe)

- Date: 2026-10-23 PT
- Hypothesis: H10's decode-1 regression comes from the T=1 plan choice; within the layer (pooler and router side stream finishing just before the expert GEMMs), the best plan may differ from isolated kernel timings: GEMM2 benefits from family C (more warps), GEMM1 may not, and PDL may matter.
- Setting: `dev/probe_layer.py d1s d1f v1s` (new tool: whole `kernel_fn` graphs per variant, cold L2 by reading a 256 MB buffer, 24 paired replays in alternating order, net of an empty graph; reference inputs, seed 11, judge's `case_fields`). Variants for bucket 1: cur (`c144`/`c144`), old1 (`b112`/`a1104` + PDL, E05's), old1 without PDL, c-g2 (`b112`/`c144` + PDL), c-pdl (`c144`/`c144` + PDL), Marlin.
- Result (µs): d1s: cur `144.2`, old1 `143.7`, old1-nopdl `141.6`, **c-g2 `136.8`**, c-pdl `142.4`, Marlin `173.9`. d1f: `155.8`, `154.7`, `152.9`, **`147.4`**, `153.2`, `185.3`. v1s (control, bucket 8): all `210.5–210.9`.
- Analysis: GEMM2 in family C helps (−7 µs) and GEMM1 should stay `b112`; the bench-to-bench differences in H10 for decode 1 were mostly input/routing noise (this input touches more experts: 144 vs 133 µs for the same code). Adopt bucket 1 = `b112`/`c144` + PDL. The probe's paired A/B is the right tool for per-bucket choices; full bench runs vary by a few µs between runs.

## H12 — Expert plans per bucket inside the layer: PDL and runner-up plans (H100 probe)

- Date: 2026-10-23 PT
- Hypothesis: H11 showed in-layer plan effects of several µs at T=1; PDL launches (`griddepcontrol`, the GEMMs and finalize may launch while the predecessor drains) should help every bucket a little, and the moe agent's runner-up plans (H04) are within noise of their winners.
- Setting: `dev/probe_layer.py v1s d16s d32s v16s v32s` with `PROBE_VARIANTS` (JSON) per bucket: +PDL on the current plan for buckets 8/16/32/128/256, and `c114` GEMM2 (8), `b214` GEMM1 (16), `b222` GEMM1 (128), `b422` GEMM1 (256). Each shape only uses its own bucket, so the other variants act as controls.
- Result (µs, cur → variant): v1s `211.3` → pdl8 `207.4`, c8 `216.7`; d16s `194.5` → pdl16 `193.2`, b214 `192.5`; d32s `252.1` → pdl32 `250.4`; v16s `379.2` → pdl128 `375.0`, b222 `385.7`; v32s `461.9` → pdl256 `454.9`, b422 `470.2`. Controls stay within ±1 µs.
- Analysis: PDL is a consistent small gain (−1.3 to −7 µs); runner-up plans are not. Adopt PDL for every bucket.

## H13 — FA3 `num_splits` on verify blocks (H100 probe)

- Date: 2026-10-23 PT
- Hypothesis: SGLang passes no scheduler metadata for verify blocks, so FA3 picks its split count heuristically; with H06's finding that ≥512 programs are needed for 2.9 TB/s, forcing more splits might lift verify-full attention from ~1.55 TB/s.
- Setting: `dev/probe_attn.py v16f v32f v1f v16s v32s`: `_attention_fa3` (Triton QK prep + FA3 + norm-gate) with `num_splits` ∈ {0 (heuristic), 2, 4, 8, 16, 32, 64}; outputs compared to the heuristic run.
- Result: verify 16 full `212.6 µs` at every setting ≥ 4 (identical outputs, i.e. FA3 clamps/ignores it), `369.2` at 2; verify 32 full `414.7–417.5` everywhere (1.57 TB/s); verify 1 full best at the heuristic/64 (`31.1–31.7`), far worse with few splits; sliding unchanged. muse_attention_decode's fused kernel: `227.1` / `444.6` / `42.6` (worse than FA3 on verify full).
- Analysis: refuted: FA3's verify-full time is not a split-count problem (its paged page-size-1 path itself runs at ~1.55 TB/s). Closing the gap to the ~112/222 µs floors needs a custom verify kernel (per KV head M = 64 query rows, ~84 GFLOP at B=32, i.e. comparable to the memory time), worth ~+2% on the geomean. Parked behind cheaper levers.

## H14 — muse_bf16_proj's projections (Triton plans + 12-bit compressed CUDA GEMV) for qkv/o/pooler/unpooler (H100)

- Date: 2026-10-23 PT
- Hypothesis: the layer's dense GEMMs at T ≤ 32 run on cuBLAS (decode 1 on the H100: qkv ~12–14, pooler ~25, o ~8, unpooler slice ~6 µs, plus three split-K reduce kernels ~6 µs). muse_bf16_proj measured on the H100: compressed CUDA at m ≤ 8 `pooler −16%`, `qkv_gate −16%`, unpooler slice `−7%` vs their Triton plans, which themselves beat cuBLAS by 3–10% (E06/E08, judge-verified) and have no separate reduce kernel. Expect −10 to −15 µs on decode/verify 1 shapes and −3 to −6 µs at T=16/32; nothing at T ≥ 128 (their plans there are router-only, and my router has its own kernels).
- Setting: `dev/sync_bf16.py` copies their projection code (23 top-level names prefixed `_bp_`/`BP_`, CUDA source untouched) from their working copy (23:15); `_dense()` routes qkv/o/pooler/unpooler through their plan for (layer, n, bucket) and falls back to cuBLAS; their router plans are not used (T ≤ 8 must stay FP32 here). Gate: every covered key at 2–3 m values, twice, vs cuBLAS (< 2%). `tools/h100/run.sh python tools/h100/bench.py muse_decode_layer --tests --scored`.
- Result: 13/13 pass; gate: 15 plans, worst error vs cuBLAS `1.9e-4` (CuPy present, compressed path active). Geomean `1.5150×` (H10 `1.4335×`; this run also carries H11's T=1 expert plan and H12's PDL). Loads: decode 1 `1.762×` (H10 `1.452×`), decode 16 `1.470×` (`1.426×`), decode 32 `1.459×` (`1.412×`), verify 1 `1.623×` (`1.538×`), verify 16 `1.405×` (`1.391×`), verify 32 `1.404×` (`1.388×`). Per shape (µs): d1 `109.0/120.0` (H10 `133.3/144.1`), d16 `239.4/312.5`, d32 `200.4/501.0`, v1 `176.1/197.6`, v16 `372.9/570.0`, v32 `485.3/884.5`. Log `h100_out/dl_h14.log`.
- Analysis: confirmed, larger than predicted on decode 1 (−24 µs incl. ~7 from H11; the rest is compressed qkv/pooler/unpooler plus three fewer reduce kernels); verify 16/32 gain little (their large-T keys are router-only, which this layer does not use). Keep. Remaining large items by shape: verify full attention (FA3, ~1.55 TB/s) and the expert GEMMs at T ≥ 128.

## E07 — H200 confirmation of the H14 state (scored-submission candidate)

- Date: 2026-10-23 PT
- Code: `dev/versions/submission_e07.py` (= H14: E06 + muse_moe_w4a16 family-B/C kernels with H11/H12 plans and PDL + muse_bf16_proj projections incl. the 12-bit compressed CUDA GEMV at T ≤ 8). `TUNE = False`; correctness gates only in `prepare()`.
- Hypothesis: H100 `1.5150×`; on the H200 the dense/expert bandwidth gains shrink relative to fixed costs, so expect ~1.4–1.5×.
- Setting: `okc check submission.py --json`. Check job `c96be557b7d04de0` (8th check today; queued behind E02–E06).
- Result: 13/13 tests passed; check speedup `1.5013×` (95% interval `1.4788–1.5238×`), score `15067.44 µs`. Load speedups: decode 1 `1.676×`, decode 16 `1.530×`, decode 32 `1.351×`, verify 1 `1.602×`, verify 16 `1.430×`, verify 32 `1.442×`. Per shape, ours / SGLang (µs): d1 `102.02/172.05`, `110.93/182.91`; d16 `170.58/262.11`, `284.45/432.32`; d32 `203.91/260.86`, `428.72/621.09`; v1 `160.73/260.21`, `178.50/278.32`; v16 `347.45/515.34`, `527.01/700.82`; v32 `475.55/722.56`, `835.79/1098.58`.
- Analysis: confirmed at the top of the prediction: H200 is only 0.9% below H100 (`1.5150×` → `1.5013×`) and improves 5.3% over E06. The synchronized dense projections produce the expected largest gains at decode/verify 1 and also lift decode 16/32. E07 is now the best judge-verified and preserved snapshot. Current H19 remains the best local candidate: it adds the H15 large-T router, H16/H17 attention choices and H18/H19 merged expert plans, reaching `1.5703×` on H100.

## H15 — Router at T > 32 via muse_bf16_proj's TMA split-K plans (H100)

- Date: 2026-10-23 PT
- Hypothesis: the H14-state profile (`dev/prof_layer.py d1s d32s v32s v32f`) shows the T=256 router as two cuBLAS hi/lo GEMMs + split-K reduces (`nvjet_sm90_tss_64x32 splitK` ×2 `50.1 µs` + reduces), on the side stream next to a main stream of pooler (~38 µs) + pre-expert norm (6.6 µs); as at T=8 (H03) the side stream is then likely critical. muse_bf16_proj's router plans for M=128/256 (TMA, atomic split-K, same BF16 x · hi/lo arithmetic as SGLang) measured `9.7/10.9 µs` vs SGLang `16.4/17.4` on the judge. Expect verify 16/32 shapes −5 to −15 µs. (Also seen: with PDL, a dependent kernel's profiled duration includes its wait, e.g. `finalize_kernel` 50 µs at T=256, so per-kernel profile times of PDL launches are not usable.)
- Setting: `_dense`-style dispatch for the router when T > 32 and `BP_PLANS` has ("router", 256, bucket); gated vs cuBLAS hi/lo (error ≤ 4× theirs vs FP64). `tools/h100/run.sh python tools/h100/bench.py muse_decode_layer --tests --scored`.
- Result: 13/13 pass; router-plan error ratio vs cuBLAS hi/lo `0.93`. Geomean `1.5246×` (H14 `1.5150×`). Verify 16: sliding `364.2` (H14 `372.9`), full `562.3` (`570.0`); verify 32: `478.6` (`485.3`), `878.3` (`884.5`); loads verify 16 `1.430×` (`1.405×`), verify 32 `1.419×` (`1.404×`); other loads unchanged. Log `h100_out/dl_h15.log`.
- Analysis: confirmed (−6 to −9 µs per verify-16/32 shape): the T ≥ 128 side stream was partly critical, as at T=8. Keep.

## H16 — muse_attention_decode's v3 + sliding kernels per shape, A/B inside the layer (H100)

- Date: 2026-10-23 PT
- Hypothesis: their H100 bench (their H06: 1.544× in their problem; decode 1 sliding 8.3 µs, decode 16 sliding 12.0 µs, verify 16/32 full −12% vs FA3) beats my per-shape choices (fused E01 kernel on sliding decode, bd on decode full, FA3 on verify full and verify-32 sliding) on most shapes; the in-layer A/B decides per shape.
- Setting: `dev/sync_attn.py` (22 names prefixed `_at_`/`AT_`; their plans keyed by (B, L, Hq, Hkv, sliding, page)); mode `("at", None)` runs their `_run` with their plan for the shape. Correctness: the attention gate now includes "at" (vs the FP32 reference, 5 cases incl. page 64, kv_scale 1/64, verify). A/B: `PROBE_AT=1 dev/probe_layer.py` (cur / at / fa3 for all 12 shapes, paired replays).
- Result: gate: "at" errors `1.8e-3–1.1e-2` vs the FP32 reference (same as the fused kernel; FA3 `2–8e-2`). Paired in-layer µs (cur / at / fa3), seed 11: d1s `121.0/119.8/128.9`; d1f `131.6/132.1/140.8`; d16s `182.9/181.2/189.0`; d16f `361.2/353.9/418.3`; d32s `244.4/246.1/252.8`; d32f `488.5/479.6/630.6`; v1s `197.3/194.5/195.8`; v1f `181.1/178.3/180.9`; v16s `366.0/366.3/367.4`; v16f `530.5/514.8/530.1`; v32s `446.8/462.0/446.0`; v32f `876.0/848.0/875.3`.
- Analysis: their kernels win where full-context or verify work dominates (v32f −28, v16f −16, d32f −9, d16f −7 µs) and by 1–3 µs on d1s/d16s/v1s/v1f; mine stay on d1f (bd 256 splits), d32s (bd sep 8), v16s (fused) and v32s (FA3). Adopt "at" on those 8 shapes (H17 confirms with a full bench).

## H17 — Full bench with the H16 attention choices (H100)

- Date: 2026-10-23 PT
- Hypothesis: the H16 per-shape savings carry to the bench inputs: ≈ −30 µs on verify 32 full, −15 on verify 16 full, −7 to −9 on decode 16/32 full, a few µs on sliding decode/verify 1; ≈ +1.5% geomean.
- Setting: `tools/h100/run.sh python tools/h100/bench.py muse_decode_layer --tests --scored`.
- Result: 13/13 pass; geomean `1.5359×` (H15 `1.5246×`). Per shape vs H15 (µs): v32f `852.6` (`878.3`), d16f `306.6` (`312.4`), d32f `495.2` (`502.0`), v1s `172.7` (`176.6`), v1f `194.5` (`197.4`), d1s `107.4` (`108.9`), v16f `569.9` (`562.3`, +8: bench-to-bench noise of the MoE-heavy shapes is ±5–8 µs; H16's paired probe measured −16). Loads: decode 1 `1.786×`, decode 16 `1.485×`, decode 32 `1.463×`, verify 1 `1.664×`, verify 16 `1.422×`, verify 32 `1.429×`. Log `h100_out/dl_h17.log`.
- Analysis: confirmed overall (+0.7%). Keep. Unpaired full-bench comparisons below ~1% are noise; use paired probes for small changes.

## H18 — Re-sync muse_moe_w4a16 (H05 trimmed loops, H07 merged GEMM1+GEMM2 kernel); per-bucket A/B in the layer (H100)

- Date: 2026-10-24 PT
- Hypothesis: their H05 trims (GEMM2 −5–6%, GEMM1 −1–2%) and H07's merged persistent kernel (GEMM2 streams its weights while GEMM1's last round drains; −6–7% at bs8–32, −5% at bs128, −1–2.5% at bs1/256 in isolation) carry into the layer. The merged kernel spin-waits on GEMM1 counters, so it needs all CTAs co-resident; in the layer it launches after the side-stream join with nothing else running, so that holds.
- Setting: `dev/sync_moe.py` rewritten: copies their runner (`_alloc`, `_launch_route/gemm/fin/merged`) as well; every extern kernel's `int start` becomes a device pointer (route/finalize read it at entry; the `DEF_M` macro passes `*startp` to the device function). Snapshot of their file at 2026-10-24 00:05. Glue: route on the side stream, merged or separate GEMMs + finalize on the main stream. Paired probe (`PROBE_VARIANTS`) on d1s/v1s/d16s/d32s/v16s/v32s: cur (my HARD plans, +PDL) vs their DEFAULT_PLANS separate specs (+PDL) vs merged ("m").
- Result: in-`prepare()` gate: all HARD plans ±PDL within `7.1e-3` of Marlin. Paired µs (cur → variant; controls within ±1): bucket 1 (d1s) `119.1` → sep1 `119.9`, **m1 `114.4`**; bucket 8 (v1s) `194.9` → **m8 `186.2`**; bucket 16 (d16s) `180.4` → **m16 `172.2`**; bucket 32 (d32s) `247.3` → sep32 `248.8`, **m32 `238.0`**; bucket 128 (v16s) `364.1` → sep128 `369.3`, **m128 `350.0`**; bucket 256 (v32s) `436.2` → sep256 `458.9`, m256 `444.7`.
- Analysis: the merged kernel is a real gain in the layer at T ≤ 128 (−4.7 to −14 µs per shape, about what H07 measured in isolation) and loses at T=256 (one chunk of 16 tokens per expert item re-streams weights more, as their H07 near-tie suggested). Adopt merged ("m", NT, R, CTAs/SM) for buckets 1/8/16/32/128 (and 64), keep `b223`/`b223`+PDL at 256 (H19 bench to confirm).

## H19 — Full bench with merged expert plans (H100)

- Date: 2026-10-24 PT
- Hypothesis: H18's paired savings show up in the bench: ≈ −5 to −14 µs on every shape with T ≤ 128, ≈ +1% geomean.
- Setting: `tools/h100/run.sh python tools/h100/bench.py muse_decode_layer --tests --scored`.
- Result: 13/13 pass; geomean `1.5703×` (H17 `1.5359×`). Loads: decode 1 `1.763×`, decode 16 `1.538×` (`1.485×`), decode 32 `1.512×` (`1.463×`), verify 1 `1.702×` (`1.664×`), verify 16 `1.480×` (`1.422×`), verify 32 `1.451×` (`1.429×`). Per shape (µs): d16 `228.2/298.3` (H17 `237.9/306.6`), d32 `192.5/486.1` (`200.4/495.2`), v1 `166.1/190.2` (`172.7/194.5`), v16 `350.5/547.8` (`364.0/569.9`), v32 `469.8/847.7` (`476.2/852.6`), d1 `108.4/121.1` (unchanged within noise). Log `h100_out/dl_h19.log`.
- Analysis: confirmed (+2.2%). Keep. Version saved as `dev/versions/submission_h19.py`.

## H20 — Cost of a kernel boundary, with and without PDL (H100 probe)

- Date: 2026-10-24 PT
- Hypothesis: on small shapes the layer is a chain of ~10 dependent kernels; programmatic dependent launch (Triton `launch_pdl=True` + `gdc_wait`/`gdc_launch_dependents`) should hide part of each launch, bounding what a PDL-everywhere chain could save.
- Setting: `dev/probe_pdl.py`: chains of 1/4/16 dependent copy kernels in a CUDA graph, cold L2, (a) 8 programs × 1024 elements, (b) 1024 programs × 1024 elements.
- Result: (a) `1.39 µs` per extra kernel plain vs `0.94` with PDL; (b) `2.44` vs `1.82`.
- Analysis: ~0.45–0.6 µs per boundary. Decode 1 has ~9 main-stream boundaries, so at most ~4–5 µs (~4%) if every kernel cooperated, and most of them are other agents' CUDA/Triton kernels or SGLang JIT kernels. Parked; a cheaper fusion comes first (H21).

## H21 — Merged expert kernel with fused finalize (`gmf`) vs `gm` (H100 probe)

- Date: 2026-10-24 PT
- Hypothesis: fusing the finalize (RMSNorm + weighted sum) as a third phase of the merged kernel removes one launch (~1.5–2.5 µs per shape at T ≤ 128, from H20 and the finalize's ~3 µs single-kernel time).
- Setting: `dev/probe_layer.py d1s v1s d16s d32s v16s`, `PROBE_VARIANTS` = ("mf", NT, R, CTAs/SM) per bucket, same specs as the H18 merged plans.
- Result (µs, cur → mf for the shape's own bucket): d1s `113.9 → 112.4`, v1s `186.8 → 185.4`, d16s `175.2 → 173.3`, d32s `239.7 → 237.3`, v16s `350.3 → 349.1`; control variants on the same shapes moved by up to ±2.9 µs (d32s: all variants `236.8–238.4`).
- Analysis: inconclusive: −1.2 to −2.4 µs against ±1.5–3 µs probe noise. Not adopted (the fused finalize is also newer, less-validated code in muse_moe_w4a16).

## H22 — Re-verify the current H19 submission on the resumed H100

- Date: 2026-10-24 PT
- Hypothesis: `submission.py` is byte-identical to `dev/versions/submission_h19.py`, so it should still pass all 13 tests and reproduce H19's `1.5703×` geomean within normal cross-run / resumed-node noise. Success gate: 13/13 tests, geomean at least `1.54×` (within 2% of H19), and no load-level speedup regressing by more than about 5% without a matching baseline or routing-load shift.
- Setting: `SSH_AUTH_SOCK=/tmp/okc-agent-codex.sock OKC_WS=decode-codex tools/h100/run.sh python tools/h100/bench.py muse_decode_layer --tests --scored`; current `submission.py` (SHA-256 `a2694676061e8254cbeef1a09f8a2437c879f7e373b06b20de4b87e611740553`), H100 mini-judge protocol, isolated remote workspace and GPU lock. The local harness still does not reproduce the judge's `weights_fields` router-seed search, so load-level routing can differ from the archived H19 run.
- Result: 13/13 tests passed; geomean `1.5712×`. Load speedups: decode 1 `1.768×`, decode 16 `1.535×`, decode 32 `1.517×`, verify 1 `1.708×`, verify 16 `1.479×`, verify 32 `1.446×`. Per shape, ours / SGLang (µs): d1 `108.37/194.59`, `121.04/205.58`; d16 `229.12/347.68`, `298.75/470.26`; d32 `193.06/259.87`, `486.94/833.66`; v1 `166.43/287.70`, `190.88/316.05`; v16 `352.08/546.94`, `550.42/739.09`; v32 `472.34/719.74`, `852.99/1127.95`. Replay overhead `3.49 µs`; all in-`prepare()` dense/router/MoE/attention correctness gates passed.
- Analysis: confirmed. Geomean is effectively identical to H19 (`1.5712×` vs `1.5703×`), and every load-level speedup is within about 0.4% of H19 (`1.763/1.538/1.512/1.702/1.480/1.451×`). Keep `submission.py`; the resumed node and shared-agent workflow are stable enough for the H23 plan-only attention integration test.

## H23 — Sync muse_attention_decode H08's six plans into the H19 layer (H100)

- Date: 2026-10-24 PT
- Hypothesis: the standalone attention H08 plans use smaller tiles and deeper pipelines on the four `at` full-context shapes that H19 actually routes through the synchronized kernel (decode 16/32 full and verify 16/32 full). Their H09 re-verification is stable at `1.6236×`; applying only those plan choices to the unchanged layer kernel bodies should improve the layer geomean by about 0.8–1.0%. The other two synchronized keys (decode 1 full and decode 32 sliding) are inactive under H19's `HARD["attn_mode"]` routing and therefore serve as a structural no-op.
- Setting: candidate `dev/versions/submission_h23_attn_h08.py` (SHA-256 `ee0bb762bd227ab8367276d6410becb83d99b5402cf3bbd85be727114e38e741`) is copied from H22/current `submission.py` with exactly six `AT_PLANS` values changed to attention H08; all kernel bodies and routing are byte-identical. Baseline is the immediately preceding H22 run at `1.5712×`. Run `SSH_AUTH_SOCK=/tmp/okc-agent-codex.sock OKC_WS=decode-codex tools/h100/run.sh python tools/h100/bench.py muse_decode_layer --file dev/versions/submission_h23_attn_h08.py --tests --scored`. Adoption gate: 13/13 tests, geomean at least `1.583×` (+0.75%, above H19/H22 rerun drift), at least three of the four active affected full-context shapes improve, and no scored shape regresses by more than 2%. Only if all gates pass are the six plan values copied into `submission.py`.
- Result: 13/13 tests passed; geomean `1.5846×` versus the immediately preceding H22 baseline `1.5712×` (+0.85%). Load speedups: decode 1 `1.760×`, decode 16 `1.556×`, decode 32 `1.550×`, verify 1 `1.706×`, verify 16 `1.490×`, verify 32 `1.467×`. Per shape, ours / SGLang (µs): d1 `108.38/194.08`, `121.78/204.94`; d16 `228.82/348.08`, `288.22/471.54`; d32 `193.89/260.86`, `464.51/834.05`; v1 `165.84/285.90`, `190.21/315.98`; v16 `351.92/548.00`, `540.91/737.82`; v32 `471.84/721.55`, `817.30/1114.45`. Replay overhead `3.44 µs`; all in-`prepare()` dense/router/MoE/attention correctness gates passed.
- Analysis: confirmed and adopted. Relative to H22, all four actively affected shapes improved: decode 16 full `298.75 → 288.22 µs` (-3.5%), decode 32 full `486.94 → 464.51` (-4.6%), verify 16 full `550.42 → 540.91` (-1.7%), and verify 32 full `852.99 → 817.30` (-4.2%). Every adoption gate passed: geomean exceeds `1.583×`, four of four active shapes improved, and the largest regression among the other eight shapes was only 0.6%. The two other changed plan keys remain inactive under `HARD["attn_mode"]`, as predicted. Copy the six plan values into `submission.py`; preserve H19 separately as `dev/versions/submission_h19.py` and H23 as `dev/versions/submission_h23_attn_h08.py`.

## Status after H23 (2026-10-24 PT)

- `submission.py` = `dev/versions/submission_h23_attn_h08.py` (H100 mini-judge `1.5846×`, 13/13 tests; `TUNE = False`, correctness gates on). H19 remains preserved at `dev/versions/submission_h19.py`. No experiment running.
- Judge: best completed check E07 `1.5013×` (95% `1.4788–1.5238×`, job `c96be557b7d04de0`, code `dev/versions/submission_e07.py`). E04 `1.1847×`, E05 `1.3775×` and E06 `1.4262×` also passed; no job remains queued. No scored submission yet, so the problem is not on the leaderboard; the archived leader at the pause was `2.1008×`.
- Current-code mapping: E07 is the best judge-verified snapshot; H23 is the best local candidate and is not yet judge-checked. H22 proved the underlying H19 state stable, then H23 changed only the six attention plans and improved it. Submit H23 after the 17:00 PT budget reset; do not spend another H100 run before then unless a new code hypothesis is pre-registered.
