# `muse_prefill_layer` experiment log

Each experiment changes one implementation choice. The official H200 `okc check` is the source of correctness and performance results. A check does not enter the leaderboard. Loads: `turn 1` (753 tokens; sliding x46 + full x16), `turn 4` (4 x 753 tokens; sliding x46 + full x16), `first turn` (16,384 tokens; full ctx 0 x16, sliding ctx 32K x138, full ctx 32K x16, full ctx 64K x16). The overall speedup is the geometric mean over the three loads.

## Backlog (next steps; keep current)

State after H21 on 2026-10-24: E02–E04 all passed with no flags; judge best is E04 at **`1.2948×`** (95% CI `1.2754–1.3142×`). A fresh full H100 run reproduced H14 at `1.2856×` (previously `1.2865×`), and current `submission.py` remains byte-identical to the E04 snapshot. The standalone natural-K NVFP4 WGMMA gate is correct and `1.2694×` faster than its matched MMA kernel, but is not integrated into the layer. Not on the scored board yet. Priorities: P1 = do next, P2 = next major lever, P3 = opportunistic. When an item is done or refuted, mark it with the experiment that settled it.

Open:
- **P1 (P1): put E04 on the board.** Score the exact current/E04 snapshot: its check is `1.2948×`, its lower CI bound is `1.2754×`, and it is both the H100 and H200 best candidate.
- **P2 (P1/P2): finish the wgmma expert kernel (H18).**
  - Draft: `dev/versions/h18_wgmma_draft_submission.py`, template `gemm_w<MODE, TM, R, STAGES>`, TM ∈ {32, 48, 64, 96}. Proven pieces: `dev/wgmma_t1.py` (A from registers, 128-byte-swizzle B descriptor, bit-exact vs torch; see LEARNINGS.md).
  - H20/H21 resolved the standalone risks for fixed `MODE=1, TM=64, R=1, STAGES=2`: natural-K codes/scales, `sm_90a`, descriptors and output layout are correct (`3.687e-7` error, zero spills), and WGMMA is `1.2694×` faster than a matched MMA kernel over 753-token-scale work.
  - Smallest next integration gate: add only the fixed MODE1 kernel and a separate natural-K W13 pack to a development harness, wire a launch wrapper with 128 KiB shared-memory opt-in, and compare GEMM1 on H10's real 753-token routing against `gb1_n6_r2_w8` (H15: ~`371 µs`). Require correctness within the layer tolerance and ≥`10%` GEMM1 gain before implementing MODE2, other tile shapes, hybrid routing or a full layer candidate.
  - Why: ncu shows the CUDA expert kernel is bound by `mma.sync` plus dequant at every tile config (H15/H16; ~207 TFLOP/s at 753 tokens).
  - Expected 1.5–2× on the small-expert path, i.e. turn 1 `~1.3–1.4×` and turn 4 `~1.35×`. Turns 1 and 4 are two thirds of the score.
  - This is also the seed of the shared wgmma GEMM component (AGENTS.md, Next round plan).
- **P3 (P3): non-MoE time.** `~360 µs` at 753 tokens; at 16K tokens the norm kernels take `1.07 ms` and the dense GEMMs `4.2 ms` (near peak). Fusion candidates for the glue/norm kernels.
- **P4 (P3): retune the hybrid threshold** τ (grouped-GEMM vs CUDA per expert by route count; 512 at 3012 tokens, 256 at 16K now) once P2 lands.

Tried and rejected:
- Own Triton W4A16 MoE: E01 was silently wrong for many tile configs (`inline_asm_elementwise` with `pack=4` depends on Triton's register layout). The layout-safe v3/v4 stay below ~380 TFLOP/s with no dequant/MMA overlap (H01–H03).
- Dequant on a side stream: never overlapped (H07).
- A local-only alignment for Marlin: no layer-level gain (H06/H07).
- Tuning on synthetic routing: the reference router's routing is far more skewed (3012 tokens: top expert 1901 of 4308 local routes); always tune on real routing (H10).

## B00 — SGLang-equivalent starting point, plus an on-GPU MoE benchmark

- Date: 2026-10-23 PT
- Code: `submission.py` = `baseline.py`'s layer verbatim in `kernel_fn` (`MOE_TRITON_MIN_T = 1 << 30`, so the Triton MoE is never used in timed calls). `prepare()` additionally builds a nibble-repacked copy of the expert weights and (untimed, `BENCH = True`) prints the environment and a benchmark of a draft Triton NVFP4 grouped-GEMM MoE against SGLang's Marlin path.
- Hypothesis: (1) the timed numbers should match SGLang within noise (speedup ~1.00x) and the profile will show where the time goes; at prefill sizes the routed experts (two `moe_wna16_marlin_gemm`, mma.sync-based W4A16) should dominate, since ~30K local routes at 16K tokens are ~3 TFLOP of expert math on top of ~3.2 TFLOP of dense GEMMs. (2) A Triton persistent grouped GEMM that dequantizes NVFP4 in registers (E2M1 nibble -> E4M3 bits -> BF16, times the E4M3 block scale, both exact in BF16; FP32 global scale in the epilogue) and uses Hopper wgmma may beat Marlin at the 3K and 16K token sizes, where Marlin is compute-bound.
- Setting: `okc check submission.py --json`; official H200, CUDA-graph replay, cold L2, paired with SGLang. The bench uses synthetic skewed routing at T = 753, 3012, 16384 (local routes printed), times Marlin's whole expert path and each Triton GEMM config (graph replay, 512 MB L2 flush), checks every config's output against the first config's, and the best pair's full path against Marlin and an FP32 per-token reference on 12 tokens. Job `515c4ff2f9994513`.
- Result: 5/5 tests passed. Overall speedup `1.0021x` (95% CI `0.9871–1.0171x`); score `386586.7 µs`. Per shape, ours vs same-run SGLang (µs): turn 1 sliding `1114.0` vs `1112.4`, turn 1 full `1481.6` vs `1483.2`, turn 4 sliding `3291.0` vs `3294.0`, turn 4 full `4936.7` vs `4930.8`, first turn full ctx 0 `17141.5` vs `17480.2`, first turn sliding ctx 32K `16779.5` vs `16878.6`, full ctx 32K `21325.6` vs `20938.0`, full ctx 64K `24355.3` vs `24974.4`. Profile: the two `marlin_moe::Marlin` calls take 844 µs of 1219 µs (69%) at 753 tokens, 2242 µs of 3407 µs (66%) at 3012 tokens and 10.9–11.9 ms of 16.9–25.8 ms at 16384 tokens. cuBLAS dense GEMMs run at ~750–800 TFLOP/s at 16K tokens (near peak); FA3 is 0.3 ms (sliding) to 8.1 ms (full, 64K ctx); the two norm-residual boundaries ~0.4 ms each, `act_and_mul` 0.29 ms, `count_and_sort` 0.09 ms at 16K. Environment: torch 2.14.1+cu130, CUDA 13.0, Triton 3.8.0, Python 3.12; flashinfer, deep_gemm, sgl_kernel, quack, cutlass DSL 0.7.0.post1 and tilelang 0.1.12 are installed; `torch._grouped_mm` exists. Draft Triton MoE (synthetic routing with 1.8 local routes/token): correct (rel. L2 vs FP32 ref `3.8e-3`, Marlin's `4.8e-3`), but best GEMM1 268 TFLOP/s and GEMM2 345 TFLOP/s at 16K tokens; whole path 10.58 ms vs Marlin 12.93 ms at 16K, 3.09 vs 2.49 ms at 3012, 1.61 vs 1.00 ms at 753. Every config used wgmma; the large tiles hit 255 registers.
- Analysis: the run matches SGLang, as expected. Marlin is the dominant cost at every size and runs far below roofline (e.g. ~280 TFLOP/s-equivalent at 16K tokens; at 753 tokens it reads 0.8 GB of weights in 844 µs, ~1 TB/s). The draft Triton kernel is ALU-bound on dequantization: ~12 integer/convert instructions per weight element (int32 nibble math, FP8 convert, FP32 scale multiply) costs more issue slots than the wgmma it feeds unless BM is very large, and it shows as poor scaling at 753 tokens (1 µs-class tiles dominated by dequant). Next: dequantize with packed inline PTX (8 nibbles per 32-bit word into 4 bf16x2 registers with and/shift/or, then one `mul.rn.bf16x2` by the block scale, Marlin-style, with the 2^-126 subnormal offset folded into the scale and global scale) to cut dequant to ~2.4 instructions per element. Keep B00 as the reference; `MOE_TRITON_MIN_T` stays off.

## E01 — Triton NVFP4 grouped-GEMM MoE with packed PTX dequant, tuned in `prepare()`

- Date: 2026-10-23 PT
- Code: `submission.py` with the v2 kernel: weights nibble-repacked (lossless) so one 32-bit word holds 8 E2M1 codes that inline PTX (`tl.inline_asm_elementwise`, pack=4) turns into four bf16x2 registers with and/shift/or plus one `mul.rn.bf16x2` by the E4M3 block scale x 2^119 (~2.4 instructions per element instead of ~12). Routes sorted by local expert with `torch.sort` (other GPUs' routes in a 33rd bucket); a persistent kernel walks (expert, BM routes, BN outputs) tiles; GEMM1 fuses SiLU(gate)*up (replacing `act_and_mul`), GEMM2 scatters rows to (token, slot); SGLang's post-expert-norm weighted sum finishes. `prepare()` times 8 GEMM1 and 8 GEMM2 configs per token bucket (753 / 3012 / 16384, synthetic skewed routing), checks each against B00's validated v1 kernel, checks the chosen pair against an FP32 per-token reference and Marlin, and enables the Triton path in `kernel_fn` only for buckets where it is correct and >3% faster than Marlin (else Marlin; B00's v1 pair is the fallback at 16K if v2 fails).
- Hypothesis: with dequant at ~2.4 instructions per weight element the kernel stops being ALU-bound: at 16K tokens the GEMMs should reach well over 400 TFLOP/s (Marlin ~280), and at 753 tokens approach the 0.8 GB weight-streaming bound (~0.2 ms vs Marlin's 0.84 ms). Expected overall speedup ~1.3–1.6x if all three buckets switch.
- Setting: `okc check submission.py --json`, official protocol as in B00. Job `cbb55730937345b6`.
- Result: 5/5 tests passed, but the tuner enabled no bucket (`PLAN {}`), so the timed path was B00's: speedup `1.0009x` (95% CI `0.9859–1.0159x`). Bench (H200, synthetic routing, R = 1379 / 5390 / 30022 local routes at 753 / 3012 / 16384 tokens): every SWAP config and several non-swap ones were wrong (rel. err `1e+00` vs v1); correct ones were `(False,64,128,4w)` for GEMM1 and `(False,128,256,8w)` for GEMM2. Timings (µs, GEMM1 / GEMM2 best of any config, right or wrong): 16K `6579 / 2331` (306 / 432 TFLOP/s), 3012 `1766 / 827`, 753 `908 / 370`. Whole correct path vs Marlin: 16K `13990` vs `12568`, 3012 `3177` vs `2368`, 753 `1405` vs `976`. Torch-based route prep (`torch.sort` + `searchsorted`): 64–73 µs at every size.
- Analysis: `tl.inline_asm_elementwise(..., pack=4)` is not safe for this use. It hands the asm 4 consecutive elements of the thread's registers, and which elements those are depends on the layout Triton picks. For a dot operand Triton hoists the dot-operand layout above the elementwise ops, so the packed asm read bytes from the wrong K positions. Packed dequant also helped less than expected: the best GEMM1 rose from 268 to 306 TFLOP/s, so dequant ALU was not the only limit. Revert to Marlin in timed calls (nothing was enabled anyway). Next: a layout-independent dequant (`pack=1` on int32 words) and the H100 for iteration.

## H01 — Layout-independent packed dequant (v3): 8 K=16 dots per 128-element block (H100)

- Date: 2026-10-23 PT
- Hypothesis: running the PTX with `pack=1` on whole int32 words (8 codes in, 4 bf16x2 words out) makes the result independent of Triton's register layout, so every tile config is correct. With the nibbles permuted so that each bf16x2 half covers a contiguous 16-element K chunk (one scale group), a 128-element K block becomes 8 K=16 dots whose operands are plain bit-casts. That should keep dequant near 2.4 instructions per element and let SWAP (A from registers) configs work.
- Setting: H100 (judge-matched env), `tools/h100/run.sh "flock /tmp/okc_gpu.lock python muse_prefill_layer/dev/run_prepare.py"`, i.e. E01's tuner in `prepare()` with v3 kernels: 9 GEMM1 and 8 GEMM2 configs (SWAP and not, BM 32–256, register prefetch of the next block's words on/off) at 753 / 3012 / 16384 tokens, each checked against v1. Plus a `torch._grouped_mm` (CUTLASS BF16 grouped GEMM) throughput probe at GEMM1's shape (R = 29964, [R, 4096] x [32, 4096, 8192]).
- Result: all configs correct (err `0` vs v1). Best GEMM1 / GEMM2: 16K `7520 / 3347` µs (267 / 300 TFLOP/s), 3012 `1675 / 1026`, 753 `697 / 508`. Register prefetch hurt everywhere (e.g. 753 GEMM1 `1353` with vs `697` without). Whole path vs Marlin: 16K `11107` vs `13442` (enabled), 3012 `2720` vs `2536`, 753 `1233` vs `1001`. `torch._grouped_mm`: `3037 µs`, 662 TFLOP/s, err `1.7e-3`. Triton route prep (2 kernels): 19 µs vs 64–71 µs for the torch version.
- Analysis: layout independence is solved. Speed is not: 16 K=16 dots per K block, each converting its operand to the wgmma layout, are slower than v2's 2 K=64 dots. A BF16 grouped GEMM runs at 662 TFLOP/s, about twice our best, which sets the target for a dequantize-then-GEMM path at large token counts. Next (H02): (a) v4, which permutes nibbles inside each word so that joining the asm outputs rebuilds a K-ordered `[BN, KB]` tile (one dot per block); (b) "DG", which dequantizes all 32 local experts to exact BF16 and runs `torch._grouped_mm`.

## H02 — v4 single-dot fused kernel and the DG path (H100)

- Date: 2026-10-23 PT
- Hypothesis: (a) v4 keeps each word's 8 codes in place but permutes them (c3,c1,c2,c0,c7,c5,c6,c4), so `join`/`reshape` of the 4 PTX outputs is exactly K order (verified bit-exactly in Python). That means one dot per K block and no extra layout conversions, so v4 should beat v3's 16 small dots. (b) DG pays a fixed dequant cost (write 3.2 GB of BF16, ~1.2 ms at 3.35 TB/s) but then runs at ~660 TFLOP/s, so it should win at 16K tokens and lose at 753.
- Setting: `dev/probe_moe.py 753,16384` with `G1`/`G2` config lists (SWAP and not, BM 64/128, BN 64–256, KB 128/256), DG = Triton dequant → gather → `torch._grouped_mm` (GEMM1) → SiLU kernel → `torch._grouped_mm` (GEMM2) → finalize kernel (gs applied after the GEMMs, BF16 rounding as SGLang). Correctness vs v1 (GEMMs) and vs an FP32 reference on 12 tokens (whole path).
- Result: all v4 configs correct; KB = 256 runs out of shared memory. Best at 16K: GEMM1 `5629 µs` (357 TFLOP/s, `(False,128,128,8w,3st)`), GEMM2 `2629 µs` (382 TFLOP/s, `(False,128,256,8w)`), whole path ≈ 8.5 ms vs Marlin `13394`. At 753: GEMM1 `766`, GEMM2 `355` vs Marlin `987` total. DG: 16K `7640 µs` (err `4.85e-3`, Marlin `4.84e-3`); 753 `3190 µs`.
- Analysis: v4 is the best fused variant (+33% over v3 at 16K) but still ~half of grouped_mm's rate. DG is the fastest at 16K (1.75x Marlin's MoE time) and, as expected, hopeless at 753. At 753 the fused kernel is still ~10% slower than Marlin. Next: is the small-T gap tuning (stages, CTAs/SM, warp specialization) or structure?

## H03 — Small-T: tuning or structure? (H100)

- Date: 2026-10-23 PT
- Hypothesis: at 753 tokens (avg ~42 routes/expert) a 128-row tile wastes ~2/3 of the MMA work and the kernel has 1 CTA/SM (233 KB smem). Smaller footprints (2–3 CTAs/SM), fewer stages, or Triton's `warp_specialize=True` loop option should overlap one CTA's dequant with another's MMA. Marlin's own block size (64 chosen by SGLang) is a second knob.
- Setting: `dev/probe_moe.py 753,3012` with stages 1–3, 1–4 programs/SM, BN 64–256, `tl.range(..., warp_specialize=True)`; Marlin with `moe_block_size` 8/16/32.
- Result: 753 best GEMM1 `688 µs` (`(False,64,64,4w,2st,3/SM)`, 57 KB smem), GEMM2 `348` (`(False,128,256,8w,ws)`), ~1.05 ms total vs Marlin `994`. 3012: GEMM1 `1550` (`(False,128,128,8w,3st,ws)`), GEMM2 `693` (`(False,128,256,8w,3st,ws)`), ~2.27 ms total vs Marlin `2548` (–11%). `warp_specialize` compiles for some tiles (and fails in `NVGPUWarpSpecialization` for `(64,128,4w)`). Marlin: bs 8 / 16 / 32 = `1928 / 1127 / 967` at 753 (default 64: `1000`), worse at 3012.
- Analysis: tuning gives ~10% at most, so the limit is structural. ncu on `(False,64,64,4w,2st,3/SM)` at 753: L1/TEX (incl. shared) throughput 83%, SM throughput 34%, 0.34 issued instructions/cycle/scheduler, top stall L1TEX scoreboard. The TTGIR shows why: each K block runs dequant → `local_alloc` (B tile to smem) → `warp_group_dot` → `warp_group_dot_wait pendings=0`, so MMA never overlaps dequant within a CTA. The weight words are also staged through an unswizzled (`vec=1`) smem buffer. A register-produced wgmma operand cannot be multi-buffered by Triton's pipeliner. Decision: use the fused kernel only where it wins (3012); look at DG for large T; small T stays on Marlin until a different kernel structure is available.

## H04 — DG components (H100, 16K tokens)

- Date: 2026-10-23 PT
- Hypothesis: DG's 7.6 ms at 16K should be ~1.2 ms dequant + 4.4 ms of GEMMs + <0.5 ms of glue. Anything above that is a fixable glue kernel.
- Setting: `dev/probe_dg.py 16384`, each component timed alone (cold L2, graph replay); dequant tiles (BN x KB) 8–128 x 128–1024, SiLU and gather tiles.
- Result: dequant w13 (2.15 GB written) `1000–1296 µs` (best `BN=8, KB=1024` or `16x1024`, ~2.7 TB/s); gather `180 µs`; GEMM1 `2934` (R = 30022, 671 TFLOP/s); SiLU `634–901` (best `BR=8, BC=512`); GEMM2 `1470`; finalize `163`; route prep `34`; whole DG `7572`.
- Analysis: the GEMMs are at ~670 TFLOP/s (near cuBLAS's dense rate). SiLU at ~0.65 ms is still ~2.5x its traffic floor (735 MB). The dequant (~1.5 ms for w13 + w2) depends only on the weights, so it can run on a side stream from the start of `kernel_fn`, concurrently with the compute-bound QKV GEMM, attention, O projection and pooler (SGLang already uses a side stream for the router). It is still recomputed every call; nothing derived from the weights is stored at another precision. Next: side-stream dequant inside the full layer, measured with `bench.py`, for the 16K and 3012 buckets.

## H05 — Whole layer: DG at 16K with side-stream dequant, v4 fused at 3012, Marlin at 753 (H100)

- Date: 2026-10-23 PT
- Hypothesis: from H02–H04 the MoE goes from 13.4 to ≈6.5 ms at 16K tokens (DG; less where the side-stream dequant hides behind the ~4 ms of attention and dense GEMMs before the MoE) and from 2.55 to ≈2.3 ms at 3012 tokens (v4 fused, warp-specialized tiles). 753 stays on Marlin. Expected on the H100 mini-judge: first turn ≈1.4–1.5x, turn 4 ≈1.05–1.08x, turn 1 ≈1.0x, geomean ≈1.15–1.2x.
- Setting: `submission.py` with `BENCH = False` and hardcoded `MOE_ROUTE = {0: Marlin, 1: fused v4 (False,128,128,8w,3st,ws) / (False,128,256,8w,3st,ws), 2: DG}`; DG tiles: dequant `(16 rows, 1024 K, 8w)`, SiLU `(8, 512, 4w)`, gather `(16, 1024, 4w)`. `tools/h100/run.sh python tools/h100/bench.py muse_prefill_layer --tests --scored` (no router-seed search, so local loads differ somewhat from the judge's).
- Result: 5/5 tests pass (e.g. 4096-token test: update err `5.0e-2`, bound `0.114`). Per shape, ours vs SGLang (µs): turn 1 sliding `981.95` vs `981.60` (1.000x), full `1469.6` vs `1467.6`; turn 4 sliding `2762.9` vs `2968.1` (1.074x), full `4335.1` vs `4582.9` (1.057x); first turn full ctx 0 `12143.6` vs `16417.7` (1.356x), sliding 32K `12200.7` vs `17298.4` (1.420x), full 32K `16078.9` vs `20147.0` (1.252x), full 64K `19792.3` vs `23699.1` (1.197x). Loads: turn 1 `0.999x`, turn 4 `1.068x`, first turn `1.367x`; geomean `1.1342x`.
- Analysis: as predicted. At 16K the layer saves 4.1–5.1 ms, a bit less than DG's standalone saving (13.4 → 7.6 ms MoE), so the side-stream dequant is not hiding much, probably because it competes with the compute-bound kernels for SMs. Keep: this is the first real gain. Next targets by geomean weight: turn 1 (753 tokens, still Marlin, 1/3 of the score); turn 4 (DG with overlap might beat the fused kernel at 3012); first turn (SiLU kernel at ~2.5x its traffic floor, and whether the side stream helps at all).

## E02 — H05's layer on the judge (DG at 16K, fused v4 at 3012, Marlin at 753)

- Date: 2026-10-23 PT
- Code: H05's `submission.py` (snapshot `dev/versions/e02_submission.py`): `BENCH = False`, hardcoded `MOE_ROUTE`, Triton route alignment, DG with side-stream dequant.
- Hypothesis: H05 measured 1.134x on the H100. On the H200, the memory-bound dequant runs ~1.4x faster and Marlin's MoE share is similar (B00 profile), so expect ≈1.13–1.18x: first turn ≈1.35–1.45x, turn 4 ≈1.05–1.08x, turn 1 ≈1.0x.
- Setting: `okc check submission.py --json`, official protocol. Job `4753dd8eaa964c47`.
- Result: passed 5/5 tests with no flags. Overall speedup **`1.1438×`** (95% CI `1.1267–1.1610×`), score `338692.4 µs`. Per shape (ours vs same-run SGLang): turn 1 sliding `1160.90` vs `1159.92 µs` (`0.999×`), full `1503.02` vs `1502.29` (`1.000×`); turn 4 sliding `3244.25` vs `3457.33` (`1.066×`), full `4696.12` vs `4909.22` (`1.045×`); first turn full ctx 0 `12545.19` vs `18214.19` (`1.452×`), sliding ctx 32K `11679.86` vs `17051.22` (`1.460×`), full ctx 32K `15773.01` vs `20442.62` (`1.296×`), full ctx 64K `19163.49` vs `23907.28` (`1.248×`). Loads: turn 1 `0.999×`, turn 4 `1.059×`, first turn `1.414×`.
- Analysis: this confirms H05's first real gain on H200 and closely tracks its H100 `1.1342×`. As expected, Marlin at turn 1 stays at parity and the 3012-token fused path is only a modest win; nearly all score comes from DG at 16K. The profile also confirms that the side-stream dequant is not hidden: at 16K the grouped GEMMs remain ~`4.0–4.6 ms`, while dequant is ~`1.16 ms`, SiLU `0.58–0.61 ms`, gather `0.14–0.15 ms`, and finalize `0.13–0.14 ms`. Keep only as the baseline for the routed-only and CUDA changes in E03.

## H06 — Does SGLang's EP alignment slow Marlin down? (H100)

- Date: 2026-10-23 PT
- Hypothesis: SGLang's `moe_align_block_size` puts every non-local route (~7/8 of them) first, in padded expert −1 blocks (~80 blocks of 64 at 753 tokens), which Marlin must schedule and skip. If that unbalances its CTAs, an alignment of only the local routes should speed Marlin up noticeably at 753 tokens, where it reads weights at only ~0.9 TB/s.
- Setting: `dev/probe_marlin.py 753,3012`: Marlin GEMM1 + `silu_and_mul` + GEMM2 + finalize with (a) SGLang's alignment and (b) a host-built local-only alignment, `moe_block_size` 16/32/48/64, `use_atomic_add` on/off; compared with SGLang's default path (bs 64).
- Result: 753 tokens: default `999 µs`; best `916 µs` (bs 48, local alignment), bs 32 local `937`, bs 64 local `982`, bs 16 `1069`. Local alignment helps 1.5–3% at every bs. Atomic add: no gain, larger error (`3e-3` vs `1e-4`). 3012 tokens: default `2555`; bs 64 local `2543–2556`; smaller bs worse.
- Analysis: the expert −1 blocks are not Marlin's problem (only 2–3%); Marlin is simply slow at ~42 tokens/expert. bs 48 + local alignment is worth −8% on the 753-token MoE, at no risk. Implemented on the device as `_marlin_pad_kernel` (one program per expert pads its routes from the Triton alignment).

## H07 — Whole layer: Marlin bs 48 + local alignment at 753; DG vs fused at 3012 (H100)

- Date: 2026-10-23 PT
- Hypothesis: (a) turn 1 gains ~8% of its MoE (~80 µs of ~980 µs per layer), i.e. ~1.07–1.09x. (b) At 3012 tokens, DG with the side-stream dequant might beat the fused v4 kernel: GEMMs ~0.9 ms plus glue ~0.3 ms, and a ~1.5 ms dequant that overlaps the ~0.7–1.7 ms pre-MoE phase. The fused kernel costs ~2.27 ms.
- Setting: `bench.py muse_prefill_layer --tests` + `--case` for the four turn-1/turn-4 shapes, with `submission.py` (`MOE_ROUTE[0] = marlin_local`, bucket 1 fused) and `dev/h07_dg3012.py` (same, bucket 1 = DG).
- Result: all tests pass. (a) turn 1 sliding `992.9` vs SGLang `986.1 µs` (0.992x), full `1366.8` vs `1380.1` (1.010x): no gain. (b) Turn 4 with the fused kernel: sliding `2761.5` vs `2938.5` (1.065x), full `4352.7` vs `4625.6` (1.063x). With DG: sliding `3865.8` vs `3062.1` (0.791x), full `5469.9` vs `4672.1` (0.855x).
- Analysis: (a) the 8% from H06's synthetic routing does not carry over to the judge-style inputs (real routing, `case_fields` local range), so revert turn 1 to SGLang's Marlin path (simpler, same speed). (b) DG at 3012 is ~1.1 ms slower than the fused kernel, so the side-stream dequant does not overlap at all: the cuBLAS/FA3 kernels occupy every SM and the dequant runs serially next to them. The side stream only adds risk; keep the dequant on the main stream (H08 checks this at 16K). Every remaining lever (turn 1, turn 4, and first turn beyond DG) needs a faster fused W4A16 GEMM than Triton gives (H03: no MMA/dequant overlap), i.e. a hand-written kernel.

## H08 — muse_moe_w4a16's CUDA W4A16 kernels at prefill sizes (H100)

- Date: 2026-10-23 PT
- Hypothesis: the muse_moe_w4a16 agent's CuPy/NVRTC kernels (swap-AB `mma.sync`, NVFP4 codes repacked so each lane's 16-byte load is its A fragment, 3 instructions + 1 bf16x2 FMA per 8 values, CTA-shared x tile; 2.0–2.15 TB/s at ≤256 tokens on the H100) avoid exactly what limits our Triton kernel (H03: smem staging of W, no MMA/dequant overlap). They re-stream the weights once per 8·NT-token chunk, so at ~42 tokens/expert (753 tokens) NT = 4–8 should read the weights 1–2 times and beat Marlin.
- Setting: their CUDA source copied into `submission.py` with two changes: `local_start` read from a device pointer (ours is a tensor input), and family B instantiated for (NT, R) ∈ {(4,1), (4,2), (6,1), (8,1), (8,2)}. `dev/probe_cu.py 753,3012`: whole expert path (route, GEMM1, GEMM2, finalize) vs SGLang's Marlin path, two `local_start` values, FP32 reference on 12 tokens.
- Result: correct everywhere (err `2.96e-3` vs Marlin's `4.85e-3`). 753 tokens: best `(NT 4, R 2, 2 CTAs/SM)` `809 / 774 µs` vs Marlin `995 / 939` (−19%); `(4,1,2)` `1025`; NT 6/8 `1278–1657` (1 CTA/SM at 150–200 KB smem; `(8,2)` spills). 3012 tokens: best `(4,2,2)` `2592 / 2517` vs Marlin `2494 / 2459` (tie; fused v4 is ~2.27 ms).
- Analysis: a real gain for the 753-token bucket, from a kernel designed for decode sizes. Larger chunks lose to occupancy (smem-limited to 1 CTA/SM and 4 warps), so this family will not scale to 3012 as is. Next: wire bucket 0 to it and measure the layer (H09).

## H09 — Whole layer with the CUDA path at 753 tokens (H100)

- Date: 2026-10-23 PT
- Hypothesis: H08's −19% on the 753-token MoE (~190 µs of a ~980 µs layer) gives turn 1 ≈1.2x on the H100; the other buckets are unchanged from H05.
- Setting: `submission.py` with `MOE_ROUTE = {0: CUDA (4,2,2)/(4,2,2), 1: fused v4, 2: DG}` (CUDA kernels compiled and packed in `prepare()`, ~15 s; Marlin fallback if CuPy is missing). `bench.py muse_prefill_layer --tests --scored`.
- Result: 5/5 tests pass. Turn 1 sliding `906.6` vs SGLang `977.9 µs` (1.079x), full `1401.4` vs `1466.9` (1.046x); turn 4 `1.075x` / `1.056x`; first turn `1.358x / 1.416x / 1.251x / 1.199x`. Loads: turn 1 `1.068x`, turn 4 `1.068x`, first turn `1.366x`; geomean `1.1591x` (H05: `1.1342x`).
- Analysis: turn 1 improves by ~7%, less than H08's −19% MoE suggested. The judge-style inputs have different local loads than my synthetic routing, and the full-layer share of the MoE is smaller than assumed. Keep. The 753–3012-token MoE is still the main lever: both the CUDA kernel (mma.sync, limited by occupancy at larger chunks) and the Triton one (no MMA/dequant overlap) run far below the ~0.3 ms streaming floor at 753 tokens.

## H10 — 8-warp CUDA CTAs; every MoE path re-measured on real routing (H100)

- Date: 2026-10-23 PT
- Hypothesis: (a) At 753 tokens the CUDA path re-streams each expert's weights once per 32-token chunk; 64-token chunks lost in H08 only because 200 KB of smem leaves 4 warps/SM. Letting 8 (or 16) warps share one CTA's x tile should make larger chunks and more rows per warp (R) pay off. (b) The H09 layer gain (−71 µs) was far below H08's standalone gain (−205 µs), so my synthetic routing is not representative. Re-measure all paths on the reference router's real routing (`reference.ref_front` → top-8, `case_fields` local range).
- Setting: family B templated on warps per CTA (`gemm_b<MODE, NT, R, NW>`, loops stride `NW*32`); `dev/probe_cu.py` with real routing from the scored cases (753: turn 1 sliding; 3012: turn 4 sliding; 16384: first turn sliding 32K), CUDA specs (NT, R, warps, CTAs/SM), plus the fused v4 and DG paths. `dev/prof_layer.py` for the per-kernel layer breakdown.
- Result: real routing is far more skewed than the synthetic one. 753: R = 1145 over 15 experts (largest 382); 3012: R = 4308 over 18 (largest 1901); 16384: R = 23808 (largest 12026). The TASK floors imply the judge targets ≈1359 / 5547 / 30.5K local routes, so its loads are higher than this router's but likely similarly skewed. Layer profile at 753 (H09 code): our two CUDA GEMMs `408 + 216 µs` vs Marlin's `653 µs`. Whole expert path on real routing (µs):

  | tokens | Marlin | fused v4 | DG | CUDA (4,2,4w,2/SM) | CUDA (6,2,8w,1/SM) |
  |---|---|---|---|---|---|
  | 753 | 654 | 785 | 2192 | 611 | **551** |
  | 3012 | 1983 | 1741 | 2816 | 1962 | **1672** |
  | 16384 | 10410 | 6723 | **6043** | – | 8535 |

  Other CUDA specs at 753 / 3012: (4,2,8w) `588 / 1837`, (4,1,8w,2) `604 / 1981`, (6,1,8w) `695 / 2191`, (8,1,8w) `718 / 2218`, (8,1,16w) `681 / 1996`.
- Analysis: (a) more warps per CTA plus R = 2 (two 16-row tiles per warp, reusing each x fragment) is the best CUDA shape: −16% vs Marlin at 753 and 3012. Larger chunks with R = 1 still lose, so x-fragment reuse matters more than weight re-streaming here. (b) Decision: CUDA (6,2,8w) for buckets 0 and 1, DG for bucket 2. Under real skew the 3012 case prefers CUDA over fused v4 (1672 vs 1741).

## H11 — Whole layer: CUDA (6,2,8w) at 753 and 3012, DG at 16K (H100)

- Date: 2026-10-23 PT
- Hypothesis: H10's −16% MoE time at 753 and 3012 gives turn 1 and turn 4 ≈1.10x each on the H100 (from 1.068x), first turn unchanged (≈1.37x): geomean ≈1.18x.
- Setting: `MOE_ROUTE = {0: CUDA (6,2,8w,1/SM) x2, 1: same, 2: DG}`; `bench.py muse_prefill_layer --tests --scored`.
- Result: 5/5 tests pass. Turn 1 sliding `872.2` vs `987.7 µs` (1.133x), full `1359.7` vs `1468.4` (1.080x); turn 4 sliding `2716.8` vs `2967.8` (1.092x), full `4324.6` vs `4611.4` (1.066x); first turn `1.360x / 1.415x / 1.251x / 1.199x`. Loads: turn 1 `1.114x`, turn 4 `1.083x`, first turn `1.370x`; geomean `1.1823x` (H09 `1.1591x`).
- Analysis: matches the prediction for turn 1, a bit under it for turn 4. Keep. This is the next judge candidate after E02.

## H12 — DG: dequantize only routed experts, after routing; early exits in the glue kernels (H100)

- Date: 2026-10-23 PT
- Hypothesis: the 16K profile (H11 code) shows dequant `1559 µs`, SiLU `600`, gather `156`. (a) The side stream never overlapped (H07), so dequantizing after routing costs nothing, and lets the kernel skip experts with no routes (16 of 32 with this router at 16K): ~−0.75 ms. The judge's router has more distinct experts, so less there. (b) SiLU/gather launch `cap = 8T` rows of programs but only R ≈ 1.5T rows are valid; ~80% of programs do masked no-op work. An early return should bring SiLU toward its traffic floor (~0.22 ms for 735 MB). Expected first turn ≈1.45x (from 1.37x).
- Setting: `_dequant_kernel(..., off_ptr, SKIP=True)` returns for experts with `off[e] == off[e+1]`; DG dequant moved after `_route_prep_triton`, side stream removed; `_gather_kernel`/`_silu_kernel` return when `pid * BR >= R`. `bench.py muse_prefill_layer --tests --scored`.
- Result: 5/5 tests pass. First turn: full ctx 0 `10750.4` vs `16688.6 µs` (1.550x), sliding 32K `10838.6` vs `17276.1` (1.598x), full 32K `14891.0` vs `20211.2` (1.354x), full 64K `18688.4` vs `23803.8` (1.276x), i.e. ~1.2–1.3 ms saved per 16K layer. Turn 1 / turn 4 unchanged (`1.115x` / `1.084x`). Loads: first turn `1.522x` (H11 `1.370x`); geomean `1.2251x`.
- Analysis: larger than predicted, since both levers paid. This router leaves half the local experts idle at 16K; the judge's router seed targets a given distinct-expert count, so the dequant saving on the judge may be smaller. Skipping unrouted experts is what Marlin does implicitly (it only reads weights of experts that have blocks); nothing is cached. Keep.

## E03 — H12's layer on the judge (CUDA W4A16 at ≤8K tokens, DG with routed-only dequant at 16K)

- Date: 2026-10-23 PT
- Code: H12's `submission.py` (snapshot `dev/versions/e03_submission.py`), with the v1 Triton bank no longer built. `MOE_ROUTE = {0: CUDA (6,2,8w), 1: CUDA (6,2,8w), 2: DG}`; CuPy/NVRTC compile + lossless repacks in `prepare()`; Marlin fallback if CuPy is unavailable.
- Hypothesis: H12 measured 1.225x on the H100 (turn 1 1.115x, turn 4 1.084x, first turn 1.522x). On the H200, the CUDA kernels are latency/occupancy-bound (H10 ncu), so their gain should hold. DG's dequant is bandwidth-bound and gets ~1.4x faster; Marlin's share of SGLang's layer is similar. Expect ≈1.2x, with the first-turn gain depending on how many local experts the judge's router seed leaves idle.
- Setting: `okc check submission.py --json`. Job `b8ddb838d9334261`.
- Result: passed 5/5 tests with no flags. Overall speedup **`1.2258×`** (95% CI `1.2074–1.2442×`), score `316043.2 µs`. Per shape (ours vs same-run SGLang): turn 1 sliding `982.69` vs `1097.74 µs` (`1.117×`), full `1313.38` vs `1435.42` (`1.093×`); turn 4 sliding `3187.40` vs `3480.77` (`1.092×`), full `4658.48` vs `4942.38` (`1.061×`); first turn full ctx 0 `11298.67` vs `17647.73` (`1.562×`), sliding ctx 32K `10958.39` vs `17483.30` (`1.595×`), full ctx 32K `14987.30` vs `21044.78` (`1.404×`), full ctx 64K `18689.68` vs `24634.35` (`1.318×`). Loads: turn 1 `1.109×`, turn 4 `1.082×`, first turn `1.535×`.
- Analysis: E03 improves the geomean by `7.2%` over E02 and reproduces H12's H100 `1.2251×` almost exactly. CUDA closes the turn-1 gap; routed-only dequant and early exits lift first turn from `1.414×` to `1.535×`. The profile shows the intended cost movement: turn-1 CUDA GEMMs are about `0.44 + 0.23 ms`; at 16K, routed-only dequant drops to roughly `0.50–0.70 ms`, SiLU to `0.20–0.23 ms`, and gather to `0.11–0.12 ms`. Keep; E04 tests the per-expert hybrid on top.

## H13 — Per-expert hybrid: DG for experts with ≥τ routes, CUDA for the rest (H100)

- Date: 2026-10-23 PT
- Hypothesis: real routing is very skewed (H10: at 3012 tokens the top 3 experts carry 78% of the local routes). The CUDA kernel re-streams a big expert's weights once per 48-token chunk, while DG's grouped GEMM runs it at ~670 TFLOP/s after a ~50 µs per-expert dequant; DG wastes a full dequant on experts with a handful of tokens. A split by route count should beat both. Upper-bound estimate (`dev/probe_hybrid.py`: DG on the big experts' routes only + CUDA on the rest, timed separately): 3012 `1285 µs` (τ = 256) vs CUDA `1573`; 16K `4518` vs DG `5011`; 753 no gain.
- Setting: `_experts_hybrid`: Triton route prep → `_hybrid_split_kernel` (one program per expert: segment to the CUDA per-expert list if count < τ, else to a compacted DG order; writes DG offsets) → DG half (routed-only dequant, gather, grouped GEMM, SiLU, grouped GEMM) and CUDA half (GEMM1, GEMM2), both always launched (empty halves exit early) → `_hybrid_finalize_kernel` picks each slot's source by its expert's count. Dequant programs widened to 128 rows (8x fewer programs) after the first measurement showed ~110 µs of idle-launch overhead. `dev/probe_cu.py` on real routing, τ ∈ {128, 256, 512}, plus no-big / all-big edge cases.
- Result: correct everywhere, including the edge cases (err `2.96e-3` with no big expert, `4.96e-3` with all big; grouped GEMM with all-zero offsets works). Whole expert path (µs), with 128-row dequant programs: 753 tokens: CUDA `556`, hybrid τ = 512 `612` (no big expert), τ = 256 `644`; 3012: CUDA `1641`, DG `2093`, hybrid τ = 256 `1421`, τ = 512 `1322`; 16K: DG `5041`, hybrid τ = 256 `4514`, τ = 512 `4535` (τ = 128 `4488` before the dequant change).
- Analysis: the hybrid wins at 3012 (−19% vs CUDA) and 16K (−10% vs DG). At 753 its fixed cost (~55 µs of empty DG launches) loses to CUDA alone. Routes: bucket 0 CUDA, bucket 1 hybrid τ = 512, bucket 2 hybrid τ = 256.

## H14 — Whole layer with the hybrid at 3012 and 16K (H100)

- Date: 2026-10-23 PT
- Hypothesis: from H13, turn 4 saves ~0.3 ms per sliding layer (≈1.18x, from 1.084x) and first turn ~0.5 ms per 16K layer (≈1.58x, from 1.522x): geomean ≈1.27x.
- Setting: `MOE_ROUTE = {0: CUDA (6,2,8w), 1: hybrid τ = 512, 2: hybrid τ = 256}`; `bench.py muse_prefill_layer --tests --scored`.
- Result: 5/5 tests pass. Turn 1 unchanged (`1.113x`). Turn 4 sliding `2397.8` vs `3002.9 µs` (1.252x), full `3978.4` vs `4657.9` (1.170x), load `1.223x` (H12 `1.084x`). First turn `1.563x / 1.633x / 1.400x / 1.310x`, load `1.566x` (H12 `1.522x`). Geomean `1.2865x` (H12 `1.2251x`).
- Analysis: turn 4 gained more than predicted (−340 µs per sliding layer), first turn slightly less. Keep. The H200 confirmation is pending behind E02/E03.

## H15 — What limits the CUDA kernel at 753 tokens? (ncu stall reasons, H100)

- Date: 2026-10-23 PT
- Hypothesis: H10's ncu showed 8 warps/SM, 0.47 issued/scheduler, DRAM 25%. If the stalls are memory (long scoreboard), deeper prefetch helps. If they are math-pipe throttle, the kernel is bound by legacy `mma.sync` + dequant ALU throughput, and only a different MMA path (wgmma) helps.
- Setting: `ncu` on `gb1_n6_r2_w8` (GEMM1) at 753 tokens, real routing (`dev/one_cu.py`), `smsp__average_warp_latency_issue_stalled_*`.
- Result: stall ratios (inst/warp, relative): selected `129k`, math pipe throttle `126k`, dispatch `48k`, not selected `46k`, short scoreboard `40k`, long scoreboard `22k`, barrier `10k`, MIO / LG throttle < `1k`. GEMM1 does 76.8 GFLOP of real work in ~371 µs (~207 TFLOP/s) while reading ~267 MB of unique weights.
- Analysis: memory is not the limit; the math pipes are (tensor pipe via `mma.sync`, plus the dequant ALU work in the same warps). Further gains at 753 tokens need wgmma (Hopper's asynchronous MMA with the dequantized A in registers) or less dequant work per MMA. That is a larger kernel project than this session allows. Turn 1 stays on this kernel.

## E04 — H14's layer on the judge (CUDA at 753, hybrid τ 512 at 3012, hybrid τ 256 at 16K)

- Date: 2026-10-23 PT
- Code: H14's `submission.py` (snapshot `dev/versions/e04_submission.py`).
- Hypothesis: H14 measured 1.287x on the H100 (turn 1 1.113x, turn 4 1.223x, first turn 1.566x). On the H200 expect ≈1.25–1.3x (bandwidth-bound pieces of both sides speed up; our MoE pieces are mostly compute-bound, as is Marlin at these sizes).
- Setting: `okc check submission.py --json`. Job `cbedc208da8849ff`. `submission.py` was restored to exactly this snapshot at the pause.
- Result: passed 5/5 tests with no flags. Overall speedup **`1.2948×`** (95% CI `1.2754–1.3142×`), score `299195.6 µs`. Per shape (ours vs same-run SGLang): turn 1 sliding `960.71` vs `1075.84 µs` (`1.120×`), full `1345.14` vs `1422.16` (`1.057×`); turn 4 sliding `2562.98` vs `3364.51` (`1.313×`), full `4167.47` vs `4930.64` (`1.183×`); first turn full ctx 0 `11023.73` vs `17484.22` (`1.586×`), sliding ctx 32K `10469.78` vs `16948.42` (`1.619×`), full ctx 32K `14639.58` vs `21154.64` (`1.445×`), full ctx 64K `18258.42` vs `24553.41` (`1.345×`). Loads: turn 1 `1.099×`, turn 4 `1.266×`, first turn `1.560×`.
- Analysis: `+5.6%` geomean over E03, driven by the hybrid: turn-4 sliding time falls `19.6%` (`3187.40 → 2562.98 µs`) and full falls `10.5%` (`4658.48 → 4167.47`); first turn gains another `1.6%` at the load level. Turn 1 is effectively unchanged/slightly noisier because it uses the same CUDA path. The H200 `1.2948×` slightly exceeds H14's H100 `1.2865×` (`+0.6%`), so the hybrid transfers cleanly. The profile matches the design: at turn 4, CUDA handles small experts (`~0.54 + 0.29 ms`) while grouped GEMM handles big experts (`~0.52 ms` total) after only ~`0.12 ms` dequant. E04 is the exact current submission, judge best, and score-ready candidate.

## H16 — Separate CUDA specs for GEMM1 and GEMM2? (H100)

- Date: 2026-10-23 PT
- Hypothesis: GEMM2 has half GEMM1's tiles (256 vs 512 16-row tiles), so at small T it may prefer smaller items (R = 1, more CTAs) than GEMM1. If so, a per-GEMM spec gains a few %. If (6,2,8w) wins both, the kernel's configuration space is exhausted (H15: math-pipe bound).
- Setting: `dev/sweep_cu.py 753,3012`: all 36 pairs of 6 specs on real routing (3012: the hybrid's CUDA half, experts below τ = 512).
- Result: best pair (6,2,8w)/(6,2,8w) at both sizes: 753 `551 µs` (next `559`, `560`), 3012 `689 µs` (next `726`). Diagonal: (4,2,8w) `579 / 794`, (4,2,4w,2/SM) `610 / 816`, (4,1,8w,2/SM) `614 / 824`, (8,1,16w) `686 / 814`, (6,1,8w) `706 / 886`.
- Analysis: no gain from per-GEMM specs; configuration is exhausted, consistent with H15. Keep (6,2,8w) for both.

## H17 — wgmma with the A operand in registers, B from swizzled shared memory (H100, standalone)

- Date: 2026-10-23 PT
- Hypothesis: H15 puts the CUDA kernel's limit on legacy `mma.sync` + dequant in the same warps. Hopper's `wgmma.mma_async` (about 2x the tensor throughput, asynchronous, so the next step's dequant can overlap) accepts A from registers. If its per-warp A layout is `mma.m16n8k16`'s, the existing dequant code can feed it directly. B (the token tile) must sit in shared memory in a layout a descriptor can describe.
- Setting: `dev/wgmma_t1.py` (CuPy NVRTC, `-arch=sm_90a`): one warpgroup, `wgmma.m64n64k16.f32.bf16.bf16` with A = 4 registers per thread in the m16n8k16 A-fragment layout (warp w: rows 16w..16w+15), B = x tile K-major in shared memory with the 128-byte swizzle (16-byte chunk c of row r at chunk c ^ (r & 7); descriptor: start >> 4, LBO 1, SBO 1024 B, swizzle mode 1, start advanced 32 B per k16 step), D read in the m16n8 C-fragment layout. Compared with `torch` on a 64x256 · 256x64 BF16 product.
- Result: relative error `2.4e-7`, 70 registers, first try.
- Analysis: the register and descriptor conventions are confirmed, so a wgmma version of the CUDA expert GEMM is feasible with the existing dequant.

## H18 — wgmma expert GEMM (family W): drafted, not run (paused)

- Date: 2026-10-23 PT
- Hypothesis: replacing `mma.sync` with H17's wgmma in the CUDA family-B kernel should roughly double tensor throughput and overlap dequant with MMA, cutting the CUDA expert time at 753 tokens (551 µs) and the hybrid's CUDA half at 3012 (689 µs) by up to ~2x. Design: NVFP4 codes repacked so each k16 step is one NVFP4 block in natural K order (token tile staged with plain 16-byte `cp.async` into the swizzled layout); A double-buffered across k steps with `wgmma.wait_group 1`; R M-blocks of 64 rows per warpgroup; same SiLU / sum-of-squares epilogues.
- Setting: kernel source drafted in `dev/versions/h18_wgmma_draft_submission.py` (template `gemm_w<MODE, TM, R, STAGES>`, TM ∈ {32, 48, 64, 96}). Still missing before a first run: the natural-K-order packing of codes and scales, `-arch=sm_90a` in the module options, and the launch wrapper. Not compiled or run.
- Result: none. Paused at the user's request before the first run. `submission.py` was restored to the E04 snapshot (H14 code), which does not contain the draft.

## H19 — Exact E04/current revalidation on the H100

- Date: 2026-10-24 PT
- Hypothesis: current `submission.py` is byte-identical to `dev/versions/e04_submission.py`, so a fresh full H100 mini-judge should reproduce H14's `1.2865×` within ordinary run-to-run variation and pass all tests. Success means 5/5 tests and scored geomean within 2% of H14 (at least `1.261×`), with the three load-level speedups retaining the same ranking.
- Setting: `SSH_AUTH_SOCK=/tmp/okc-agent-codex.sock OKC_WS=prefill-codex tools/h100/run.sh python tools/h100/bench.py muse_prefill_layer --tests --scored`; H100 mini-judge, cold-L2 paired timing, current submission (SHA256 equal to E04 before the run).
- Result: passed 5/5 tests; the update and attention-input errors stayed within every case's bound. H100 geomean **`1.2856×`**, reproducing H14's `1.2865×`. Per shape (ours vs same-run SGLang): turn 1 sliding `869.97` vs `985.74 µs` (`1.132×`), full `1361.74` vs `1469.52` (`1.079×`); turn 4 sliding `2386.62` vs `2984.32` (`1.250×`), full `3952.59` vs `4614.50` (`1.166×`); first turn full ctx 0 `10713.79` vs `16739.47` (`1.562×`), sliding ctx 32K `10602.35` vs `17371.34` (`1.633×`), full ctx 32K `14431.46` vs `20203.58` (`1.399×`), full ctx 64K `18112.77` vs `23804.48` (`1.315×`). Loads: turn 1 `1.114×`, turn 4 `1.220×`, first turn `1.563×`.
- Analysis: the geomean differs from H14 by only `-0.07%`, well inside noise, and the load ordering and per-shape behavior are unchanged. The current/E04 hybrid candidate is therefore stable on H100 as well as judge-confirmed at H200 `1.2948×`; it remains the score-ready submission. With the candidate frozen, the next development experiment is the standalone natural-K NVFP4 WGMMA correctness/performance gate, not an in-layer integration.

## H20 — Standalone natural-K NVFP4 WGMMA correctness gate (fixed MODE1/TM64/R1/STAGES2)

- Date: 2026-10-24 PT
- Hypothesis: H17 already established the Hopper register-A fragment and 128-byte-swizzled B descriptor. If each K16 step's eight E2M1 codes per thread and its two row scales are packed in natural K order, the fixed family-W shape (`MODE=1, TM=64, R=1, STAGES=2`) should match an FP32/BF16 reference and a same-input `mma.sync.m16n8k16` kernel at relative L2 ≤ `3e-3`, compile with `-arch=sm_90a`, and use zero local memory. This isolates packing, scale rebiasing, descriptor addressing and accumulator layout before any route/epilogue or full-layer integration.
- Setting: add tracked `dev/wgmma_nvfp4_smoke.py`. It generates one synthetic 64x4096 NVFP4 GEMM1 weight tile with varied positive-normal E4M3 block scales, packs codes as `[k16, 128 threads]` in the WGMMA register-A layout and scales as natural `[64 rows, 256 k16 blocks]`, then runs fixed WGMMA and matched four-warp `mma.sync` kernels against a dequantized Torch reference. Command: `SSH_AUTH_SOCK=/tmp/okc-agent-codex.sock OKC_WS=wgmma-codex tools/h100/run.sh --lock python muse_prefill_layer/dev/wgmma_nvfp4_smoke.py --phase correctness`. Success requires both kernels at relative L2 ≤ `3e-3`, WGMMA-vs-MMA relative L2 ≤ `1e-5`, and `local_size_bytes == 0` for both kernels.
- Result: passed on the first GPU run. WGMMA and matched `mma.sync` each have relative L2 error **`3.687e-7`** versus the dequantized Torch reference, and are bit-identical to each other at the output (`0.000e+00` pair error). Kernel attributes: WGMMA `72` registers, `0` local bytes; `mma.sync` `96` registers, `0` local bytes; both opt into `131072` bytes of dynamic shared memory. NVRTC compiled the WGMMA kernel successfully with `-arch=sm_90a`.
- Analysis: the natural-K mapping is correct: for every k16, each thread's packed word decodes rows `(g, g+8)` at K positions `(2t, 2t+1, 2t+8, 2t+9)`, and raw `[row, k16]` E4M3 scale bytes rebias correctly. The shared-memory swizzle/descriptor and WGMMA accumulator-to-output mapping are also confirmed. WGMMA unexpectedly uses 24 fewer registers than the matched MMA kernel and neither spills, so register pressure does not block the fixed shape. Keep the standalone gate; next measure a representative 753-token amount of work with cold-L2 paired timing before considering route/epilogue integration.

## H21 — Standalone WGMMA vs matched MMA timing at representative 753-token work

- Date: 2026-10-24 PT
- Hypothesis: H15 found the real 753-token CUDA GEMM1 math-pipe-bound at ~`207 TFLOP/s`, and H20 shows the fixed WGMMA kernel is correct with fewer registers and no spills. For the same natural-K weights, scale decode, two-stage 128-byte-swizzled X staging, four warps and output stores, asynchronous `wgmma.m64n64k16` should be at least `10%` faster than `mma.sync.m16n8k16` over ~`77 GFLOP`, matching the real route's work size.
- Setting: `wgmma_nvfp4_smoke.py --phase timing` with `512` unique 64x4096 weight tiles (~72 MB including natural scales, larger than H100 L2), `18` X chunks, and `2304` CTA items (`2304 * 2 * 64 * 64 * 4096 = 77.3 GFLOP`). Nine alternating paired samples; a 512 MB write flush precedes each measured kernel and CUDA events exclude the flush. Command: `SSH_AUTH_SOCK=/tmp/okc-agent-codex.sock OKC_WS=wgmma-codex tools/h100/run.sh --lock python muse_prefill_layer/dev/wgmma_nvfp4_smoke.py --phase timing`. Success requires WGMMA/MMA output relative L2 ≤ `1e-5`, zero local bytes, and median speedup ≥ `1.10×`.
- Result: passed. Over nine alternating cold-L2 samples, WGMMA median `873.66 µs` (range `872.38–875.78`) versus matched MMA median `1109.06 µs` (range `1108.42–1110.08`): **`1.2694×` speedup**. Outputs are bit-identical (`0.000e+00` relative L2). WGMMA remains `72` registers and `0` local bytes; MMA `96` registers and `0` local bytes.
- Analysis: the fixed WGMMA shape clears the `1.10×` gate by a wide and low-noise margin (`+26.9%`) while preserving exact agreement with the matched kernel. This confirms a real tensor/dequant scheduling advantage rather than a packing or spill artifact. Absolute throughput is only ~`88.5 TFLOP/s` because this deliberately matched standalone shape uses four warps, 128 KiB shared memory and full output stores; it must not be projected directly onto H15's optimized real-routing `207 TFLOP/s` GEMM1. Stop before full-layer integration as planned. The next experiment should wire only this fixed MODE1 kernel and natural W13 pack into the real-routing GEMM harness and demand ≥`10%` over `gb1_n6_r2_w8`; MODE2 and other shapes wait for that result.
