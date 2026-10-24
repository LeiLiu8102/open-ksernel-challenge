# `muse_attention_decode` experiment log

Each experiment changes one implementation choice where practical. The official H200 `okc check` is the source of correctness and performance results. A check does not enter the leaderboard. Times are per attention call (one shape) unless labelled as a load total; a load total weights the sliding shape by 46 and the full shape by 16. Only 5 checks are budgeted for this agent, so there is no separate B00 run: every check reports same-run SGLang times per shape, and the import-time dev harness also times SGLang's path (and FA3 alone) on synthetic scored shapes.

## Backlog (next steps; keep current)

State at the 2026-10-24 pause: judge best check `1.2397×` (E02); E03 check and S01 scored run queued; `submission.py` = `dev/h08.py` (H100 `1.628×`, 16/16 tests), not yet judge-checked; not on the board. Compiled from the agent's pause report. Priorities: P1 = do next, P2 = next major lever, P3 = opportunistic. When an item is done or refuted, mark it with the experiment that settled it.

Open:
- **A1 (P1): get on the board.** Fill E03/S01 when they finish. Verify `submission.py` (H08 state) with `bench.py --tests --scored`, then submit it if it beats the best judge result.
- **A2 (P1): verify-full, cheap test.** Split verify's 64 query rows over two 32-row programs, so Triton takes the per-warp `mma.sync` path instead of a wgmma path whose softmax step dominates. Designed, not started at the pause.
  - Why: verify full is the weakest shape, `1.16–1.17×`. H100: verify 16 full `189` vs SGLang `222 µs` (floor ~112), verify 32 full `365` vs `424` (floor ~221). It is bound by Triton's softmax arithmetic (H06 probe: +110 µs).
- **A3 (P2): verify-full CUDA kernel** (CuPy NVRTC, as in moe/bf16). Each warp owns 16 query rows and does its own softmax; cache tiles are converted once in shared memory. Agent estimate: verify full `-35%` → geomean `~+11%` (H100 `≈1.63 → ≈1.8×`).
- **A4 (P3): sliding shapes** (`8–32 µs` vs `0.2–5 µs` of bytes). They are latency-bound: about a `3 µs` floor of dependent loads, plus `~2 µs` for any cross-program merge (H05). The straight-line sliding kernel (H06) took decode 1 sliding `11.0 → 8.3 µs`. Remaining levers: fewer dependent loads per step; avoid a merge when one program suffices.
- **A5 (P3): decode full.** `123 / 238 µs` at B=16/32 vs gather ceilings `~112 / 221 µs` (H100); little headroom left. 2-warp programs with deeper load pipelines already gave `-8%` (H08).

Tried and rejected:
- FP8 query path: 6–9% error for at most 7% speed (E02).
- Merges by spinning programs: up to 30% cost; every split must take part in the merge (H03/H04).
- The H07 restructuring of batched sliding shapes: no gain, reverted.
- Page-size-1 gathers are not the limit: random 128-byte cache-row reads reach 2.6–2.8 TB/s on the H100 (H01).

## E01 — One fused Triton kernel for the whole step (split-KV, in-kernel combine)

- Date: 2026-10-23 PT
- Code: `submission.py` with `_gated_attn_kernel`: grid (splits, kv head, request). Per program: q RMSNorm (+interleaved RoPE with explicit 2π range reduction), all logit scales folded into an FP16 q; split 0 also norms/ropes the new keys, stores new k/v as E4M3 to `cache_loc`, and attends them from registers (causal in the block); the rest is an online softmax over its share of the cached keys (page-table gathers, E4M3→FP16, `tl.dot` FP16 with FP32 accumulate). Partial (O, m, l) go to an FP32 workspace; the last program per (request, kv head) (atomic counter, as in muse_bf16_proj) merges them and applies RMSNorm × sigmoid(gate), storing BF16. Dev harness at import: 12 self-check cases vs a PyTorch spec (incl. page 64, kv_scale 1/64, dp heads, window edges via ctx 2047, 100K ctx); on any failure the module falls back to SGLang's path so the run still yields timings. Then a sweep of split counts and (BLOCK_N, warps, stages) per scored shape, with CUDA-graph replays and a 512 MB L2 flush, alongside SGLang's whole path and FA3 alone; the best plan per shape is used.
- Hypothesis: SGLang runs ~7 kernels per step (QK norm, two FP8 casts, store_cache, q cast, FA3, norm-gate), each costing a few µs at cold L2, which should dominate the sliding shapes (weight 46, floor ≤ 3.7 µs). One launch should cut sliding shapes several-fold; full-attention decode shapes are bandwidth-bound and the custom kernel should be near FA3 or better with page-size-1 gathers. Verify full shapes at B=16/32 are partly compute-bound (exp + MMA) and may lose to FA3.
- Setting: `okc check submission.py --json`; official NVIDIA H200, CUDA graph replay, cold L2, paired comparison with SGLang. Check job `1bb8e15172504c51`.
- Result: 16/16 tests passed; all 12 self-checks passed (rel L2 4–6e-3, new k/v entries bit-exact). Overall speedup `1.2143×` (95% interval `1.1961–1.2325×`); score `3101.58 µs` vs SGLang's `3766.3 µs`. Per shape, ours vs same-run SGLang (µs): decode 1 sliding 9.99 vs 20.80 (2.08×), full 23.49 vs 31.04 (1.32×); decode 16 sliding 14.74 vs 26.90 (1.83×), full 147.0 vs 199.7 (1.36×); decode 32 sliding 18.98 vs 31.31 (1.65×), full 288.4 vs 383.2 (1.33×); verify 1 sliding 19.34 vs 22.70 (1.17×), full 43.61 vs 35.58 (0.82×); verify 16 sliding 23.06 vs 28.78 (1.25×), full 227.1 vs 204.8 (0.90×); verify 32 sliding 31.90 vs 34.08 (1.07×), full 439.8 vs 388.8 (0.88×). Load speedups: decode 1.74 / 1.46 / 1.38, verify 1.02 / 0.98 / 0.92. Harness (synthetic, +~5 µs offset): SGLang's FA3 call alone is 65–97% of its path (e.g. 386 of 399 µs at decode 32 full); best plans were many splits (decode 1 full: 128 splits/head; B=32 full: 6), BLOCK_N 128 for decode, 8 warps for verify (4 warps was ~2× slower on verify sliding, likely spills). Harness took 87 s.
- Analysis: the single launch roughly halves sliding decode, but the full layers are far from the floor: decode 32 full moves 606 MB in 288 µs (2.1 TB/s, 44% of 4.8 TB/s); SGLang's FA3 is even worse (1.6 TB/s) with page size 1. Each program reads one kv head's 64-byte half of each 128-byte token row, so DRAM sees random 64-byte reads. Verify loses because the merge is serial: the last program reads S × 64 rows × 256 B (1 MB at verify 1 full, S=64) alone. Keep (first >1× result). Next: both kv heads per program (128-byte rows), merge spread over several programs, and an FP8 QK dot.

## E02 — Both kv heads per program, parallel merge, optional FP8 QK dot

- Date: 2026-10-23 PT
- Code: `submission.py` adds `_attn2_kernel` (v2): grid (splits, kv-head pairs, requests); each program loads both 64-byte halves of every 128-byte cache row (K and V) back to back and keeps two online-softmax states. The merge is spread over the last `N_MERGE` splits of each pair: every split stores its partial and does a release `atomic_add`; each merger spins (acquire) until all splits of its pair have arrived (they are lower-numbered, so already dispatched), merges its `RG` of the `2·L·8` rows (~64 KB of partials each by default), applies RMSNorm × sigmoid(gate); a second counter lets the last merger reset both. `QK_FP8` option: the normalized query rounded to E4M3 as FA3 does, K used as E4M3 directly in the QK dot (no K conversion), scales applied to the logits. Dev harness: 12 self-checks with v2 defaults (FP16 QK) + 5 with FP8 QK, each against the judge's own bound (2.5 × FP8-query reference error + 1.5%, using a PyTorch spec); if FP16 v2 fails the module uses E01's v1 plans. Sweep per scored shape: SGLang path, v1 at its E01 plan, v2 split counts, then FP8 QK / warps / stages / BLOCK_N / merge-width variants; the fastest choice that passes validation on that shape's synthetic data (soft keys) is used. Harness budget 330 s (E01 run took 380 s of the 900 s limit with an 87 s harness).
- Hypothesis: (1) reading whole 128-byte rows turns DRAM traffic from random 64-byte into random 128-byte requests and should lift full-attention decode from 2.1 TB/s toward 3+ TB/s (decode 16/32 full −20–30%); (2) the parallel merge removes the serial 0.25–1 MB read that made verify 1 full (43.6 µs) and verify sliding slow; (3) FP8 QK halves the QK MMA and drops half the E4M3→FP16 conversions, which should help the compute-heavier verify full shapes. Expect overall ≥1.4×.
- Setting: `okc check submission.py --json`; official NVIDIA H200, CUDA graph replay, cold L2, paired comparison with SGLang. Compare per-shape times with E01 (`1bb8e15172504c51`). Check job `a9c945269b974c47`.
- Result: 16/16 tests passed. Overall speedup `1.2397×` (95% interval `1.2211–1.2583×`); score `3038.09 µs`. Per shape ours vs same-run SGLang (µs): decode 1 sliding 10.23 vs 20.54, full 21.79 vs 31.42 (1.44×); decode 16 sliding 14.32 vs 26.69, full 146.1 vs 200.8; decode 32 sliding 18.76 vs 31.20, full 282.3 vs 384.9; verify 1 sliding 20.73 vs 22.74, full 34.02 vs 36.26 (1.07×, was 0.82×); verify 16 sliding 23.05 vs 29.23, full 226.7 vs 205.0; verify 32 sliding 31.88 vs 34.50, full 440.0 vs 388.4. The harness chose v2 only for decode full (B=1: 256 splits; B=16/32: 16 splits) and verify 1 (sliding 64 splits × 32 keys, full 128 splits); v1 (E01 plans) stayed faster everywhere else. Self-check: FP16 v2 passed all 12 cases; FP8 QK gave 6–9% error (≈ the reference's own FP8-query error, inside the judge's 0.15 bound but outside my 0.5×bound margin), so FP8 variants were not benchmarked.
- Analysis: hypothesis (1) is false: reading whole 128-byte rows in one program did not raise full-attention bandwidth (decode 32 full 286 vs 294 µs in the harness, 282 vs 288 µs on the judge), so the 2.1 TB/s ceiling is not the 64-byte half-row access. Hypothesis (2) holds: spreading the merge fixed verify 1 full (43.6 → 34.0 µs). v2 is slower than v1 on verify 16/32 (two 64-row states per program: 2× registers, 8 warps needed; 960 µs at verify 32 full with 8 warps vs 447 µs v1). +2% overall, inside the noise of the interval overlap with E01; keep the per-shape choice. Next: find the real ceiling of page-size-1 gathers on the H100 (now available) and tune there.

## H01 — Ceiling of page-size-1 FP8 row gathers in Triton (H100)

- Date: 2026-10-23 PT
- Hypothesis: E02 showed full-attention decode stuck at ~2.1 TB/s (H200) whether a program read half rows (64 B, one kv head) or whole rows (128 B, both heads). If random 128-byte gathers through a page table can run near peak, the limit is the attention kernel's per-iteration work, not memory; if they cannot, the page-size-1 layout itself bounds the full layers.
- Setting: `tools/h100/run.sh flock /tmp/okc_gpu.lock python muse_attention_decode/gather_probe.py quick` (H100 SXM, 3.35 TB/s peak). B=32 requests × 80,000 tokens, K and V caches [rows, 128 B]; per program: load page-table entries, gather K and V rows, either sum them (no MMA) or run a [16, row] × [row, BN] dot and a [16, BN] × [BN, row] dot (the decode attention shape without softmax). Random vs identity page table; whole rows (128 B) vs one head's half (64 B); BLOCK_N 64/128/256, 4 warps, 2–4 stages, 6/12 programs per request. Cold L2, CUDA-graph replay, minus 4 µs.
- Result: random page table, whole rows: `2.63 TB/s` (sum) / `2.80 TB/s` (with the two dots), i.e. 79–84% of peak; identity (contiguous) rows `2.89 / 3.00 TB/s`. Half rows (64 B per token): `1.78 / 1.95 TB/s` random, `2.33 / 2.70` contiguous. Stages barely matter (≤1%); BLOCK_N 128 (sum) or 64 (dots) with 12 programs per request is best.
- Analysis: random 128-byte gathers cost only ~7–10% vs contiguous reads, so page size 1 is not the problem; 64-byte half rows lose ~30% of bandwidth. The decode-shaped dots without softmax reach 2.8 TB/s, while E02's kernel ran ~2.1 TB/s-equivalent (2.07 TB/s on the H100 for decode 32 full), so ~25% is lost to the attention kernel's own work: two separate [16 × 64] dot pairs and two softmaxes per block, half of whose rows are padding. Next: one [16 × 128] block-diagonal query tile per head pair (all 16 rows real, one softmax) for decode.

## H02 — Block-diagonal query tile over both kv heads (v3 kernel, untuned defaults, H100)

- Date: 2026-10-23 PT
- Hypothesis: from H01, a decode program that puts both heads' 8 query rows into one [16, 128] tile (each row zero outside its head's 64 columns) does one QK dot, one softmax and one PV dot per block over whole 128-byte rows, which should move decode full toward the 2.8 TB/s of the probe (from 2.07 TB/s).
- Setting: `submission.py` rewritten as a single kernel `_attn_kernel` with `HPC` (kv heads per program, 1 or 2) and the block-diagonal tile; parallel merge and FP8-QK option carried over from E02. Defaults: HPC 2 for decode, 1 for verify. `tools/h100/run.sh python tools/h100/bench.py muse_attention_decode --tests --scored`.
- Result: 16/16 tests pass (rel L2 2.3e-3–6.8e-3). Decode full, ours vs SGLang (µs): B=1 21.2 vs 34.1, B=16 135.8 vs 218.6, B=32 261.8 vs 419.5 (2.32 TB/s, was 292.7 µs / 2.07 TB/s with E02's code on the same box). Untuned shapes are poor: decode 16/32 sliding 30.3/48.1 vs SGLang 27.8/34.0; verify 16/32 full 282.7/553.3 vs 223.3/424.2. Geomean over loads 1.149× (H100).
- Analysis: the block-diagonal tile gives −11% on decode 32 full, as predicted in direction; still below the probe's 2.8 TB/s (remaining: softmax/mask work per block). The other shapes need tuning per shape (H03).

## H03 — Tune sliding decode shapes (H100)

- Date: 2026-10-23 PT
- Hypothesis: sliding decode is latency-bound (2048 keys per head); the best split count and tile size trade program count against merge cost, and HPC 1 (twice the programs) may win there despite half-row reads.
- Setting: `tools/h100/run.sh flock /tmp/okc_gpu.lock python muse_attention_decode/tune_h100.py --shapes dec1s,dec16s,dec32s --check`: phase 1 HPC {1,2} × splits {32..256 programs per GPU} × BLOCK_N {32,64,128}; phase 2 around the best: warps, stages, FP8 QK, merge width. The winner is checked with `check_implementation`.
- Result (µs, H100; SGLang 22.6 / 27.8 / 34.0 from H02): decode 1 sliding `11.0` with `(hpc 1, 64 splits, BN 32, 8 warps, 3 stages, fp16, 8 mergers)`; decode 16 `15.1` with `(1, 8, 128, 8, 3, fp16, 4)`; decode 32 `20.4` with `(1, 4, 128, 4, 3, fp16, auto)`. FP8 QK within ±1%. All checks ok.
- Analysis: HPC 1 wins all sliding shapes: more programs matter more than whole-row reads when only 2048 keys per head are read. Sliding times are 2–3× the time to read their bytes (≤17 MB), so they are latency chains, not bandwidth; next measure that floor.

## H04 — Tune full-attention and verify shapes (H100)

- Date: 2026-10-23 PT
- Hypothesis: same sweep as H03 for the other 8 shapes; question: is the remaining gap on full/verify shapes tuning or structure?
- Setting: `dev/tune_h100.py --shapes dec1f,dec16f,dec32f --check`, then `ver1s,ver16s,ver32s,ver1f`, then `ver16f,ver32f` (same two-phase grid as H03).
- Result (µs, H100; SGLang from H02): decode full B=1 `20.4` (HPC 1, 256 splits, BN 64), B=16 `136.2` (HPC 2, 16 splits, BN 128, 4 stages, 4 mergers), B=32 `260.4` (HPC 2, 8 splits, BN 128) — tuning moved these <1%. Verify: sliding B=1 `15.0` (64×32), B=16 `23.0` fp16 / `22.5` FP8, B=32 `32.9` / `30.7` FP8; full B=1 `27.6` (128 splits, BN 64, 128 mergers); B=16 `203.1` and B=32 `398.0` (HPC 1, 16/8 splits, BN 64, 4 warps) but only when every split is a merger: with the auto merge width (4) they take `289` / `601` µs. FP8 QK: ≤7% faster on verify sliding only, with 6.3–6.4% error vs 0.4% for FP16 (judge bound 0.15).
- Analysis: decode full is a structure question now (2.33 TB/s vs the 2.8 TB/s probe). Verify full B=16/32 suffer from spinning mergers: when the mergers of a group start before their sibling splits are resident they hold SM slots while polling; making every split a merger removes the long waits (−30%). Verify full at B=32 (398 µs) is 2.2× its 181 µs memory floor and 5× its 78 µs MMA floor: per-block softmax work (64 rows × BLOCK_N exps) dominates. FP8 QK is not worth its error. Estimated H100 geomean with these plans ≈1.47×.

## H05 — Latency floor of the sliding-window chain (H100)

- Date: 2026-10-23 PT
- Hypothesis: sliding decode (11.0 µs at B=1 on the H100) is a chain of dependent loads (seq_lens → page table → K/V) plus a cross-program merge. Measuring each prefix of that chain on the same program count bounds what a restructured kernel can reach and shows which piece to cut.
- Setting: `dev/latency_probe.py`: 2 heads × {16, 32, 64} programs; step 0 = launch + store, 1 = + seq_lens load, 2 = + page-table load, 3 = + K row gather; merge modes 0 none, 1 last arriver summing partials in a loop, 2 last arriver loading all partials in one 2D load, 3 the last 8 programs spin until all arrive, then each loads all partials.
- Result (µs, 32 splits × BN 64): launch-only `1.10`; full chain without merge `3.14`; with merge 1 `6.18`, merge 2 `5.12`, merge 3 `6.66`. 64 splits: chain `2.91`, merges `7.55 / 4.82 / 6.16`. 16 splits: `3.30`, `5.50 / 5.68 / 6.98`. A tiny kernel alone is `1.15–1.31`.
- Analysis: the dependent loads cost ~2 µs over launch and any cross-program merge ~2 µs more (one-shot last-arriver merge is cheapest; spinning costs ~1.5 µs extra). A restructured sliding kernel should land near 5–6 µs vs 11.0 µs now. Our kernel issues its loads in program order: q prep and (in split 0) the new-key loads come before the first page-table load, adding a DRAM latency or two to the critical path, and it uses the spin merge. Next (H06): a dedicated sliding kernel, one block per program in straight-line code with all independent loads issued first (seq → page table, q, gate, new k/v), and a one-shot last-arriver merge.

## H06 — Straight-line sliding kernel with one-shot merge; verify-shape bounds (H100)

- Date: 2026-10-23 PT
- Hypothesis: (a) from H05, a sliding kernel that issues seq_lens → page table → K/V first and q/gate/new-k/v loads alongside (one block per program, no loop), with a one-shot last-arriver merge, should cut sliding decode from 11.0 µs toward ~5–6 µs. (b) For verify full (64 query rows per head; 2.2× its memory floor), the bottleneck is the per-block softmax, not MUFU or the QK dot.
- Setting: (a) `_slide_kernel` (grid cdiv(2047, BLOCK_N) × Hkv × B), `dev/tune_h100.py --shapes dec1s,...,ver32s --check --choices slide:(BN, warps, 1)` for BN 32–256, 4/8 warps. (b) `dev/verify_probe.py`: B=16 verify-full gathers with growing loop bodies (loads, + converts, + QK dot, + PV dot, + online softmax); kernel variants `EXP16` (ex2.approx.f16x2) and `LAZY` (skip the rescale unless a row max grows by > 8) on ver16f/ver32f.
- Result: (a) decode 1 sliding `9.2 µs` (BN 128, 8 warps; was 11.0), decode 16 `12.6` (BN 256; was 15.1); decode 32 `21.3` (v3's 20.4 stays); verify sliding slower than v3 (`20.4 / 37.2 / 57.4` vs `15.0 / 23.0 / 32.9`: one program merges 64 rows × all splits). (b) probe, M=64, 4 warps: loads+converts `158 µs` (half rows: 2.07 TB/s), + both dots `173 µs`, + softmax `285 µs`; with M=16 softmax adds only 16 µs. Kernel: EXP16 `205.7` vs `203.0 µs` (no gain); LAZY with FP16 QK `305 µs` (worse: the branch breaks Triton's wgmma pipelining). `dev/kinfo.py`: verify uses wgmma, 128 regs, 0 spills, 24.8 KB smem.
- Analysis: (a) keep the sliding kernel for decode 1 and decode 16 (H100 bench: `8.30` and `12.00 µs`). The rest of the gap to ~5 µs is compute between the loads (converts, layout shuffles, merge). (b) verify full is ALU-bound in the softmax (64 rows × BLOCK_N elements per block: max, subtract, exp, sum, rescale, convert), not tensor-core or MUFU bound. Triton serializes wgmma → softmax → wgmma; FA3 overlaps them with ping-pong warpgroups. That would need a hand-written kernel; set aside for now.
- Bench with the combined PLANS (`bench.py --tests --scored`): 16/16 pass; geomean `1.5436×` on the H100 (decode 1 `2.259`, decode 16 `1.761`, decode 32 `1.624`, verify 1 `1.613`, verify 16 `1.187`, verify 32 `1.093`). For reference, E02's plans hardcoded measure `1.3555×` on the H100 (judge: 1.2397×).

## S01 — Scored submit of E02's code with its plans hardcoded

- Date: 2026-10-23 PT
- Code: `dev/versions/e02_hard.py` = E02's checked file with `DEV_HARNESS = False` and the 12 plans its on-GPU sweep chose written into `_STATE["plans"]` (no import-time work). H100: 16/16 tests, `1.3555×`.
- Hypothesis: holds a leaderboard rank at about E02's `1.24×` (the user asked for an early submit of judge-verified kernels).
- Setting: `okc submit` (scored). Job `9cf3b07c6b4f4bcb`.
- Result: pending.

## E03 — Judge check of v3 + sliding kernel with H100-tuned plans

- Date: 2026-10-23 PT
- Code: `submission.py`: `_attn_kernel` (HPC 1/2 block-diagonal tile, parallel spin merge, unmasked full blocks) and `_slide_kernel`; PLANS hardcoded from H03/H04/H06; FP16 QK everywhere; no import-time work.
- Hypothesis: the H100 gains over E02 (1.356× → 1.544×, +14%) carry to the H200, giving ~1.40× on the judge. Expect the biggest per-shape gains on decode 1 sliding (H100 −10%), decode full (−7–11%), verify 1 (−25–30%) and verify 16/32 full (−12%).
- Setting: `okc check submission.py --json`. Job `c1c6353aa3a249d5`.
- Result: pending.

## H07 — Why are batched sliding shapes 3× their byte time? (ncu, H100)

- Date: 2026-10-23 PT
- Hypothesis: decode 32 sliding (19.6–21 µs for 16.8 MB) is occupancy-limited: each program is a short dependent-load chain, and too few programs are resident to overlap the chains.
- Setting: `ncu --section SpeedOfLight,Occupancy,LaunchStats,WarpStateStats,SchedulerStats` via `dev/ncu_run.py` on dec32s for `slide:(256,8,1)` and `v3:(1,4,128,4,3,False,0)`; then a sweep of v3 with 8–16 splits; then a slide-kernel variant that moves the new-token work to an extra program (fewer live registers in the cached-key programs).
- Result: slide(256,8): 123 regs → 2 blocks/SM, 512 programs = 1.94 waves, DRAM 20% of peak, 4 warps/scheduler. v3(4 splits): 256 programs × 4 warps, 1.84 active warps/scheduler, 0.28 issued/cycle, top stall long-scoreboard. v3 with 8 splits × BLOCK_N 128: `18.6 µs` (from 20.4; 16 splits 22.4). Extra-program slide variant: decode 1 `8.7`, decode 16 `13.2` (was 12.6), decode 32 `21.5`, verify 1 `30.9` µs: no gain, reverted (kept as `dev/slide_extra_prog.py`).
- Analysis: confirmed latency/occupancy bound (low DRAM use, few eligible warps). Doubling resident programs helped a little (−9% at decode 32); register cuts by restructuring did not. Update decode 32 sliding to v3 `(1, 8, 128, 4, 3)`. Larger gains here need fewer serial steps per program, not tuning.

## H08 — Occupancy of the full-attention kernel: smaller tiles, more stages, fewer warps (H100)

- Date: 2026-10-23 PT
- Hypothesis: ncu on decode 16 full (`v3:(2,16,128,4,4)`) shows DRAM at 66.7% (2.24 TB/s), 202 registers/thread → 2 blocks (8 warps) per SM, 1.9 active warps per scheduler, top stall long-scoreboard: too few loads in flight. The [128 keys × 128] tiles converted to FP16 in registers cost 64 regs each. Smaller BLOCK_N with deeper cp.async pipelines (bytes in flight in shared memory instead of registers) and 2-warp programs should raise memory-level parallelism. Also checked (`dev/kinfo.py`): Triton lowers FP8×FP8 `tl.dot` with 16-row tiles to FP16 `mma.sync` after converting both operands, so FP8 QK cannot save conversions there.
- Setting: `dev/tune_h100.py --choices` on dec16f/dec32f: HPC 2, splits 8–48, BLOCK_N 32/64/128, 2/4 warps, 3–8 stages; then dec1f, ver16f/ver32f (stages 3–6, BLOCK_N 32/64) and the sliding shapes (2 warps). Then `bench.py --tests --scored` with the new plans.
- Result: decode 16 full `124.7 µs` with `(2, 32 splits, BN 32, 2 warps, 6 stages, 8 mergers)` (was 136.4); decode 32 full `240.1` with `(2, 16, 32, 2, 6, 4)` (was 261.7); decode 1 full `19.5` with `(2, 256, 32, 2, 6)` (was 20.4–21.0); verify 16 full `196.1` `(1, 16, 32, 4, 6, 16)`, verify 32 full `368.0` `(1, 16, 64, 4, 5, 16)`; sliding shapes unchanged. Bench: 16/16 pass; decode 16 full `123.1`, decode 32 full `238.3` (2.54 TB/s), verify 32 full `364.9`; loads 2.359 / 1.907 / 1.782 / 1.622 / 1.232 / 1.164; geomean **`1.6284×`** on the H100 (H06: 1.5436×).
- Analysis: confirmed: memory-level parallelism, not the gather, limited the decode-full kernel; 2-warp programs with 6-stage pipelines gave −8% on decode 16/32 full. Keep. Verify full remains the weakest (softmax-bound, H06). Saved as `dev/h08.py`.

## Status at pause (2026-10-23 PT)

- Judge: E03 check `c1c6353aa3a249d5` (code = `dev/versions/e03.py`, H06 plans) and S01 scored submit `9cf3b07c6b4f4bcb` (`dev/versions/e02_hard.py`) are still queued; results to be filled into E03/S01.
- `submission.py` now = `dev/h08.py` (E03's kernels + H07/H08 plans; H100 `1.6284×`, 16/16 tests). Not yet judge-checked.
- Not started: splitting verify's 64 query rows over 2 programs (M=32, mma.sync instead of wgmma) to cut the softmax cost.
