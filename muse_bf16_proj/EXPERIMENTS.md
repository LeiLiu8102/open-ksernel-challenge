# `muse_bf16_proj` experiment log

Each experiment changes one implementation choice. The official H200 `okc check` is the source of correctness and performance results. A check does not enter the leaderboard. Times below are per projection call unless labelled as a load total; load totals multiply each of the five projection times by 62.

## B00 — SGLang-equivalent starting point

- Date: 2026-10-22 PT
- Code: commit `f2d8d00` (`Establish SGLang baseline`)
- Hypothesis: matching SGLang's BF16 dispatch and router paths provides a valid performance reference before changing one shape at a time.
- Setting: `okc check submission.py --json`; official NVIDIA H200, CUDA graph replay, cold L2, paired comparison with SGLang. Check job `64b7081e3a9a4c81`.
- Result: 9/9 correctness tests passed. Overall speedup `1.0022348169652842×` (95% interval `0.9872012947–1.0172683392×`); normalized score `4820.0281 µs` versus SGLang's fixed `4830.8 µs`. `router, M=8`: ours `26.1761 µs`, same-run SGLang `26.0480 µs`. `verify 1` load total: ours `4718.1479 µs`, same-run SGLang `4672.3200 µs`.
- Analysis: performance is statistically indistinguishable from SGLang. The `router, M=8` case accounts for about 34.4% of the `verify 1` projection time and is the first target.

## E01 — Use router BF16 hi/lo path at `M=8`

- Date: 2026-10-22 PT
- Hypothesis: the current `M=8` FP32 router path pays for an activation cast and FP32 GEMMs. The existing BF16 hi/lo path with FP32 accumulation may be faster while meeting the router's precision tolerance.
- Setting: change `ROUTER_FP32_MAX_TOKENS` from `8` to `7`, affecting only `router, M=8` among scored shapes. Keep weights, other shapes, and the official check protocol from B00 unchanged. Compare against B00's `router, M=8`, `verify 1`, and overall score. The 9 correctness tests include `router, M=8` and `router, M=9` with outliers.
- Result: official check job `77e27a54b40a4b42` passed 9/9 correctness tests. Overall speedup `1.0311402248×` (95% interval `1.0156731215–1.0466073282×`); normalized score `4684.9108 µs`. `router, M=8`: ours `14.4219 µs`, same-run SGLang `26.1760 µs` (`1.8150×` faster). `verify 1` load total: ours `3957.6055 µs`, same-run SGLang `4700.0960 µs` (`1.1876×` faster).
- Analysis: the targeted router call fell by `11.7542 µs` (`44.9%`), accounting for most of the `verify 1` improvement. Overall speedup rose from B00's `1.0022×` to `1.0311×`; the normalized score fell by `135.12 µs` (`2.80%`). The 95% interval is entirely above `1×`, so this is a credible improvement rather than a likely timing fluctuation. Other load totals changed by under `1%` in this run; do not attribute those small differences to the one-shape code change. Keep this optimization. No leaderboard submission yet.

## E02 — Fused Triton swap-AB split-K kernel for `m <= 256`

- Date: 2026-10-23 PT
- Hypothesis: the E01 profile shows cuBLAS paying for a separate `splitKreduce_kernel` (1.5–2.0 µs) on most split-K shapes, and the router paying for 3–5 kernels (two GEMMs, two reduces and an add at `M >= 8`; a cast, GEMV and reduce at `M = 1`) to read 8 MB. One Triton kernel that streams `W` once (swap-AB: weight rows are the MMA's M, tokens its N), does split-K for occupancy, and reduces in the same launch (the last CTA per tile, found by an atomic counter, sums FP32 partials) should remove those launches and get closer to HBM bandwidth. The router runs as BF16 hi + lo dotted against the same `x` tile with FP32 accumulation (allowed at any `m`), which also replaces the FP32 path at `M = 1`.
- Setting: `okc check submission.py --json`, official protocol as in B00. Development run: `TUNE = True` makes `prepare()` (untimed) benchmark 3–10 tile configs per `(layer, n, bucket of m)` with CUDA-graph replays and a cold L2, pick the fastest, keep cuBLAS wherever cuBLAS measures faster, and check every chosen plan against an FP64 reference (failures fall back to cuBLAS). `m > 256` (tests only) stays on cuBLAS. The plan table, per-config timings and self-check errors are printed to the run log. Compare per-shape times and overall speedup against E01.
- Result: official check job `e00769571889473a` passed 9/9 correctness tests (`prepare()` took 123.9 s, tuning 121.8 s). Overall speedup `1.0413012196×` (95% interval `1.0256817013–1.0569207380×`); normalized score `4639.1956 µs`. Judge environment: torch `2.14.1+cu130`, triton `3.8.0`, 132 SMs. The tuner kept Triton only for `o` and `pooler` at `M <= 32` (plus the untuned 33–64 bucket); every other key measured slower than cuBLAS and fell back. Same-run per-shape effect of the Triton plans: `o` `1.082–1.102×` (e.g. `M=8`: `5.88 µs` vs SGLang `6.46 µs`), `pooler` `1.055–1.073×` (e.g. `M=8`: `19.45 µs` vs `20.86 µs`). Regression: `router, M=1` `14.14 µs` vs SGLang `10.11 µs` (`0.715×`). Load totals (ours, speedup vs same-run SGLang), E01 → E02: `decode 1` `3726.1 µs (1.003×)` → `3749.3 µs (0.965×)`; `decode 16` `4671.5 (1.004×)` → `4498.9 (1.031×)`; `decode 32` `4772.4 (1.000×)` → `4620.0 (1.030×)`; `verify 1` `3957.6 (1.188×)` → `3777.8 (1.233×)`; `verify 16` `5288.5 (1.007×)` → `5337.2 (1.005×)`; `verify 32` `6259.3 (0.998×)` → `6196.3 (1.003×)`.
- Analysis:
  - The router regression is a bug in the fallback, not the kernel: `_cublas()` sends every router call to the hi/lo GEMM pair, so when the tuner rejected Triton for the router, `M=1` lost E01's FP32 `F.linear` path (one GEMV vs two GEMMs plus an add). Fixing it should recover about `4 µs × 62` in `decode 1`.
  - The fused kernel wins where it runs without split-K (`o`, `pooler`), consistent with removing cuBLAS's `splitKreduce_kernel`.
  - It loses badly wherever the candidate list forced a large split: router plans used `SPLIT_K` 32–64 with `BLOCK_N=64`, so each CTA ran a single `BLOCK_K` step (no pipelining) and the last CTA per tile re-read 32–64 FP32 partials alone. The tuner's candidates never tried `BLOCK_N=16`, which reaches 128 CTAs with only 8 splits on `n=256`, or 144 CTAs without splitting on `qkv_gate`.
  - For `M >= 128` the swap-AB kernel is 1.2–2.5× slower than cuBLAS. Leave those shapes to cuBLAS.
  - In-`prepare()` timings run about `8 µs` above the judge's `median_ns` (graph launch and event overhead the judge subtracts); they are only valid for ranking configs against each other and against cuBLAS.
  - The overall gain over E01 is about `1%`, with overlapping intervals: suggestive, not established. Keep the kernel. Next: restore the FP32 router fallback for `M <= 7`, add `BLOCK_N=16` and small-split candidates, and stop tuning `M >= 128`.
