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
