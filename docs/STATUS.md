# Current state — 2026-10-31 PT (evening session: D17 H200 plan sweeps, D14 step 1)

Endpoint: `lei1liu@89.169.103.238` (ED25519 `SHA256:lNbGYAezgw3IylY3st5Nb7mbUwnmjy1ud2pbqGDmPxs`, RSA `SHA256:zjzTVBZqhfol32462Q/6aYceQ7yfsR+cV6m63HVIgXU`, hostname `computeinstance-e00ptp7a57z5qkc4t7`; verified this session, GPU idle, lock free). The H100 is ours and unlimited; the judge H200 allows 10 scored runs and 20 checks per problem per day (reset 00:00 UTC); submissions close 2026-11-04 23:59 PT.

Scope (`AGENTS.md`, reset 2026-10-31): P0 choose every hardcoded plan on the H200 via `okc check` sweeps (D17), P1 glue fusion (D14), P3 PDL chain (D15); no from-scratch kernels before the deadline.

| Problem | Judged best | Board 2026-10-31 (ours / top-10 cutoff / first) | Local candidate |
|---|---|---|---|
| muse_decode_layer | S02 `1.623x` (H33, 2026-10-31) | rank 612 / `2.379x` / `2.469x` | H61 plans (check 1.632x, same band as S02) |
| muse_moe_w4a16 | S02 `1.8059x` (E04) | rank 661 / `2.593x` / `2.764x` | H40 static `1.018x` over E04 on H100 (H200 parity); WT parked |
| muse_attention_decode | S03 `1.5875x` (H29) | rank 758 / `2.910x` / `3.339x` | = judged |
| muse_bf16_proj | S01 `1.2426x` (H16) | rank 801 / `1.605x` / `1.652x` | = judged |
| muse_prefill_layer | S01 `1.3130x` (E04) | rank 532 / `2.013x` / `2.240x` | H42 `1.013x` over S01, not submitted |

Session results (decode): H59 check `945cd9117f7349d9` swept 2,032 `gemv_mma` cfgs on the H200: seven B1 winners of 3-7% per GEMV (o/unpooler/qkv at T <= 16, o at T <= 8 moved off the compressed kernel), no B1 win at T = 32, cuBLAS = Triton for unpooler-8192 at T = 32; about 0.5% of a step. H61 check `ee1e273457714e03` (winners hardcoded + 641 `mw_plans` timings): 1.632x [1.607, 1.656], production MoE plans within 1-2% of the best at every bucket, T = 256 split + PDL still best. H60: an own Triton attention-boundary kernel is bit-exact but 0.2-0.9 us slower than the vendor cluster kernel (D14 step 1 closed). H62 check `42c8ad84121d448e` (D17(c) attention plan variants, 75 candidates) is in flight. Conclusion so far: the H100-tuned plans transferred to the H200; D17 is worth about 0.5-1%, not the 3-6% hoped for. No scored submit this session (nothing >= 2% over S02).

Judged S02 by load (weighted us ours/SGLang, speedup, x floor): d1 `6188/10741 1.74 2.4x`, d16 `11567/19362 1.67 2.0x`, d32 `14613/22268 1.52 2.0x`, v1 `9350/16659 1.78 2.4x`, v16 `22850/35314 1.55 2.6x`, v32 `34030/50936 1.50 3.1x`. Components: MoE 31-60% of a load, dense projections 19-41% (3.2 TB/s on H200), full attention 12-22%, glue 20-30 us per shape (vendor `norm_residual` 4.3-4.7 us each, our `_ffn_boundary_kernel` 3.8-5.0).

Handoff: `submission.py` = H61 plans + sweep harnesses (`TUNE_DENSE`, `TUNE_MOE_PLANS`, `TUNE_ATTN_PLANS`; set all False before a scored submit). When H62 returns: hardcode any `AT_PLANS`/`attn_mode` winner >= 3%, H100 `bench.py --tests`, one confirming check, submit only if >= 2% over S02. Remaining paths after D17: D14 step 2 (boundary norms as `gemv_mma` epilogues, bound measured by `dev/probe_boundary_bound.py`), D15 PDL chain bisect (H58).
