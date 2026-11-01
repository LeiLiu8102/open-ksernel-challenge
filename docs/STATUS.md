# Current state — 2026-10-31 PT (analysis session, no GPU work)

Endpoint: `lei1liu@89.169.103.238` (user restarted the VM; ED25519 `SHA256:lNbGYAezgw3IylY3st5Nb7mbUwnmjy1ud2pbqGDmPxs` and RSA `SHA256:zjzTVBZqhfol32462Q/6aYceQ7yfsR+cV6m63HVIgXU` identical to the prior trusted machine, hostname `computeinstance-e00ptp7a57z5qkc4t7`, GPU idle, lock free). The H100 is ours and unlimited; the judge H200 allows 10 scored runs and 20 checks per problem per day (reset 00:00 UTC); submissions close 2026-11-04 23:59 PT.

Scope was reset again on 2026-10-31 (see `AGENTS.md`): P0 is choosing every hardcoded plan on the H200 through `okc check` sweeps (decode Backlog D17), P1 is glue fusion at every token count (D14 widened), P3 the PDL chain (D15). New from-scratch MoE/attention/dense kernels are parked until after the deadline. Realistic target: 1.80-1.90x.

| Problem | Judged best | Board 2026-10-31 (ours / top-10 cutoff / first) | Local candidate |
|---|---|---|---|
| muse_decode_layer | S02 `1.623x` (H33, 2026-10-31) | rank 612 / `2.379x` / `2.469x` | = judged |
| muse_moe_w4a16 | S02 `1.8059x` (E04) | rank 661 / `2.593x` / `2.764x` | H40 static `1.018x` over E04 on H100 (H200 parity); WT parked |
| muse_attention_decode | S03 `1.5875x` (H29) | rank 758 / `2.910x` / `3.339x` | = judged |
| muse_bf16_proj | S01 `1.2426x` (H16) | rank 801 / `1.605x` / `1.652x` | = judged |
| muse_prefill_layer | S01 `1.3130x` (E04) | rank 532 / `2.013x` / `2.240x` | H42 `1.013x` over S01, not submitted |

Judged S02 by load (weighted us ours/SGLang, speedup, x floor): d1 `6188/10741 1.74 2.4x`, d16 `11567/19362 1.67 2.0x`, d32 `14613/22268 1.52 2.0x`, v1 `9350/16659 1.78 2.4x`, v16 `22850/35314 1.55 2.6x`, v32 `34030/50936 1.50 3.1x`. Components: MoE 31-60% of a load (2.7x floor at T=1, 2.0x at T=8, 1.2-1.3x at T=16/32, 2.3x at T=128, ~2.9x at T=256), dense projections 19-41% (3.2 TB/s on H200, 66% of peak), full attention 12-22% (1.7-1.8x floor), glue 20-30 us per shape (4-15%). Model: MoE at 1.5x floor everywhere about `1.86x`; plus half the glue `1.95x`; plus dense at 85% of peak `2.05x`. Top-10 needs leader-level kernels in all three.

Key finding of the session: the H200 is latency-bound where the H100 is bandwidth-bound (layer 1.16x faster on H200 for 1.43x bandwidth), and every plan in `submission.py` (`HARD`, `BP_B1_PLANS`, `mw_plans`) is an H100 result from 2026-10-23 with `TUNE = False`. Workflow changes made: `tools/okc_submit.py` project budget raised from 1 to 12 jobs per PT day (one in flight unchanged); small probes need no preregistration or coordinator check-in; H entries are cut to 12 lines; the board is read at the start of every session.

Judge jobs 2026-10-30/31 PT: MoE E05 check `f83251d8b72b498f` (WT at bs>=128: 1.728x, no H200 transfer), decode S02 submit `0cb48a0a63864e51` (1.623x, board best).

Handoff for the next session: `muse_decode_layer/submission.py` == `dev/versions/S02.py`. Start with D17(a): widen `_bp_candidates()`/`BP_B1_PLANS` candidates toward deeper prefetch and more CTAs per SM, enable the in-`prepare()` sweep, send one `okc check`, read the table from `log_tail`, hardcode, confirm with a second check, submit if >=2% over S02. Run D17(b) (MoE `mw_plans` per bucket, merged vs split at T=256) in the next check. D14 step 1 (own attention-boundary kernel) can be developed on the H100 in parallel. Verify host-key fingerprints after any VM restart.
