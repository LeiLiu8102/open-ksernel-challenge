# Current state — 2026-10-30 PT

Endpoint: `lei1liu@89.169.103.238` (user restarted the VM; ED25519 `SHA256:lNbGYAezgw3IylY3st5Nb7mbUwnmjy1ud2pbqGDmPxs` and RSA `SHA256:zjzTVBZqhfol32462Q/6aYceQ7yfsR+cV6m63HVIgXU` identical to the prior trusted machine, hostname `computeinstance-e00ptp7a57z5qkc4t7`, GPU idle, lock free).

Scope was reset on 2026-10-30 (see `AGENTS.md`): main line is the W4A16 grouped GEMM for T>=16 in `muse_moe_w4a16`, transferred into `muse_decode_layer`; second line is T<=8 launch fusion in decode; the other three problems are frozen.

| Problem | Judged best | Local candidate | Known leader |
|---|---|---|---|
| muse_decode_layer | S01 `1.6059x` (H23) | H33 composition, `1.012x` over S01 on H100, not submitted | `2.10x` (2026-10-25) |
| muse_moe_w4a16 | S02 `1.8059x` (E04) | H40 static, `1.018x` over E04 on H100, not submitted | `2.55x` (2026-10-25) |
| muse_attention_decode | S03 `1.5875x` (H29) | = judged | unknown |
| muse_bf16_proj | S01 `1.2426x` (H16) | = judged | `1.51x` (2026-10-23) |
| muse_prefill_layer | S01 `1.3130x` (E04) | H42, `1.013x` over S01, not submitted; does not count for overall | unknown |

Decode-layer S01 profile by component (weighted per load): MoE 36-73%, dense projections 20-44%, attention 10-27%, glue 3-15%. MoE kernel vs its byte floor: 3.2x at T=1, 2.0-2.3x at T=128, 3.6-3.9x at T=256. Modelled: MoE at 1.5x floor alone gives about `1.94x` overall; plus half the glue and 20% on projections about `2.2x`.

No judge job has been sent since 2026-10-29 (attention S03). Daily budget unused today.
