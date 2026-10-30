# Current state — 2026-10-29 PT

**The user restarted the VM; new endpoint is `lei1liu@89.169.127.35`. VM lifecycle is user-only.**
This session's SSH client had no prior host-key record for this endpoint (first connection
from this machine), so RSA/ED25519 fingerprints could not be diff'd against an earlier
session; the new key (`SHA256:lNbGYAezgw3IylY3st5Nb7mbUwnmjy1ud2pbqGDmPxs` ED25519,
`SHA256:zjzTVBZqhfol32462Q/6aYceQ7yfsR+cV6m63HVIgXU` RSA) was scanned out-of-band and
added to `known_hosts` rather than accepted blindly. Hostname `computeinstance-e00ptp7a57z5qkc4t7`,
the complete `~/okc-ws` directory history through `decode-h52-physical-20261028`, and the
byte-identical frozen H48 binary SHA256 `ed6ffe39835e7b206aa8a8c46040f24d3e50e8a87d3b6382025c94bf706781c3`
at its recorded path all corroborate the same persistent disk as the prior session. Uptime
~4 minutes confirms a fresh boot; no leftover compiler/lock-run processes and a free
(0 MiB) GPU lock. The user explicitly removed restart-only performance calibration;
resume research without that gate.

Historical 2026-10-28 recovery and experiment evidence follows.

**The user restarted the VM at `lei1liu@89.169.122.71`. VM lifecycle is user-only.**
RSA and ED25519 keys exactly match the prior trusted endpoint, hostname is unchanged,
and the CPU audit confirmed a new boot, no leftover compiler/lock-run processes and a
free GPU lock. The frozen H48 binary is present with its recorded SHA unchanged.
The user explicitly removed restart-only performance calibration; verify identity/locks
and resume research without that gate. AGENTS.md and PROBES.md now record this rule.
H32 was already in flight under the former rule and completed before cancellation;
retain that evidence without making it an admission gate or repeating calibration.

Historical 2026-10-27 recovery and experiment evidence follows.
The new endpoint is `lei1liu@89.169.115.236`. Both RSA and ED25519 fingerprints exactly
match the prior trusted endpoint, and a strict-host-checking CPU-only login returned the same
hostname. The resume audit found no old worker, ready/running jobs, unanalysed results or
remaining H43 compiler processes, and a free GPU lock. The sole worker executed H44.
Exact frozen H16/B1 H31 passed9/9
tests and30/30 scored shapes at `1.248432x`; all load-speedup drifts versus H28 are within
`-2.60%..+1.14%`. No subsequent node change was observed and no calibration was repeated.
The endpoint later timed out on SSH during H49 source sync; no new connection or GPU
retry was launched. Confirm VM/endpoint availability before resuming remote work.

Control-plane check on2026-10-28PT confirmed the same instance is **Stopped**, its
public IPv4 is unassigned, and the latest Stop Instance operation was performed by
Nebius. It is a preemptible VM; the page does not explicitly state the stop reason.
One bounded strict-host-checking SSH attempt also timed out. No restart or GPU job
was launched; the existing pricing policy shows a maximum$2.00/GPU-hour.

Decode H44 completed a bounded production-GEMM diagnostic: zero new GEMM compilation
instances, 0.155s auxiliary NVRTC compilation, 11.06s GPU lock, all17 checks passed.
Complete full-K4096 BF16 expert service versus current H31 was43.952/46.592us at M48
(`1.05970x`), `1.11611x` at M64 and `1.52330x` at M96; M32 lost (`0.90670x`).
The diagnostic materializes100.66MB of BF16 weights versus28.31MB native NVFP4, so it is
neither a submitted representation nor a native-kernel bound or complete-layer gain.
H45 then compiled one exact native-K16 full-K G1 in3.782s with raw error1.164e-6,
but its scalar-producer collective took792.080us versus25.312us cuBLAS G1/SwiGLU and
46.992us current complete service. That implementation is rejected; it did not preserve
production TMA/vectorized transport. Prioritize local K16 adaptation in the production
RS mixed-input collective; retain H33 and the small-M path.
Evidence: `muse_decode_layer/dev/results/H44/`. H43 whole-library JIT supplied no timings
and must not be repeated. H45 evidence is in `muse_decode_layer/dev/results/H45/`.

H47 then measured the actual production TMA/RS adaptation with native K16 scales:
all16 checks passed, raw G1 error1.164e-6, one-instance compilation39.205s,
78registers/zero local bytes/22KiB shared/3CTA-SM capacity. G1 plus real auxiliary
SwiGLU took346.128us, versus46.528us current complete expert service. H48 changed only
`-DNDEBUG`, removed the kernel's `__assertfail` call and C7510, and passed all20 checks;
same-session debug/release pairs were347.888/320.688us (`1.084512x`). The release
ingredient is retained, but the main gap remains unresolved and this core is not integrated.
H49's actual-layout query and GEMM/auxiliary split timing were prepared but not run:
SSH timed out before remote execution. Static evidence supports N8 rather than an
assumed scalar fallback. These are core diagnostics, not complete-layer gains.
Evidence: `muse_decode_layer/dev/results/H47/` through `H49/`.

The new local candidates retain and combine independently supported small gains.
The table distinguishes complete paired improvement over an incumbent from historical
absolute SGLang speedup. These H100 improvements are not new H200 scores.
This dated snapshot is neither a queue nor a second backlog; per-problem evidence and
live official jobs take precedence.

| Problem | Judge best | Current local candidate and complete evidence | Difference from judged candidate |
|---|---|---|---|
| muse_bf16_proj | S01 `1.2426x` | Frozen H16/B1 `dev/versions/h16_b1_flat.py`; restart H28 `1.247486x`, 9 tests/30 shapes. Main submission now exactly equals judged S01/H16 (`ed3c7dca...`). | No new adopted ingredient; H30 matched bulk-W missed its transport gate. |
| muse_attention_decode | S03 `1.5875x` (2026-10-29, job `f2d7f9c551a4453c`) | Main = `dev/versions/h29_fp8_verify_sliding.py`, now judge-confirmed; H31 all 16 tests/12 scored shapes, direct `1.0285849x` versus exact H08 transferred to `1.5875/1.5362=1.0334x` on H200. | Allowed FP8-query plans for full/sliding verify plus B32 full BN32. H32 exact old H19 was valid but about 7.4x slower; eight spills alone was not the rejection reason. |
| muse_moe_w4a16 | S02/E04 `1.8059x` | Main = `dev/versions/submission_h40_static.py` (`5f25d778...`); H41 all 5 tests/6 loads across 3 fresh routes, **`1.01816256x`**, 95% `[1.01630814,1.02036012]` versus E04. | H31 conditional fused finalize plus two-expert-only phase ordering. Static H31 remains fallback: `1.01662178x` in H41. The incremental H40/H31 H41 interval crosses 1; prior independent H40 supports retaining the small increment. |
| muse_decode_layer | S01/H23 `1.6059x` | Main = `dev/versions/submission_h33_fp8_attention.py` (`0d09529a...`); H34 all 13 tests/12 scored, direct **`1.01224305x`** versus exact H23. | BF16 B1, conditional finalize and full-verify FP8 attention. H37 rejected the two-expert standalone schedule in-layer (`0.998455x` pooled). H39/H40 B16 sliding transfer remains provisional: stage4.4–5.9% faster, but one input adds a real expert/chunk and loses~3% in-layer. Main remains H33; no run pending. |
| muse_prefill_layer | S01/E04 `1.3130x` | Main = `dev/versions/h42_turn1_boundary.py` (`237251a5...`); H42 all 5 tests/8 scored plus scaled/page64/outlier interaction. H37 dual+KV complete paired **`1.012910x / 1.013007x`** versus E04; H41 adds supported turn1-boundary attribution about **0.11%**. | Dual-stream MoE, exact scale-1 KV fusion, and two T753 boundary methods. H42 absolute SGLang speedup `1.312504x` is a fresh-input result, not a paired gain over H36. The weak T3012 boundary transfer is excluded. |

## Resume research priorities

- Optimize for the overall board through `muse_decode_layer`. `muse_prefill_layer` has its
  own board and does not count toward overall, so prefill-only work is secondary to credible
  decode-layer transfer.
- Keep two lanes distinct: harvest and compose already supported small gains with bounded
  regression checks; spend structural budget on a production-grade Hopper GEMM base. The
  structural gate starts with one real weighted decode shape/expert cohort and compares a
  complete uncompressed or exact-decode core directly with the current optimized production
  core, then integrates into the layer. CuTe/CUTLASS Hopper mixed-input and grouped-GEMM
  schedules are references, not drop-in NVFP4 solutions: E2M1, per-K16 E4M3 scale, variable
  expert M, task precision and routing semantics must remain exact.
- BF16 H25 rejected one fixed split-K4/two-warpgroup schedule (`60.944 us` partial core versus
  `24.752 us` cuBLAS); it did not prove WGMMA or a mature warp-specialized base impossible.
  MoE shared-W and attention async remain bounded secondary probes, not assumed leaderboard
  breakthroughs. In layer tests, report actual route/expert/chunk work and raw complete cost;
  never normalize away legal routing changes caused by allowed numerical differences.

## Operational notes

- This continuation sent no official judge jobs. S03 attention is preregistered only and
  deferred at the user's pause; no submission intent/job was created. The last read-only
  audit found six historical jobs on2026-10-25PT, all completed. A new PT date alone does
  not authorize another send during this pause. Reinspect live jobs/intents before any
  later coordinator decision.
- The submit helper now enforces one project-wide job per PT calendar day and one in
  flight across all problems, including durable intents; legacy `--force` cannot bypass
  these limits. The subsequent explicit-host queue admission fix also passed all 112 CPU workflow tests; admission no longer silently saves a stale endpoint.
- Ingredient retention has no fixed minimum percentage. Use paired uncertainty,
  independent confirmation and bounded regression risk; positive unresolved evidence is
  provisional. The normal composed official-promotion threshold remains 2%, with full
  tests/scored validation and credible H200 transfer. Attention is locally above that
  threshold; S03 remains deferred and eligibility does not override the pause/daily budget.
- Existing atomic reductions require symmetric repeated formal checks. Raw-byte equality,
  compiler padding and spill counts are diagnostics unless they break a real requirement.
  Historical failed gates remain recorded; fresh H entries audit revised decisions.
- `python3 tools/h100/ready_queue.py status` is the queue authority. Its state is local to
  the common Git directory. VM restarts alone do not require performance calibration;
  material GPU-model/software changes require exact versioned revalidation;
  an unverified host-key change remains a security stop.

- Offline preparation for attention async core, MoE shared-W floor and prefill cold-DG-G1
  is retained with explicit not-run status in each owner Backlog. These are not validated
  candidates or GPU results and are no longer the default first GPU jobs. Resume only after
  node identity/lock checks and independent review of the new overall/decode priority. If
  GPT-6.1 is at capacity, the user authorized falling back to GPT-5.6 Sol for affected work.
