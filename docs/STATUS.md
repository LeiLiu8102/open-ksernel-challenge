# Current state — 2026-10-26 PT

**GPU work is paused at the user's request; the VM can now be stopped.**
The single local worker is stopped. Final audit found zero ready/running jobs and zero
unanalysed results; CPU-only remote verification reported `GPU lock: free (last owner: none)`
at the handoff. No further GPU or SSH calls are planned until the user confirms restart.
The VM was last confirmed running at `lei1liu@89.169.110.239`; this snapshot does not claim
that the user has already shut it down. Its trusted ED25519/RSA keys match the old endpoint.
Restart BF16 H28 passed9/9tests and30/30scored shapes at1.247486x with exact H16 hash.

The new local candidates retain and combine independently supported small gains.
The table distinguishes complete paired improvement over an incumbent from historical
absolute SGLang speedup. These H100 improvements are not new H200 scores.
This dated snapshot is neither a queue nor a second backlog; per-problem evidence and
live official jobs take precedence.

| Problem | Judge best | Current local candidate and complete evidence | Difference from judged candidate |
|---|---|---|---|
| muse_bf16_proj | S01 `1.2426x` | Frozen H16/B1 `dev/versions/h16_b1_flat.py`; restart H28 `1.247486x`, 9 tests/30 shapes. Main submission now exactly equals judged S01/H16 (`ed3c7dca...`). | No new adopted ingredient; H30 matched bulk-W missed its transport gate. |
| muse_attention_decode | S02/H08 `1.5362x` | Main = `dev/versions/h29_fp8_verify_sliding.py`; H31 all 16 tests/12 scored shapes, direct **`1.0285849x`** versus exact H08. | Allowed FP8-query plans for full/sliding verify plus B32 full BN32. H32 exact old H19 was valid but about 7.4x slower; eight spills alone was not the rejection reason. |
| muse_moe_w4a16 | S02/E04 `1.8059x` | Main = `dev/versions/submission_h40_static.py` (`5f25d778...`); H41 all 5 tests/6 loads across 3 fresh routes, **`1.01816256x`**, 95% `[1.01630814,1.02036012]` versus E04. | H31 conditional fused finalize plus two-expert-only phase ordering. Static H31 remains fallback: `1.01662178x` in H41. The incremental H40/H31 H41 interval crosses 1; prior independent H40 supports retaining the small increment. |
| muse_decode_layer | S01/H23 `1.6059x` | Main = `dev/versions/submission_h33_fp8_attention.py` (`0d09529a...`); H34 all 13 tests/12 scored, direct **`1.01224305x`** versus exact H23. | BF16 B1, conditional finalize and full-verify FP8 attention. H37 rejected the two-expert standalone schedule in-layer (`0.998455x` pooled). H39/H40 B16 sliding transfer remains provisional: stage4.4–5.9% faster, but one input adds a real expert/chunk and loses~3% in-layer. Main remains H33; no run pending. |
| muse_prefill_layer | S01/E04 `1.3130x` | Main = `dev/versions/h42_turn1_boundary.py` (`237251a5...`); H42 all 5 tests/8 scored plus scaled/page64/outlier interaction. H37 dual+KV complete paired **`1.012910x / 1.013007x`** versus E04; H41 adds supported turn1-boundary attribution about **0.11%**. | Dual-stream MoE, exact scale-1 KV fusion, and two T753 boundary methods. H42 absolute SGLang speedup `1.312504x` is a fresh-input result, not a paired gain over H36. The weak T3012 boundary transfer is excluded. |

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
  the common Git directory. A future node change requires exact versioned revalidation;
  an unverified host-key change remains a security stop.

- Offline preparation for attention async core, MoE shared-W floor and prefill cold-DG-G1
  is retained with explicit not-run status in each owner Backlog. These are not validated
  candidates or GPU results. Resume by reading the relevant compact workflow context,
  reviewing its source/gates and confirming the node before queue admission. If GPT-6.1
  is at capacity, the user authorized falling back to GPT-5.6 Sol for affected work.
