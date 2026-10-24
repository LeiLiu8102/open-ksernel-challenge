# Pause handoff — 2026-10-24 13:13 PDT

Work was explicitly paused by the user after the H22 MoE gate. Do not start a GPU experiment or an official judge job on resume until the state below has been rechecked.

## Repository state

- Branch: `okc-optimization` tracking `origin/okc-optimization`.
- Pause-point experiment commit: `51da7a4 Close async cluster handoff floor`.
- H100 access was healthy throughout this session. Sandbox SSH denial was handled by the approved escalated SSH path and was not a GPU-access failure.
- No official check or score job was submitted in this session. No H100 task from this session is intentionally left running.
- The original checkout is `/Users/cokeice/Documents/Larry/workspace/open-ksernel-challenge`; the active Codex checkout is the task-local `work/open-ksernel-challenge` directory.

## Latest local-H100 evidence

### Optimization status by problem

| problem | current official board | best H200 check | exact next candidate (H100) | status |
|---|---:|---:|---:|---|
| BF16 projections | `1.2271x` | `1.2271x` (E09) | `1.2513x` (H16) | E10 H200 transfer check pending |
| attention decode | `1.2323x` (S01) | `1.4644x` (E03) | `1.6219x` (H08) | S02 score pending |
| MoE W4A16 | `1.2126x` (S01) | `1.5907x` (E03) | `1.6730x` (E04) | S02 score pending |
| prefill layer | not scored | `1.2948x` (E04) | `1.2848x` (E04) | S01 score pending |
| decode layer | not scored | `1.5013x` (E07) | `1.5785x` (H25) / `1.5723x` (H23) | conditional S01 pending |

H100 and H200 values are architecture-specific and must not be compared as if they were one benchmark population. The table shows maturity: all five problems have an official-H200-proven fallback, and every unscored/current candidate has passed a fresh local correctness plus scored replay. The remaining risk is promotion/transfer, not basic kernel correctness.

All exact promotion candidates passed a fresh-seed (`20261024`) correctness plus 20-pair scored run under `tools/h100/run.sh --lock`:

| candidate | H100 geometric mean |
|---|---:|
| BF16 H16/B1 | `1.2513x` |
| attention H08 | `1.6219x` |
| MoE E04 | `1.6730x` |
| prefill E04 | `1.2848x` |
| decode H25 | `1.5785x` |
| decode H23 fallback | `1.5723x` |

The decode runs were back-to-back but separately baseline-paired. Their approximately `0.39%` difference is inside noise and is not the selection criterion; BF16 E10 decides H25 versus H23. Full details are also recorded in `LEARNINGS.md`.

The final development gates were:

- BF16 H25 (`e364aea`): split-K4 two-warpgroup WGMMA was correct, bitwise repeatable and spill-free, but its partial core was `60.944 us` versus cuBLAS `24.752 us`, missing the `<=16 us` economic gate by `3.81x`. This fixed path is closed.
- MoE H21 (`4fd5bd3`): hot-expert dual-warpgroup `m64n32k16` passed smoke, bs257/bs256 correctness, repeatability, zero-spill and actual two-CTA/SM residency. Five-seed GEMM1 was `311.614 us` versus `b422 221.894 us` (`1.40310x`), so it is closed before full integration.
- MoE H22 (`51da7a4`): async cluster handoff passed byte validation (`0` mismatches), bitwise repeat, exact `13,824` CTA-item accounting and zero-spill. Cluster-aware capacity was `62`, below the preregistered `66` gate, so it stopped before timing. Do not turn this into a grid/cluster/stage sweep.

There is no reviewed local experiment left with credible `>=2%` score upside. A future local branch must preregister a materially new architecture and score opportunity; do not reopen BF16 H20-H25, attention H13-H19, MoE H15-H22, or prefill H25-H28 by parameter variation.

## Official next-window queue

The current UTC-day guard remains closed until `2026-10-24 17:00 PDT` (`00:00 UTC`). Before sending anything, perform a live `okc jobs`/limit audit; repository archives alone do not prove the remote queue is empty.

Run in this order after the live audit:

1. BF16 H200 check E10:
   `python3 tools/okc_submit.py muse_bf16_proj check E10 --file dev/versions/h16_b1_flat.py`
2. Attention score S02:
   `python3 tools/okc_submit.py muse_attention_decode submit S02 --file dev/h08.py`
3. MoE score S02:
   `python3 tools/okc_submit.py muse_moe_w4a16 submit S02 --file dev/versions/submission_e04.py`
4. Prefill score S01:
   `python3 tools/okc_submit.py muse_prefill_layer submit S01 --file dev/versions/e04_submission.py`
5. After E10 is archived and evaluated, preregister decode S01 with exactly one selected file, validate it, then score it:
   - choose `dev/versions/submission_h25_bf16_b1.py` only if every E10 transfer gate in `muse_bf16_proj/EXPERIMENTS.md` passes;
   - otherwise choose `dev/versions/submission_h23_attn_h08.py`.

The E10 transfer decision requires all 9 correctness tests, no flags/rejections, overall H200 speedup at least E09's `1.2270975674x`, and every archived load speedup above its documented 98% E09 floor. The exact six floors and the cross-run-noise caveat are in the E10 entry; do not simplify this to the overall score alone.

## Immutable candidate identities

| action | file | SHA-256 |
|---|---|---|
| BF16 E10 | `muse_bf16_proj/dev/versions/h16_b1_flat.py` | `ed3c7dca92c317786976866b21caad258817331dbdd425b3eff683eb455926ff` |
| attention S02 | `muse_attention_decode/dev/h08.py` | `f4cff109d8c039b5c2157fce533e6db4e990fa194a6d94f5c7ceb35a81beba25` |
| MoE S02 | `muse_moe_w4a16/dev/versions/submission_e04.py` | `4ddcf9db6d7682a4d8e02ff5da4415987ac66601f8f012f327117018ca6f83e0` |
| prefill S01 | `muse_prefill_layer/dev/versions/e04_submission.py` | `c4990b99d59aa1c1180a3b1aac3cd60c212df82d12d986d9f4c7a132d75bcb35` |
| decode H25 | `muse_decode_layer/dev/versions/submission_h25_bf16_b1.py` | `06a82e0492c6f208dba442a8978a35555f84dc8d5b93b762040210c210f88a0d` |
| decode H23 fallback | `muse_decode_layer/dev/versions/submission_h23_attn_h08.py` | `ee0bb762bd227ab8367276d6410becb83d99b5402cf3bbd85be727114e38e741` |

The attention, MoE and prefill score entries are already preregistered as pending and their source validators pass. BF16 E10 is also preregistered and validated. Decode S01 is intentionally not preregistered until E10 selects the exact source.

## Resume checklist

1. Read `AGENTS.md`, this file, `LEARNINGS.md`, and the tail of every problem's `EXPERIMENTS.md`.
2. Confirm `git status --short --branch` is clean and the active/origin/original checkout heads match.
3. Recompute the six SHA-256 values above and run the local source validator for every pending entry.
4. Check H100 access with a short useful locked probe only if more local work is actually needed.
5. At or after the UTC reset, audit live judge jobs/limits before following the official queue above.
6. Push every result and keep the one-deep H100 handoff rule from `AGENTS.md`; never queue dependent experiments before their predecessor decides the source or topology.
