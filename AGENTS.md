# Open Kernel Challenge workspace

Five Muse Spark kernel problems, developed on one rented H100 and scored on the judge's H200. Converse in Chinese; code, logs and commits in English. Read this file fully; load problem context only for the work you own.

## Scope (reset 2026-10-31)

The user's goal is top-10 on the overall board. The overall board ranks identically to `muse_decode_layer`, so the bar is the decode top-10 cutoff: `2.379x` on 2026-10-31 (first `2.469x`; we are `1.661x` (S04) at rank 599; component boards, top-10 vs ours: MoE `2.59x` vs `1.81x`, attention `2.91x` vs `1.59x`, bf16 `1.61x` vs `1.24x`). Run `okc leaderboard muse_decode_layer` (read-only, no quota) at the start of every session and never plan against a stale leader number. Honest expectation (revised 2026-10-31 late, after H71-H77): judged best S04 `1.6610x`; about `1.66x` is the end state for in-scope work. Measured against the real floor (the shape's actual routed/streamed bytes at the H200's measured 1.41 us + MB/3.94 TB/s), MoE is already at 1.26-1.54x floor and dense at 1.1-1.7x, so the realistic remaining room is 3-5% (MoE) plus a few % (dense, glue); the 2.379x bar is out of reach with in-scope work. Take the largest certain gains first and report the gap to the bar in every status update.

Judged S02 by load (weighted us ours/SGLang, speedup, x floor): d1 `6188/10741 1.74 2.4x`, d16 `11567/19362 1.67 2.0x`, d32 `14613/22268 1.52 2.0x`, v1 `9350/16659 1.78 2.4x`, v16 `22850/35314 1.55 2.6x`, v32 `34030/50936 1.50 3.1x`. Components: MoE 31-60% of a load, at `1.26-1.54x` the real floor (H73: actual active experts, e.g. 9 at T=8 and 27 at T=256, x 28 MB, at 3.94 TB/s; G1 2.6-3.0 TB/s, G2 2.4-2.7 TB/s; realistic remaining room 3-5%); dense projections 19-41%, at `1.1-1.7x` the real floor (H71: B1 GEMVs 1.11-1.44x, cuBLAS at T=128/256 1.14-1.67x, not beatable by Triton or quack, H72); full attention 12-22% (`1.7-1.8x` floor by the TASK table, weight 16 only, not re-measured), glue 20-30 us in every shape (4-15%). The earlier `2.0-2.9x` MoE floors and the `1.86-2.05x` model came from the TASK table's 19-expert bytes at 4.8 TB/s and do not hold for decode.

Cross-cutting fact: the H200 is latency-bound where the H100 is bandwidth-bound (the layer runs only 1.16x faster on H200 for 1.43x the bandwidth; MoE E05 showed the same). Every hardcoded plan in `muse_decode_layer/submission.py` (`HARD`, `BP_B1_PLANS`, `mw_plans`) was tuned on the H100 on 2026-10-23 with `TUNE = False`; no plan has ever been chosen on the H200. Work is ordered by expected load-time saving per GPU-hour:

1. **P0, H200-side plan tuning (decode Backlog D17).** In-`prepare()` sweeps printed from `okc check` runs, then hardcoded. Dense GEMV plans (bytes in flight per SM), MoE family/NT/CTA-per-SM per token bucket including merged-vs-split at T=256, attention splits. No new kernel. Expected 3-6%.
2. **P1, glue fusion at every T (D14, widened).** Own attention-boundary kernel replacing the two vendor `norm_residual` launches, then boundary norms as last-arriving-CTA epilogues of the o/unpooler GEMVs, then route/routing/rmsnorm/finalize merges. The counter pattern already runs in production (`_bp_epilogue`, router split-K). Expected 4-5%.
3. **P2, MoE T=128/256** only through P0's retune of the existing families (`m`, `b`, H40 static, WT). No from-scratch grouped GEMM before the deadline: H15-H57 across two problems reached parity at best.
4. **P3, PDL chain (D15)** only if the H58 bisect takes under two hours. 1-3% on T<=8.
5. **Frozen, with two exceptions:** dense projections in the decode layer (qkv/o/pooler/unpooler) may get a new kernel family (decode Backlog D18, user decision 2026-10-31; closed H71/H72). The decode layer's MoE expert GEMMs may be changed *inside the existing production kernels only* (compile-time constants, item order, G2 launch condition, plans; no new kernel family, no write-back to `muse_moe_w4a16`; decode Backlog D19, user decision 2026-10-31). Everything else is unchanged: `muse_bf16_proj`, `muse_attention_decode`, `muse_prefill_layer`, `muse_moe_w4a16` kernels and the decode layer's attention get no new designs; plan retunes inside the decode layer are allowed.

## How we decide

- A GPU experiment must plausibly move at least one decode load by 2%, or be a step of P0/P1. Nothing else runs before the deadline.
- Tune on the target GPU. The H100 is ours and unlimited: use it for correctness, bisection and paired cold-L2 A/B ranking of designs. Final plan values come from an H200 sweep in `prepare()` (300 s; `log_tail` returns the last 16K chars, about 11K usable) sent as `okc check`, then hardcoded for the scored run.
- Checks are asynchronous, not an iteration loop: the judge queue has taken 1-2 h per job. Never block H100 work on a check. Send a check that carries a whole sweep (or a candidate) and keep working; read the table when it returns and queue the next one (one in flight, tool-enforced). 4-8 decode checks per day (limit 20) is the background ceiling, not a quota to fill. Design iteration, bisection and A/B stay on the H100.
- Small probes and sweeps need no preregistration ceremony or coordinator check-in. An agent implements and runs anything inside P0/P1 within its GPU budget. Coordination is required only for a scored `submit` and for edits to another problem's kernels.
- Build to completion. A new kernel is compared with production only once it has the full production work. "Closed" means a proven structural bound, never "my implementation lost"; parked from-scratch designs stay parked until after 2026-11-04.
- Iterate with one input seed and paired cold-L2 timing. Multi-seed/multi-router confirmation is for promotion only. A composed candidate promotes with full `bench.py --tests --scored` on H100, >=2% over the judged best, then one judge job. A candidate whose only change is H200-chosen plan values may go to `okc check` after `bench.py --tests` alone.
- Price in weighted load time (sliding 46, full 16; geomean over six loads, so 1% of any load is worth the same).

## How we log (keep it short)

- `EXPERIMENTS.md` per problem: a Backlog of at most 30 lines, then append-only H entries. An H entry is at most 12 lines: question, what changed (file/kernel), command, result numbers, decision. No narrative, no restated history, no policy discussion. Evidence lives in `dev/results/Hxx/`. The main session cuts longer entries. Scoping without GPU time is one Backlog line, not an H entry; a transport-failure retry reuses the H id with a one-line note.
- One commit per experiment (preregistration of the probe is fine; the queue freezes HEAD). Path-limit `git add`/`git commit`; never `git add -A`.
- `LEARNINGS.md`: only transferable technical facts, one short bullet each. `docs/STATUS.md`: a dated half-page snapshot with the current board numbers.
- Reports to the user: numbers, decision, next step. Three paragraphs maximum.

## H100 and judge (safety, unchanged)

- Every CUDA-capable command goes through `tools/h100/run.sh --lock` with a unique `OKC_WS`; the queue (`tools/h100/ready_queue.py add/work/wait/finish/status`) is the only scheduler. Read `tools/h100/PROBES.md` for the Probe harness.
- Set `OKC_H100` explicitly (current endpoint in `docs/STATUS.md`). A host-key mismatch is a stop: report fingerprints, never edit `known_hosts` blindly or disable checking. Identical fingerprints on a new IP after a user restart are the same machine.
- VM lifecycle is user-only. No performance calibration after a restart; verify hostname, GPU idle and lock free, then continue.
- Judge (real limits: 10 scored runs and 20 checks per problem per day, reset 00:00 UTC; kernel submissions close 2026-11-04 23:59 PT): `okc check` is our only H200 measurement and is the plan-tuning instrument. One job in flight project-wide, each with a pending H/E entry, sent only via `python3 tools/okc_submit.py <problem> <check|submit> <entry>` (its project budget is 20 jobs per PT day since 2026-10-31, matching the judge's 20 checks per UTC day); archive with `tools/okc_archive.py`. Scored `submit` only for a candidate that passed full H100 tests and is expected to beat the judged best. `okc leaderboard`, `okc jobs`, `okc status` are free.
- Real, upstreamable gains only: no timing/harness tampering, cached outputs or disallowed precision. Lossless repacking in `prepare()` is allowed. Hardcode plans before submission.

## What to read (bounded; the logs are 150-240 KB each)

- Session start: this file, then `python3 tools/workflow_context.py muse_decode_layer` (STATUS + Backlog + an index of entries, about 8 KB), then `okc leaderboard muse_decode_layer`. That is the whole startup read.
- Never read a full `EXPERIMENTS.md` or `LEARNINGS.md`. Fetch one entry with `tools/workflow_context.py <problem> --entry H57` and learnings by keyword with `--learning <word>`. `tools/h100/PROBES.md` only when writing a Probe manifest.
- Never read all of `muse_decode_layer/submission.py` (5,000 lines). Sections: Triton glue/attention kernels 172-770, SGLang modules 771-840, attention block 841-1407 (`sync_attn.py`), bf16 GEMV block 1410-2654 (`sync_bf16.py`; `gemv_mma` B1 at 2330, `BP_B1_PLANS` at 2643), MoE block 2657-3855 (`sync_moe.py`; `HARD["mw_plans"]` at 146), layer pieces 3858-4378 (`_dense` dispatch ~3909, router ~4140, MoE route ~4297), prepare and harness 4379-end. Grep a name, then read the range you need.
- Subagent briefs name the entry ids and line ranges to read; they do not paste history.

## Files

- `submission.py` is the current candidate (keep the first-line problem marker). `TASK.md`, scaffold `AGENTS.md`, `reference.py`, `checks.py`, `baseline.py`, `nvfp4.py` are specifications: do not edit.
- `dev/` holds probes and sources, `dev/versions/` frozen candidates, `dev/queue/Hxx.json` manifests, `dev/results/Hxx/` evidence, `judge/` official archives. `h100_out/` and `.scratch/` are ignored.
- Before committing shared tools: `python3 -m unittest discover -s tools/tests`, `git diff --check`.
- Commit messages end with a `Co-Authored-By:` line naming the Claude model that actually made the commit (e.g. `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`); history is left as is.
