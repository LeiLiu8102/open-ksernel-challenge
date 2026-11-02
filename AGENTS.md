# Open Kernel Challenge workspace

Five Muse Spark kernel problems, developed on one rented H100 and scored on the judge's H200. Converse in Chinese; code, logs and commits in English. Read this file fully; load problem context only for the work you own.

## Scope (reset 2026-10-31 late: staged architecture work)

The user's goal is top-10 on the overall board. The overall board ranks identically to `muse_decode_layer`, so the bar is the decode top-10 cutoff: `2.380x` on 2026-10-31 (first `2.484x`; we are `1.661x` (S04) at rank 599; component boards, top-10 vs ours: MoE `2.59x` vs `1.81x`, attention `2.91x` vs `1.59x`, bf16 `1.61x` vs `1.24x`). Run `okc leaderboard muse_decode_layer` (read-only, no quota) at the start of every session and never plan against a stale leader number. All remaining levers are architecture-level; work goes in stages, no rush, every step solid. Before the deadline (2026-11-04 23:59 PT) any candidate whose check is not below S04 is submitted as usual. Judge budget until 2026-11-01 17:00 PT (UTC day): 3 checks (H78, H79, one held for a possible submit); H100 work fills the rest. Report the gap to the bar in every status update.

Goal in two layers. Near term (to 2026-11-04 23:59 PT): submit every candidate whose check is not below the current judged best.
Long term: implement the mechanisms of the public designs (`docs/design_specs.md`, from `docs/research_notes.md`) in our own code, first matching the public best (2.264x, keell0renz), then
looking beyond their stated negative results (they say only structural changes give big steps: weight re-encoding, per-batch-size compilation, stream-K MoE).
Public-code policy (user decision, 2026-11-01): learn their designs and measured facts only; do not copy their code, do not run their kernels as a control arm; cite sources by repository name.

Component numbers: the H78 calibrated table (component x shape: judge time, real floor, ratio, weighted gain) replaces the earlier figures once it lands; until then H71 (dense 1.1-1.7x) and H73/H74 (MoE 1.26-1.54x under the harness's flat routing, which H78 re-measures under judge-like routing). Cross-cutting fact: the H200 is latency-bound where the H100 is bandwidth-bound (layer 1.16x faster on H200 for 1.43x the bandwidth); the H200 streaming floor is 1.41 us + MB/3.94 TB/s and needs 32-128 KB in flight per SM at 4-8 CTAs/SM (H71).

Stages (decode Backlog keeps the gates and numbers):

1. **H78, routing calibration (the referee for everything after).** Judge MoE bytes and active experts per scored shape from the TASK floors; harness routing calibrated to the same active experts and hot-expert skew (top-3 share of local routes), seeds fixed as the harness default; H73 (a)(b)(d) and H71 (b) re-measured under it in one check, including T=128/256 W re-reads through L2 and the T=1 phase split.
2. **H79, MoE timeline diagnosis (one check).** Production merged/split kernels instrumented with `%globaltimer` per item (start, dependency-ready, end, SM id) at T=1/8/128/256 under calibrated routing: (a) SM occupancy over time and the tail share, (b) hot expert's G1 end vs its G2 items' start, (c) share of item time spent on cold experts (1-2 routes). Rule: tail + imbalance >= 30% of the time -> D20 becomes a scheduling design inside the existing kernels (hot-expert items first, G1 split finer along K, G2 released per tile block instead of per expert), gate 10%; only occupancy full but per-item TB/s low sends D20 to the large-N-tile TMA route.
3. **D20 (shape set by H79).** Large-N-tile TMA route, if chosen: premise MoE >= 2.5x real floor at T=128/256 (the L2 re-read condition is withdrawn: H78's preview showed 1.68x re-read with only ~2.7 TB/s at L2, neither DRAM- nor L2-bound). Gate 1: W transport only (16 KB TMA stages, 8 deep, 1-2 CTAs/SM) >= 3.5 TB/s on the calibrated T=256 expert set; gate 2: + dequant + wgmma G1 >= 3.0 TB/s; gate 3: complete path at T=128/256 >= 15% faster under calibrated routing. One H entry per gate; a miss stops with the structural reason.
4. Further stages are chosen from the H78 table by weighted gain.

Constraints: only `muse_decode_layer/submission.py` carries kernels into the score (new kernels may live there; sub-problem harnesses and standalone probes may host iteration). `TASK.md`, scaffold files and `reference.py` are specifications. No write-back into other problems' submissions without the user.

## How we decide

- Every engineering item first computes its bound under calibrated routing (H78), then sets staged gates; each gate is measured on the H200 (`okc check`, ~5 min); a closure states the measured structural reason and its numbers.
- Cores may iterate in a sub-problem harness or a standalone probe; adoption counts only a paired A/B inside the decode layer under calibrated routing.
- Start from existing correct code (WT's dequant-to-wgmma-fragment core is bit-exact), never from scratch.
- Structure over micro-tuning (user decision 2026-11-01, after the design_specs results: S05 -> S07 came entirely from the WGS structure; SC6/KPERM3/dq4/stream-K/scheduling variants summed to < 3%). A GPU experiment is either (a) a gate of a structural item, one that changes bytes in flight per SM, parallelism granularity (items per SM), the number of launches/dependencies, or the operand reuse structure, or (b) a change whose ablation-measured upper bound (delete the work, time the wrong-output kernel) is >= 1% geomean. Everything else (decode tricks, scale layouts, item order, ring depth, CTAs/SM) is a knob: it is not iterated on the H100 but swept once in an H200 `prepare()` table right before a submit. Structural items still need a bound first (sk2 was structural and failed); below 1% geomean they are not started.
- Tune on the target GPU. The H100 is ours and unlimited: use it for correctness, bisection and paired cold-L2 A/B ranking of designs; it under-predicts in-flight-bytes designs by about 2x (WGS merged: H100 0.84/0.96 -> H200 0.66/0.83 at cal256/cal128) and cannot rank at the DRAM floor (T=1 dense), so H100 gates for such designs mean "direction right", the real gate is the H200 table. Final plan values come from an H200 sweep in `prepare()` (300 s; ours uses ~70 s, so per-bucket specialised compilation has ~200 s of room; `log_tail` returns the last 16K chars, about 11K usable) sent as `okc check`, then hardcoded for the scored run.
- Checks return in about 5 minutes but stay one in flight (tool-enforced); never block H100 work on a check. Send a check that carries a whole sweep (or a candidate) and keep working; read the table when it returns and queue the next one (one in flight, tool-enforced). 4-8 decode checks per day (limit 20) is the background ceiling, not a quota to fill. Design iteration, bisection and A/B stay on the H100.
- Small probes and sweeps need no preregistration ceremony or coordinator check-in. An agent implements and runs anything inside a staged item within its GPU budget. Coordination is required only for a scored `submit` and for edits to another problem's kernels.
- Build to completion. A new kernel is compared with production only once it has the full production work. "Closed" means a measured structural bound, never "my implementation lost".
- Iterate with one input seed and paired cold-L2 timing. Multi-seed/multi-router confirmation is for promotion only. A composed candidate promotes with full `bench.py --tests --scored` on H100, then one check; it is submitted when the check is not below the judged best. A candidate whose only change is H200-chosen plan values may go to `okc check` after `bench.py --tests` alone.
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
- Judge (real limits, confirmed by a 429 on 2026-11-01 23:2x PST: **10 checks and 10 scored runs per problem per UTC day**, reset 00:00 UTC = 16:00 PST; an earlier "20 checks" figure was wrong; kernel submissions close 2026-11-04 23:59 PT): `okc check` is our only H200 measurement and is the plan-tuning instrument. One job in flight project-wide, each with a pending H/E entry, sent only via `python3 tools/okc_submit.py <problem> <check|submit> <entry>` (its project budget is 20 jobs per PT day since 2026-10-31; count checks against the judge's 10 per UTC day yourself with `okc jobs`); archive with `tools/okc_archive.py`. Scored `submit` only for a candidate that passed full H100 tests and is expected to beat the judged best. `okc leaderboard`, `okc jobs`, `okc status` are free.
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
