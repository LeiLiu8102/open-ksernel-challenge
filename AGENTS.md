# Open Kernel Challenge workspace

Five Muse Spark kernel problems, developed on one rented H100 and scored on the judge's H200. Converse in Chinese; code, logs and commits in English. Read this file fully; load problem context only for the work you own.

## Scope (reset 2026-10-30)

Only the overall board matters, and it is scored through `muse_decode_layer`. The judged decode profile shows the MoE expert GEMM at 57-73% of the two heaviest loads, running 2.2-3.9x above its byte floor, and 14-16 serial launches at tokens<=8 against a 40 us floor. Work is therefore ordered:

1. **Main line:** a production-grade W4A16 grouped GEMM for T>=16 (TMA/cp.async staged X shared by the CTA, per-lane NVFP4 dequant into WGMMA A fragments, 128-row W tiles, per-item token width). Built in `muse_moe_w4a16`, measured on the real bs256/bs128 cohorts, then dispatched from `muse_decode_layer`.
2. **Second line:** launch fusion for the T<=8 decode path (projection chain, boundary norms, routing, finalize).
3. **Frozen:** `muse_bf16_proj`, `muse_attention_decode`, `muse_prefill_layer` get no GPU time unless the main line needs them.

## How we decide

- A GPU experiment must plausibly move at least one load of the target problem by 5%, or be a required correctness/profiling step of the main line. Nothing else runs.
- Build to completion. A new kernel is compared with production only once it has the full production work (all stages, real routing, real epilogue). A slow intermediate result is a profiling task, not a verdict.
- "Closed" means a proven structural bound (bytes, registers, launch capacity), never "my implementation lost". Historical Backlog closures of WGMMA, TMA, cluster and shared-W designs are implementation failures and are open.
- Iterate with one input seed and paired cold-L2 timing. Multi-seed/multi-router confirmation is for promotion only. A composed candidate promotes with full `bench.py --tests --scored` on H100, >=2% over the judged best, then one judge job.
- Price in weighted load time. Prefer the change with the largest expected load-time saving per GPU-hour.

## How we log (keep it short)

- `EXPERIMENTS.md` per problem: a Backlog of at most 30 lines, then append-only H entries. An H entry is at most 12 lines: question, what changed (file/kernel), command, result numbers, decision. No narrative, no restated history, no policy discussion. Evidence lives in `dev/results/Hxx/`.
- One commit per experiment (preregistration of the probe is fine; the queue freezes HEAD). Path-limit `git add`/`git commit`; never `git add -A`.
- `LEARNINGS.md`: only transferable technical facts, one short bullet each. `docs/STATUS.md`: a dated half-page snapshot.
- Reports to the user: numbers, decision, next step. Three paragraphs maximum.

## H100 and judge (safety, unchanged)

- Every CUDA-capable command goes through `tools/h100/run.sh --lock` with a unique `OKC_WS`; the queue (`tools/h100/ready_queue.py add/work/wait/finish/status`) is the only scheduler. Read `tools/h100/PROBES.md` for the Probe harness.
- Set `OKC_H100` explicitly (current endpoint in `docs/STATUS.md`). A host-key mismatch is a stop: report fingerprints, never edit `known_hosts` blindly or disable checking. Identical fingerprints on a new IP after a user restart are the same machine.
- VM lifecycle is user-only. No performance calibration after a restart; verify hostname, GPU idle and lock free, then continue.
- Judge (real limits: 10 scored runs and 20 checks per problem per day; kernel submissions close 2026-11-04 23:59 PT): `okc check` is our only H200 measurement and may be used as such, at most one job in flight per problem, each with a pending H/E entry, sent only via `python3 tools/okc_submit.py <problem> <check|submit> <entry>`; archive with `tools/okc_archive.py`. Scored `submit` only for a candidate that passed full H100 tests and is expected to beat the judged best.
- Real, upstreamable gains only: no timing/harness tampering, cached outputs or disallowed precision. Lossless repacking in `prepare()` is allowed. Hardcode plans before submission.

## Files

- `submission.py` is the current candidate (keep the first-line problem marker). `TASK.md`, scaffold `AGENTS.md`, `reference.py`, `checks.py`, `baseline.py`, `nvfp4.py` are specifications: do not edit.
- `dev/` holds probes and sources, `dev/versions/` frozen candidates, `dev/queue/Hxx.json` manifests, `dev/results/Hxx/` evidence, `judge/` official archives. `h100_out/` and `.scratch/` are ignored.
- Before committing shared tools: `python3 -m unittest discover -s tools/tests`, `git diff --check`.
- Commit messages end with `Co-Authored-By: Claude Fable 5.1 <noreply@anthropic.com>`.
