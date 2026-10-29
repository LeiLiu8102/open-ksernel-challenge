# Open Kernel Challenge workspace

Five Muse Spark kernel problems, optimized locally on one H100 and confirmed on the judge's H200. Converse in Chinese; code, logs and commits in English. Read this short entry point fully. Load further context only for the work you own.

## Start here

1. `git status --short --branch` — use `okc-optimization`; preserve other agents' edits.
2. `python3 tools/workflow_context.py` — compact current state and latest experiment index.
3. For an assigned problem: `python3 tools/workflow_context.py muse_<problem>`, then its `TASK.md`, scaffold `AGENTS.md` and relevant implementation. Root workflow rules override scaffold examples of direct judge submission.
4. Retrieve evidence only as needed: `python3 tools/workflow_context.py muse_<problem> --entry H24` or `--learning 'keyword'`. Do not load every problem's complete experiment history or all of `LEARNINGS.md` at startup.
5. Read [tools/h100/PROBES.md](tools/h100/PROBES.md) for H100 probes, queue execution and recovery. [docs/STATUS.md](docs/STATUS.md) is the dated hardware/candidate snapshot. It is not a queue or a second backlog.

## Ownership and autonomy

- The coordinator assigns one owner per problem; owners may be sub-agents. Use available agent slots to prepare independent hypotheses in parallel. Do not create competing writers for the same problem.
- **Problem owners independently inspect results, select directions, implement probes, enqueue H100 experiments, analyze evidence, update their Backlog and commit their problem. After enqueueing, stay active with `ready_queue.py wait RUN_ID --timeout 300` and analyze your own result. Do not wait for the coordinator to relay commands/results or approve routine local iterations.**
- The single `ready_queue.py work` worker owns H100 admission and executes remote calls sequentially; prepared jobs wait locally. This does not guarantee a prequeued remote handoff. At most one remote waiter is a project-wide cap; do not mix manual prequeues or workers on other machines with the shared worker. Owners can enqueue while others run or analyze. A drained queue calls for hypothesis preparation, not redundant GPU work.
- The coordinator owns root documents/shared tools, cross-problem priorities, official judge budget, review and push. A problem owner edits shared tools only when assigned. It reports transferable findings for the coordinator to add to `LEARNINGS.md`.
- Brief an owner with problem, objective/decision question, unique workspace prefix, relevant evidence, known closed families, and official budget (no autonomous judge sends). Reports: result/gap with numbers, decision, next step, and jobs still queued.
- Do not let a finished sub-agent silently strand a result: the coordinator checks `ready_queue.py status`, wakes owners with completed results awaiting analysis, and reassigns idle slots to off-GPU preparation. No fixed agent per closed problem is required; prioritize expected score gain and information per GPU minute.

## Experiment rules

- Every GPU run has a fresh sequential H entry with hypothesis, exact inputs/command/configs, decision question and validity/performance gates **before** launch. Immediately after, save numbers and interpretation before this owner starts another experiment. Other owners may continue independently.
- Use `tools/h100/ready_queue.py add/work/wait/finish/status` as the only experiment queue. Write and path-limit commit the pending H entry, probe/dependencies and manifest before `add`; this preregistration commit freezes the exact source and is allowed before results. The owner reviews the independent plan, adds it, waits for its result, interprets it, updates its Backlog, then calls `finish RUN_ID --analysis ... --decision ...`. The program exports evidence, fills Result/Analysis and commits the owned problem. AI supplies the hypothesis, analysis and decision. Existing versioned probes may still use the documented direct wrapper when no queue worker or manual prequeue is active.
- Measure suspected bottlenecks first. Price the **weighted problem-score** contribution, not just a microkernel win. For a new architecture, use [tools/h100/ARCHITECTURE_GATE.md](tools/h100/ARCHITECTURE_GATE.md): budget → smallest real traffic/synchronization floor → exact core → integration → promotion.
- Validity gates reflect correctness, determinism, actual launch feasibility, spills and occupancy. Log compiler padding as a diagnostic unless a real capacity/occupancy constraint is broken. Do not reject a valid measurement merely because an estimate of shared bytes was a few bytes low.
- Separate necessary lower bounds from additive estimates: stages may overlap. A proven structural impossibility closes the family. A missed engineering target with positive complete-kernel headroom calls for interpretation and a new explicit hypothesis, not an unregistered sweep or automatic permanent ban.
- Rank new work by plausible score gain, uncertainty resolved, implementation cost and GPU minutes. Keep the smallest decision-changing probe ahead of full-kernel construction. Closed mechanisms need new evidence or a materially different mechanism before reopening.
- Separate diagnostic, retention and promotion gates. There is no fixed minimum percentage for retaining a small gain: use paired uncertainty, independent confirmation and bounded regression risk. A valid positive but unresolved result is provisional, not a closed family. Apply the 2% threshold to composed official-promotion candidates, not individual ingredients. Audit suspected overly strict gates explicitly, preserve the original decision/evidence and preregister a fresh confirmation before adopting a revised rule.
- Real, upstreamable gains only: no timing/harness tampering, cached outputs, or disallowed precision. Lossless weight repacking in `prepare()` is allowed. Runtime code must be hardcoded before judge submission.

## H100 and judge boundaries

- **Every CUDA-capable command goes through `tools/h100/run.sh --lock`**, with globally unique `OKC_WS`. Never bypass the outer lock. Keep GPU runs a few minutes; release before AI analysis. The queue uses frozen committed source copies, so owners can work while a job waits.
- Preserve `run.sh`, `bench.py` and `gpu_lock.py` while any wrapper is live, including copy-back. Check status and the owner's acknowledgement before editing. A stopped VM is not a reason to reconnect repeatedly.
- Host-key mismatch is a security stop. Report endpoint, old key location/type and new fingerprint. Never disable checking, remove `known_hosts`, replace live locks or accept an unverified key.
- VM lifecycle is user-operated: do not start, stop or restart the VM. After a restart, verify the trusted endpoint/host keys, node identity, GPU lock and leftover jobs; **do not run performance calibration merely because the VM restarted** (explicit user instruction, 2026-10-28). Material GPU-model or software changes still require one exact versioned revalidation with recorded hash/tolerance. H100 timings do not equal H200 scores. Layer public inputs are partial routing proxies; use paired same-input A/B and a second routing seed for small MoE-heavy differences.
- Official judge: **one job total per PT calendar day and at most one in flight**, coordinated across machines. Judge confirms a local decision; it is never a tuning loop. Normal promotion requires full H100 `--tests --scored`, ≥2% over the current best, and credible H200 transfer.
- Send all official jobs through `python3 tools/okc_submit.py <problem> <check|submit> <fresh-entry>`. Inspect live jobs first; archive via `tools/okc_archive.py` afterward. Never delete a durable submission intent to retry. A person must accept rules with `okc login`.

## Files and Git

- `submission.py`: current candidate; retain its first-line problem marker. Scaffold `TASK.md`, problem `AGENTS.md`, `reference.py`, `checks.py`, `baseline.py`, `nvfp4.py` are specifications; do not edit them.
- `EXPERIMENTS.md`: current Backlog, then append-only experiment evidence. `dev/`: reproducible source/probes; `dev/versions/`: frozen historical candidates. `dev/queue/Hxx.json`: committed experiment manifests; `dev/results/Hxx/`: exported receipts, events, logs and metrics. `judge/`: official archives/ledger. `h100_out/` and `.scratch/`: ignored bulk outputs and temporary work.
- Preserve historical evidence and referenced code. Do not create parallel status ledgers, per-agent handoff essays, or tracked full-repo snapshots. Retrieve history by ID. Add a workflow abstraction only for repeated mechanical work.
- Commit the preregistration/source snapshot before queue admission, then commit each completed experiment's evidence and interpretation scoped to that problem. `ready_queue.py finish` performs the result commit. For manual work, explicitly list paths for both `git add` and `git commit`; never `git add -A`. Do not commit another owner's files. Retry `index.lock` contention after the writer finishes.
- Commit messages end with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>` (project convention).
- Before shared workflow commits: `python3 -m unittest discover -s tools/tests -v`, Python compilation, shell syntax checks and `git diff --check`. Tests are CPU-only and must never contact H100/judge.
- The coordinator pushes `git push origin okc-optimization` after review and before pausing. Everything needed to reproduce a decision must be tracked; bulk profiler dumps stay ignored, with concise metrics preserved.
