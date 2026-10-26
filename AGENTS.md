# Open Kernel Challenge workspace

Our entries for the [Open Kernel Challenge](https://openkernelchallenge.dev): five kernel problems from serving Muse Spark Open on 8×H200, each scored as a geometric-mean speedup over SGLang's kernels on the judge's H200. This file is the single entry point: how to resume on a new machine, where things stand, how we work, and the tools. Read it fully before doing anything.

## Resuming on a new machine

1. `git clone https://github.com/LeiLiu8102/open-ksernel-challenge.git && cd open-ksernel-challenge` (private repo; `okc-optimization` is the default and only working branch — `main` is just the pristine `okc init` scaffold, kept for reference, not used).
2. Install `okc` (https://openkernelchallenge.dev/#get-started) and run `okc login` yourself: accepting the rules is a person's step, an agent cannot do it. Team `LeiLiu8102`. The CLI lands in `~/.okc/bin/okc`.
3. H100 access: `ssh lei1liu@195.242.10.14` (rented from Nebius, preemptible). Add this machine's SSH key to it. If the authorized key is not a default SSH identity, set `export OKC_H100_IDENTITY="$HOME/.ssh/<key>"`; `run.sh` and `status.sh` pass it to both SSH and rsync. On first use, run an interactive `ssh -i "$OKC_H100_IDENTITY" "$OKC_H100" true` once and verify/accept the host key. If the node is gone, provision a new one and run `ssh <host> 'sh -s' < tools/h100/setup.sh`, then `export OKC_H100=user@host`.
4. Optional, for GPU-free logic checks: Docker Desktop running, then `docker build -t okc-interp tools/interp`.
5. Run `python3 tools/okc_archive.py` to pull judge results that finished since the last commit, and fill pending entries in each problem's `EXPERIMENTS.md`.
6. Read the problem's `TASK.md` (the spec, from `okc init`), its `EXPERIMENTS.md` (every experiment so far) and `LEARNINGS.md` (cross-problem findings) before planning.

## Repository layout

```
AGENTS.md            this file: process, status, tools
LEARNINGS.md         append-only cross-problem findings (judge behaviour, kernel techniques, pitfalls)
<problem>/           muse_bf16_proj, muse_attention_decode, muse_moe_w4a16, muse_decode_layer, muse_prefill_layer
  TASK.md, AGENTS.md, reference.py, checks.py, baseline.py, nvfp4.py   from `okc init` (spec; don't edit)
  submission.py      current best candidate (first line `# okc: problem=...` must stay)
  EXPERIMENTS.md     Backlog (open ideas, rejected ideas) at the top, then every experiment, E (judge) and H (H100) entries, in order
  judge/             SUBMITTED.md (what was sent, tools/okc_submit.py); <job>.json, <job>.profile.txt, INDEX.md (results, tools/okc_archive.py)
  dev/               tracked dev scripts and probes; dev/versions/ = snapshots of checked/submitted code
  .scratch/          throwaway files only (git-ignored)
tools/h100/          H100 workflow: run.sh, bench.py, GPU lock, probe.py, ready_queue.py; PROBES.md usage
tools/interp/        CPU Triton-interpreter harness (Docker)
tools/okc_submit.py  send code to the judge (budget, snapshot, ledger, commit)
tools/okc_archive.py archive judge results into <problem>/judge/
h100_out/            files copied back from the H100 (git-ignored)
```

## Status (2026-10-25, replacement H100 active; architecture-gate round complete)

Speedups are geometric means over loads vs SGLang. The five 2026-10-25 promotion jobs all passed without flags and **no judge job is queued**. Every problem now has a scored row. The overall leaderboard reports four counted problems and rank **#209**, up from #689 before this promotion wave.

The current H100 endpoint is `lei1liu@195.242.10.14`; use the explicit identity `/Users/cokeice/.ssh/nebius_personal`. The fresh VM was rebuilt with `tools/h100/setup.sh` and BF16 H26 passed 9/9 tests, 30/30 scored shapes and `1.2467x`, only `0.36%` below H19. The replacement node is calibrated. The first resumed architecture round is archived: attention H21-H24, prefill H30-H31, MoE H24-H25, BF16 H27 and decode H28 yielded no score-ready candidate. Workflow review found that MoE H25's 120-byte resource-estimate miss provides no performance rejection, and BF16 H27's additive prediction is not a proven combined lower bound. Preserve all historical results; reassess these conclusions under the gate semantics below before deciding whether a new diagnostic is worthwhile. Optimization is paused pending the user's resume; no experiment is started by this workflow update.

| Problem | Judge best | On the board | Current top-10 cutoff | Authoritative locked H100 candidate | Exact candidate state |
|---|---|---|---|---|---|
| muse_bf16_proj | S01 `1.2426×` (`af689c18`) | rank #353, `1.2426×` | `1.5406×` | H16/H19 `1.2512×`, 9/9 tests and 30/30 shapes | scored `dev/versions/h16_b1_flat.py`; H27 overlap/budget conclusion needs review |
| muse_attention_decode | S02 `1.5362×` (`4c7efa8a`) | rank #361, `1.5362×` | `2.5379×` | H08/H12 `1.6268×`, 16/16 tests | current `submission.py` = `dev/h08.py`; H21-H24 producer/cluster families closed |
| muse_moe_w4a16 | S02 `1.8059×` (`277e5082`) | rank #231, `1.8059×` | `2.3724×` | E04/H14 `1.6473×`, 5/5 tests plus 6 quick guards | current `submission.py` = `dev/versions/submission_e04.py`; H25 has no timing evidence |
| muse_decode_layer | S01 `1.6059×` (`fce21c66`) | rank #209, `1.6059×` | `2.1665×` | H23/H24 `1.5853×`, 13/13 tests | scored `dev/versions/submission_h23_attn_h08.py`; H28 resident-boundary family closed |
| muse_prefill_layer | S01 `1.3130×` (`e0e22db3`) | rank #224, `1.3130×` | `1.8132×` | E04/H24 `1.2841×`, 5/5 tests | current `submission.py` = `dev/versions/e04_submission.py`; H30 multi-WG and H31 dual-stream routes closed |

### Per-problem backlogs

Each problem's `EXPERIMENTS.md` starts with a **Backlog** section. It lists every open idea with its evidence, expected gain and starting files, plus a "tried and rejected" list. Read it before planning; keep it current (mark items done/refuted with the deciding entry, add new ideas there, not here). One-line summaries:

- **bf16_proj**: H16/B1 remains scored at `1.2426×`. H27's runtime fragment pack improves the isolated consumer `1.572×` (`11.808 us` vs `18.560 us`). Its historical `5.271 us` cutoff subtracts separately estimated W/compute costs; review overlap and duplicated traffic before treating that prediction as an architecture-rejection bound.
- **attention_decode**: H08 remains scored at `1.5362×`; verify-16/32 remain weakest at `1.117/1.106×`. H22's true mapping did not deliver adjacent-lane whole-row loads, and corrected clustered H24 cost `798.24 us`; all tested producer/DSMEM families are closed. A new route must avoid per-tile cluster barriers and overlap gather inside the consumer.
- **moe_w4a16**: E04 remains scored at `1.8059×`; decode-32 remains weakest at `1.411×`. H24's lossless 5-bit scale stream regressed the six-load GM by `4.32%`. H25 passed functionality, residency and capacity, but stopped before timing on 120 bytes of compiler shared-memory padding; performance is unknown. Any retry needs a fresh entry and a resource predicate tied to actual capacity.
- **decode_layer**: H23 remains scored at `1.6059×`. H28's 128-CTA cooperative resident-boundary Stage A passed correctness, repeatability, zero-spill and residency, but its T=1/8/16/32 incremental costs were `19.168/32.176/42.944/68.144 us`, missing the fixed `3.21/3.45/2.59/2.69 us` ceilings by `5.97–25.33×`. Close the resident/global-handoff family before Stage B.
- **prefill_layer**: E04 remains scored at `1.3130×`; turn 1 remains weakest at `1.099×`. H30's four-warpgroup shared-X GEMM was `0.615×` the incumbent; H31 exposed only `77.856 us` / `1.0527×` of dual-stream overlap, projecting `+0.91%` score. Both routes are closed.

## Next round plan

1. **On resume, read `tools/h100/PROBES.md` and select the smallest useful next measurement.** Review the H25 MoE resource predicate and H27 BF16 overlap arithmetic without rewriting historical entries. Prefer evidence gain and expected score gain per engineering hour; do not infer overall top-10 requirements directly from individual problem cutoffs.
2. **Build a ready pool instead of waiting on one large harness.** Reuse `Probe`, first compile/launch one representative shape, then expand if justified. Commit reviewed independent manifests and pending entries; enqueue them with `ready_queue.py add`, then run the worker. Keep preparing the next diagnostic while H100 executes; preserve small stable gains for combination.
3. **Use the judge only after a local decision.** There is no score-ready candidate now. The project-wide rule is one official job per PT day, chosen only after H100 convergence and a credible >=2%-of-score opportunity.
4. **Per-problem backlogs remain authoritative.** Keep completed/refuted ideas and exact starting files there; keep this section limited to cross-problem sequencing.

## How we work

### Roles
- One **main session** coordinates: it assigns problems to agents, reviews their reports, relays cross-problem findings, commits shared files (`AGENTS.md`, `LEARNINGS.md`, `tools/`), keeps the status table current and pushes.
- One **agent per problem** works only inside its problem directory and commits it (see Git). It reports transferable findings to the main session; the main session alone integrates them into `LEARNINGS.md`. An agent edits a shared tool only after the main session explicitly assigns that change.
- Agents read other problems' files freely to reuse kernels; the decode/prefill layers are built from the component problems' kernels. During iteration, balance candidate implementation with small diagnostics/finite configuration comparisons rather than having every owner build a large new architecture at once. The coordinator maintains the reviewed ready pool and removes handoff blockers; the worker needs no per-run reapproval for already reviewed independent manifests.
- Freeze `tools/h100/run.sh`, `bench.py` and `gpu_lock.py` while any remote run is in flight. A shell may still be reading its script after the remote benchmark has printed, so a concurrent edit can turn a successful GPU run into a local wrapper `exit 2`. Check `status.sh` and get the running agent's acknowledgement before changing shared execution tools; commit those edits separately.
- Agent briefs must include this file's rules (or point to it), the problem's current state and next step, the check/submit budget, the H100 workspace name, and the final report format:
  - best judge result;
  - timeline of one-line conclusions;
  - gap with numbers;
  - next step;
  - judge jobs still queued.
- Keep one writer per path. Agents may read any problem, but only the assigned owner edits a problem directory during that experiment. The main session owns root files and shared tools. This makes path-limited commits reliable even though every agent sees the same worktree.
- The main session is the sole judge coordinator across machines. Pause the owner of a problem while `okc_submit.py` or `okc_archive.py` writes its `judge/`, `dev/versions/` or `EXPERIMENTS.md` paths. Another machine must pull the branch and confirm no in-flight job before sending anything.
- Before committing shared workflow code, run `python3 -m unittest discover -s tools/tests -v`, Python compilation, shell syntax checks and `git diff --check`. The regression suite is CPU-only and must never contact the H100 or judge.

### Experiment discipline (non-negotiable)
- Every run is an experiment with an entry in the problem's `EXPERIMENTS.md`, written as follows:
  - Hypothesis and Setting **before** running (exact command, file, configs, job id).
  - Save machine evidence immediately, then Result (numbers) and Analysis (what it means, keep/revert, next step) before that owner starts dependent work. A different independent queued experiment may execute while the preceding owner analyzes and commits its result.
  - `E` entries are judge runs, `H` entries H100 runs, numbered in order. Log failures too.
- No blind trial and error. Each run tests a stated hypothesis. A sweep is fine only to answer an explicit question ("is the gap configuration or structure?"), and its conclusion is recorded.
- Bound the problem first: measure the floor (read bandwidth or FLOP roofline under the judge's timing method, at the parallelism your kernel uses) and where your kernel sits against it, then pull the lever with the most headroom. Quantify a suspected bottleneck before building a fix. Twice we lost rounds by fixing an unmeasured guess (bf16 H04–H06, H10–H11).
- Real, upstreamable speedups only: no tampering with timing or the harness, no caching outputs, no lower precision than the rules allow. Lossless weight repacking/compression in `prepare()` is allowed and used.

### Probe stages and gate semantics
- Use `tools/h100/probe.py` and the short template in `tools/h100/ARCHITECTURE_GATE.md`. First compile/launch a representative shape on H100; Python syntax checks cannot validate CUDA. Only expand traffic/synchronization (Stage A), exact production core/overlap (Stage B), and full multi-shape evaluation as measurements justify them. Avoid building a full harness before the first device feedback.
- Separate **validity**, **diagnostics**, and **promotion**. Invalid addressing, numerical failure, unsafe graph replay or insufficient physical/cooperative capacity stop trustworthy timing. Compiler errors and probe defects invalidate that attempt; a corrected frozen version may run under a fresh H entry. Resource estimates (including padding, register counts and spills) are diagnostics unless tied to a demonstrated correctness, residency or performance constraint.
- A valid performance miss rejects the measured implementation. Close an entire family only when a necessary condition is convincingly falsified; record the scope and assumptions. A bounded follow-up/sweep may test a specific explanation. Preserve prior results and version/hash changes rather than changing a historical threshold to call a failed run a pass.
- Budget complete-candidate score effects from exact controls and load weights, but label measured values, theoretical lower bounds and predictions separately. Count each byte/work item once; sum only proven sequential components and explicitly model possible memory/compute overlap. A conservative sum of isolated components is not a rejection lower bound. An uncertain prediction warrants a smaller experiment or lower priority, not an automatic family ban.
- The >=2% policy is a full-candidate promotion filter, not an entry requirement for useful diagnostics or low-risk incremental gains. Preserve small stable winners and test combinations/in-layer effects. Passing a probe does not authorize changing the scored candidate or sending a judge job.

### Iterate on the H100, confirm on the judge
- The H100 mini-judge (`tools/h100/bench.py`) reproduces the judge's method and takes seconds; the judge queue takes 0.5–3 h. Develop and decide on the H100; use the judge only to confirm and to score.
- The judge is not a tuning loop. Search, paired A/B, correctness, scored-shape evaluation and candidate promotion happen on the H100 first. A judge job should answer one remaining architecture-transfer question or put an already H100-proven candidate on the board; never send a parameter sweep or an unverified current working file.
- Isolation: every call sets a globally unique `OKC_WS=<name>` for its problem/agent (there is deliberately no default). Each name gets a separate remote copy, mirrored with `--delete`. `run.sh` normalizes SSH aliases through `ssh -G` and serializes callers that resolve to the same user/hostname/port plus workspace on one local machine across rsync, execution and result copy-back. Different machines must still use different workspace names. Remote rsync and execution enter a physically validated workspace before operating, so path replacement cannot redirect `--delete`. **Invoke every command that can touch CUDA through `tools/h100/run.sh --lock ...`**, including `bench.py`; this outer lock is the auditable boundary. `bench.py` and scripts using `tools/h100/gpu_lock.py` also lock internally as defense in depth and become no-ops under the outer lock. Keep each locked run to a few minutes; split long sweeps. 80 GB of GPU memory is shared.
- Agents prepare code and preregister in parallel; GPU execution remains serialized. A committed pending H entry plus reviewed independent manifest can enter `ready_queue.py`. Enqueue freezes committed HEAD and whole-source/script hashes; later worktree edits do not affect that job. The common-Git SQLite queue allows one local worker; every execution still passes through the remote GPU lock.
- Keep several small independent diagnostics ready when possible. `ready_queue.py work` automatically drains the ready pool by priority/FIFO, immediately dispatching after copy-back. `work --watch` explicitly keeps the visible worker available until stopped; stop it and cancel ready jobs when pausing. Manual runs remain supported; keep at most one remote waiter and avoid launching a separate manual waiter alongside an already-dispatching worker. Dependent follow-ups require their own reviewed entry after the prerequisite result.
- Use `ready_queue.py status` for worker activity, ready/running counts, current stage and age. Transport records syncing/waiting/acquired/released/copy-back; shared probes add preparing/compiling/checking/benchmarking. Distinguish "developing; no ready experiment" from "running GPU benchmark". When empty, prepare the smallest unresolved measurement, not a burn loop or a redundant replay. Optimize useful decisions and validated score gains per hour, not synthetic GPU utilization.
- Export terminal evidence with `ready_queue.py export RUN_ID` into `<problem>/dev/results/<H-id>/`, fill the result entry, and commit the problem. Ordinary experimental failures permit the next independent job; interruption/SSH-255 leaves an unresolved running record and stops dispatch. Confirm remote state before `resolve`; never auto-retry an ambiguous run. See `tools/h100/PROBES.md` for commands, manifests and recovery.
- The node is preemptible. Code lives here and is copied over on every call. Write result files under `h100_out/` (copied back to `h100_out/$OKC_WS/`) and record results in `EXPERIMENTS.md` immediately.
- An SSH host-key mismatch is a security stop, not an ordinary preemption retry. Do not disable `StrictHostKeyChecking`, delete `known_hosts`, accept the replacement key, or route around `run.sh`. Report the endpoint, old key location/type and new fingerprint immediately; keep preparing off-GPU work while the coordinator verifies the replacement out of band. After explicit confirmation, update only that endpoint's entry and run one exact versioned revalidation before resuming the one-deep queue.
- On a resumed or replaced node, first re-run one exact, versioned best candidate end to end. Record its SHA-256 and require it to reproduce the prior score within a pre-registered tolerance before changing `submission.py`; this distinguishes machine drift from a code change.
- H100 vs H200: the H200 has 1.43× the bandwidth at the same instruction rate. Rankings of memory-bound configurations carry over; instruction-heavy kernels (weight decode/unpack) may gain less on the H200. That is what judge checks calibrate.

### Judge budget (project-wide daily confirmation)
- The platform allows 10–20 checks and 10 scored runs per problem per day (reset 00:00 UTC = 17:00 PT); `okc problems --json` shows what is left. Our stricter operating rule is **at most one official judge job total across the project per PT calendar day, and at most one in flight**. Spend it only after the day's H100 work has converged on the strongest evidence-backed candidate. An exception requires an explicit user instruction; the normal workflow never uses the official queue for exploration.
- Submit (`okc submit`) a candidate that passed `bench.py --tests --scored` on the H100 and beats the problem's current best there by ≥ 2%. A scored run both confirms and scores. Use `okc check` only for calibration questions (does an H100 gain hold on the H200?).
- Submitted code must be hardcoded: no tuning inside `prepare()` or at import. Identical code returns the earlier result.
- **Send every judge job through `python3 tools/okc_submit.py <problem> <check|submit> <entry>`**, never `okc` directly. Write the `## <entry> — ...` entry (hypothesis, setting) first. The tool:
  - enforces its legacy per-problem three-job/UTC budget; the coordinator must additionally enforce the stricter project-wide one-job/PT policy above (the wrapper's budget has not yet been migrated);
  - copies the exact file to `<problem>/dev/versions/<entry>.py`;
  - sends it and logs the job id, snapshot path and hash in `<problem>/judge/SUBMITTED.md`;
  - commits the snapshot, ledger and pre-registered `EXPERIMENTS.md` entry at once.
  This exists because decode_layer E03/E04 lost their code: it was neither snapshotted nor committed before `submission.py` moved on.
- After jobs finish, run `python3 tools/okc_archive.py` and fill the E entries. Before every judge job, check `okc jobs`: a cancelled local command may already have queued one.
- Use a fresh entry id whose section contains `- Result: pending.` Historical submissions predate `SUBMITTED.md`; never reuse one of their E/S ids. The tool rejects finalized entries, path escapes, wrong problem markers, duplicate ledger rows and concurrent same-problem sends, and it submits the hashed snapshot rather than the mutable working file.
- The submit tool writes a durable intent in the repository's common Git directory before contacting the judge. If the connection drops after acceptance, rerun the exact same command from the recorded originating worktree: it reconciles the new job from `okc jobs`, writes the ledger and commits without sending twice. Recovery accepts only a matching mode and a bounded acceptance-time window. If reconciliation is ambiguous, it fails closed and tells the coordinator to inspect jobs; never delete that intent merely to make the command proceed.

### Git
- Branch `okc-optimization`; remote is private.
- **Commit at the end of every experiment, not at checkpoints.** Each agent commits its own problem directory right after writing an entry's result: code + its log entry together, as a path-limited commit, e.g. `git add muse_x/EXPERIMENTS.md muse_x/submission.py muse_x/dev && git commit -m "..." -- muse_x/EXPERIMENTS.md muse_x/submission.py muse_x/dev`. Path-limited commits leave other agents' uncommitted work alone; if git reports `index.lock`, wait a second and retry.
  - The message says what changed and the result, and ends with the attribution line `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.
  - Never `git add -A`, never commit other problems' files.
- The main session commits shared files and pushes (`git push origin okc-optimization`) at least after every review and before a pause, so another machine can resume from GitHub.
- Everything needed to resume must be tracked: logs, judge archives and ledgers, dev scripts, version snapshots. `.scratch/` is for throwaway files only; anything an entry refers to belongs in `dev/`.

## Tools

### H100 (`tools/h100/`)
- `PROBES.md`: quick-start and semantics for shared probes, frozen ready manifests, worker status, pause/recovery and evidence export. New probes should reuse `probe.py` (NVRTC compilation, current-stream launch, resource diagnostics, paired raw timings, structured errors/results) and `probe_events.py` rather than copy large harnesses. Legacy probes need not be rewritten to continue working.
- `run.sh --lock <cmd>`: serializes the full same-workspace lifecycle locally, mirrors the repo to `~/okc-ws/$OKC_WS`, runs `<cmd>` there from the repo root under the shared remote GPU lock in `~/okc-venv`, then copies `h100_out/` back. `--lock` is required for every CUDA-capable command. The wrappers preserve argument boundaries (including Python `-c` and values containing spaces), record the live owner and clear it on exit. The venv matches the judge: torch 2.14.1+cu130, triton 3.8.0, SGLang at the baselines' commit `a55ab7d`, sglang-kernel 0.4.9, flashinfer 0.7.0.post1, deep_gemm, cutlass DSL 4.8.0, CuPy 14.2, so every `baseline.py` runs.
- Set `OKC_H100_IDENTITY=/path/to/key` when the node uses a non-default SSH identity. This is preferable to a session-local `ssh-agent`, because every agent and resumed shell gets the same explicit transport configuration.
- `bench.py <problem> [--file F] [--tests] [--scored] [--case 'k=v,...'] [--no-time]`: the mini-judge.
  - `--file` and `--baseline` are relative to `<problem>/`, not the repository root. For example use `--file dev/versions/e04.py`, not `--file muse_x/dev/versions/e04.py`.
  - Checks every case with the problem's `check_implementation` (calls `reference.collect()` and `case_fields()` when defined).
  - Times CUDA-graph replays of the submission and `baseline.py` like the judge: cold L2 before each replay (reading a buffer larger than L2), replay overhead subtracted, speedup as the median of paired ratios.
  - Prints per-load and geometric-mean speedups from TASK.md's table.
  - It is not fully judge-input-matched for the two layer problems: raw public case dictionaries omit the routing targets consumed by `weights_fields`, and the judge combines public case seeds with a per-run seed. Exact archived floors let us recover decode `router_distinct` and prefill `router_load`, but not either problem's complete target pair. Decode H26 measured a 19-second proxy search and >5% route-count movement; prefill H27 used the recoverable load-only target and is still explicitly partial. Use problem probes and a second router seed for MoE-heavy sub-percent decisions; never label plain `bench.py` or a one-axis target search as exact judge routing.
- `gpu_lock.py`: `with gpu_lock(label): ...`; no-op under `run.sh --lock`; reports the holder while waiting.
- Lock and owner metadata must be private regular single-link files owned by the remote user (`0600`). A host created by an older workflow may have `/tmp/okc_gpu.lock` at `0664`; first verify its uid/type/link count and that no process holds it, then tighten it to `0600`. Never delete or replace a live lock path to bypass this fail-closed check.
- `status.sh`: lock owner, GPU processes and memory, workspaces.
- `setup.sh`: rebuilds the venv on a fresh Ubuntu 24.04 node with a CUDA 13 driver (~10 min).
- Calibration: bf16_proj E05 measured 1.151× on the H100 vs 1.1675× on the judge; per-shape speedups agree within a few percent.

### CPU interpreter (`tools/interp/`)
- `tools/interp/run.sh <problem> [--file F] --case 'k=v,...'` runs Triton kernels under `TRITON_INTERPRET=1` on this machine (Docker image `okc-interp`, judge's torch/triton versions). GPU-only imports are stubs that raise if called.
- It patches a Triton 3.8 interpreter bug: bf16 `tl.dot` multiplied raw uint16 bits.
- It catches indexing/mask/layout/reduction-logic bugs. It does not catch races, shared-memory limits, compiler errors or speed. Its fp32→bf16 casts truncate, so expect ~4e-3 error on bf16 outputs.
- Mostly superseded by the H100, but useful when the node is gone.

### Judge submission (`tools/okc_submit.py`)
- `python3 tools/okc_submit.py <problem> <check|submit> <entry> [--file F] [--force]`: budget check, immutable/atomic snapshot to `dev/versions/<entry>.py`, durable pre-send intent, send/reconcile, ledger `judge/SUBMITTED.md`, commit. Per-problem submit locks live in the common Git directory so linked worktrees cannot race. `--force` bypasses the budget; justify it in the entry.

### Judge archive (`tools/okc_archive.py`)
- `python3 tools/okc_archive.py` stores every terminal job as `<problem>/judge/<job>.json` (profiler spam stripped) and rewrites `<problem>/judge/INDEX.md`.
- `python3 tools/okc_archive.py <job.json>` prints that job's per-shape summary.

### Workflow regression tests (`tools/tests/`)
- `python3 -m unittest discover -s tools/tests -v`: hermetic tests for H100 lock lifetime, signal handling, workspace containment, judge intent recovery, immutable snapshots and archive input validation. They use temporary files/directories, mocked external services and real temporary Git repositories; they never contact the H100 or judge.

## Things everyone should know

From `LEARNINGS.md`; read the full file.

### Judge and environment
- The judge has torch 2.14.1+cu130, triton 3.8.0, CuPy 14.2, flashinfer, cutlass DSL, deep_gemm, sgl_kernel; no vllm.
- The H200 L2 is ~60 MB. Each check run is limited to 10 minutes; `prepare()` up to 300 s, untimed.
- CuPy `RawModule` (NVRTC, in-process, no headers needed) works on the judge, inside CUDA graphs, and passes the static checks.
- `log_tail` keeps ~11 KB of your prints, so `prepare()` can serve as an on-judge benchmark harness.
- Shared `/tmp` on this Mac: name temp files per problem. Never name a script after a Python package; `dev/h11.py` shadowed `h11` and broke SGLang's import.

### Kernel techniques
- Split-K: an atomic accumulate into an always-zero workspace, with the last CTA copying out and re-zeroing, beats a last-CTA re-read of partials (bf16 E04: router 13 → 6.5 µs).
- Streaming weights at small m: Triton with tile-contiguous repacked weights reaches the read floor. A pure read's speed depends on CTA count below ~512 CTAs, so compare kernels against a floor measured at the same parallelism.
- Weight bytes are the remaining lever at the floor. BF16 weights from N(0, 1/k) have ~1.6 bits of exponent entropy, so a 12-bit code (low byte + sign/3-bit window code, ~1e-4 escapes corrected exactly) is lossless and saves 25%.
  - Decode it in CUDA, straight into `mma` A-fragment registers (`LOP3`/`IADD`/`PRMT`, ~1.75 instr/weight). In Triton the layout conversions cost more than the bytes saved (bf16 H11).
- With a per-lane global B-fragment read, L1 request throughput becomes the bottleneck at larger m. Permute k in the prepacked weights so each lane's activations are one contiguous 16-byte load (bf16 H12).
- WGMMA from NVRTC works with `-arch=sm_90a` (prefill `dev/wgmma_t1.py`), but a matched primitive win is insufficient: H22/H17 show that only a pipelined, multi-tile schedule that beats the production incumbent on the exact routed shape is worth integrating.
- Triton `inline_asm_elementwise` with `pack > 1` depends on Triton's register layout and can silently read wrong bytes (prefill E01).
- PDL (programmatic dependent launch) saves ~0.5 µs per kernel boundary at best. `.ca` (L1-caching) `cp.async` beats `.cg` when blocks on an SM share activation rows (moe H07).

## Preferences of the user (Lei Liu)
- Converse in Chinese; code, logs and commit messages in English.
- Wants hypothesis-driven work with every result logged and analyzed; wants to be told plainly when something failed or an earlier conclusion was wrong.
- Wants nothing left behind uncommitted, so work can resume from GitHub on another machine or account.
- Allows scored submissions without asking, within the budget above; aims for top leaderboard ranks without gaming the judge.
