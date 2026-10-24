# Open Kernel Challenge workspace

Our entries for the [Open Kernel Challenge](https://openkernelchallenge.dev): five kernel problems from serving Muse Spark Open on 8×H200, each scored as a geometric-mean speedup over SGLang's kernels on the judge's H200. This file is the single entry point: how to resume on a new machine, where things stand, how we work, and the tools. Read it fully before doing anything.

## Resuming on a new machine

1. `git clone https://github.com/LeiLiu8102/open-ksernel-challenge.git && cd open-ksernel-challenge` (private repo; `okc-optimization` is the default and only working branch — `main` is just the pristine `okc init` scaffold, kept for reference, not used).
2. Install `okc` (https://openkernelchallenge.dev/#get-started) and run `okc login` yourself: accepting the rules is a person's step, an agent cannot do it. Team `LeiLiu8102`. The CLI lands in `~/.okc/bin/okc`.
3. H100 access: `ssh lei1liu@89.169.109.237` (rented from Nebius, preemptible). Add this machine's SSH key to it. If the authorized key is not a default SSH identity, set `export OKC_H100_IDENTITY="$HOME/.ssh/<key>"`; `run.sh` and `status.sh` pass it to both SSH and rsync. On first use, run an interactive `ssh -i "$OKC_H100_IDENTITY" "$OKC_H100" true` once and verify/accept the host key. If the node is gone, provision a new one and run `ssh <host> 'sh -s' < tools/h100/setup.sh`, then `export OKC_H100=user@host`.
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
tools/h100/          H100 workflow: run.sh, bench.py (mini-judge), gpu_lock.py, status.sh, setup.sh
tools/interp/        CPU Triton-interpreter harness (Docker)
tools/okc_submit.py  send code to the judge (budget, snapshot, ledger, commit)
tools/okc_archive.py archive judge results into <problem>/judge/
h100_out/            files copied back from the H100 (git-ignored)
```

## Status (2026-10-24 ~00:30 PT, paused for review)

Speedups are geometric means over loads vs SGLang. "H100" is our mini-judge on the H100 (runs ~1–4% below the H200 judge for bf16_proj; unknown for the others until their queued checks report).

| Problem | Judge best (job) | On the board | H100, current `submission.py` | Leader | Queued at pause |
|---|---|---|---|---|---|
| muse_bf16_proj | check 1.2024× (`6f6c3be5`) | 1.1671×, rank 360 (`d9252f69`) | 1.2209× (E09) | 1.508× | E08 `bdebee83`, E09 `7a3e5915` (both scored) |
| muse_attention_decode | check 1.2397× (`a9c94526`) | no | 1.628× (H08) | 2.726× | E03 check `c1c6353a`, S01 scored `9cf3b07c` |
| muse_moe_w4a16 | check 1.2019× (`f98a3ea8`) | no | 1.648× (`dev/versions/submission_e04.py`) | 2.349× | E02 `f1e89fa6`, E03 `39776739`, S01 scored `2d083f98` |
| muse_decode_layer | check 1.0760× (`4460efa1`, E03) | no | 1.570× (H19) | 2.101× | checks E04–E07 (`2fafa7af`, `e67c0767`, `3a07d245`, `c96be557`) |
| muse_prefill_layer | ~1.00× (fast path off) | no | 1.287× (H14) | 1.745× | checks E02–E04 (`4753dd8e`, `b8ddb838`, `cbedc208`) |

### Judge jobs still queued at the pause

Every one has an entry in its problem's `EXPERIMENTS.md` (Result: pending). When they finish, run `python3 tools/okc_archive.py` and fill the entry from `<problem>/judge/<job>.json`.

| Problem | Job | Mode | Entry | Exact code |
|---|---|---|---|---|
| bf16_proj | `bdebee8305da4302` | scored | E08 | `dev/versions/e08.py` |
| bf16_proj | `7a3e5915e20b4c9e` | scored | E09 | `dev/versions/e09.py` (= `submission.py`) |
| attention_decode | `c1c6353aa3a249d5` | check | E03 | `dev/versions/e03.py` |
| attention_decode | `9cf3b07c6b4f4bcb` | scored | S01 | `dev/versions/e02_hard.py` |
| moe_w4a16 | `f1e89fa67ff3415b` | check | E02 | `dev/versions/submission_e02.py` |
| moe_w4a16 | `39776739326444b3` | check | E03 | `dev/versions/submission_e03.py` |
| moe_w4a16 | `2d083f98fea34f1d` | scored | S01 | `dev/versions/submission_e01.py` |
| decode_layer | `2fafa7af24c54d97` | check | E04 | not preserved (see E03's note) |
| decode_layer | `e67c0767f5b64415` | check | E05 | `dev/versions/submission_e05.py` |
| decode_layer | `3a07d245fd774fea` | check | E06 | `dev/versions/submission_e06.py` |
| decode_layer | `c96be557b7d04de0` | check | E07 | `dev/versions/submission_e07.py` |
| prefill_layer | `4753dd8eaa964c47` | check | E02 | `dev/versions/e02_submission.py` |
| prefill_layer | `b8ddb838d9334261` | check | E03 | `dev/versions/e03_submission.py` |
| prefill_layer | `cbedc208da8849ff` | check | E04 | `dev/versions/e04_submission.py` |

### Per-problem backlogs

Each problem's `EXPERIMENTS.md` starts with a **Backlog** section. It lists every open idea with its evidence, expected gain and starting files, plus a "tried and rejected" list. Read it before planning; keep it current (mark items done/refuted with the deciding entry, add new ideas there, not here). One-line summaries:

- **bf16_proj**: streaming shapes at the read floor. Lossless 12-bit compressed CUDA kernel wins at m ≤ 16; m = 32 needs pipelined x; m ≥ 128 needs wgmma.
- **attention_decode**: verify-full is the weakest (softmax-bound in Triton); sliding shapes are latency-bound.
- **moe_w4a16**: bs8–32 at ~88% of the read ceiling; bs1 and bs256 at ~60%; H200 instruction-boundedness unverified.
- **decode_layer**: assembled from the component kernels; gains come from syncing them in plus glue fusion.
- **prefill_layer**: MoE is 65–70% of the time; the next step is the wgmma expert kernel.

## Next round plan (proposal, pending the user's decision)

1. **Land every problem on the board first.** Each agent re-verifies its current `submission.py` with `bench.py --tests --scored` on the H100, then submits it within the judge budget. Expected from H100 numbers: attention ~1.6×, moe ~1.6×, decode_layer ~1.5×, prefill ~1.25×, bf16 ~1.2×. Confirm the H100→H200 transfer for decode-heavy kernels (moe unpack, bf16 12-bit decode) along the way.
2. **A shared Hopper wgmma GEMM component.** Suggested owner: the prefill agent; it has already proven the risky parts.
   - Why. Four problems stall on large-batch GEMMs built on `mma.sync`, far from the hardware:
     - bf16_proj m = 128/256 is cuBLAS-level (verify16/32 loads only ~1.08–1.11×). Triton cannot beat cuBLAS there (E02, E07, H02).
     - moe_w4a16 bs256 reaches 61% of its read ceiling: weights are re-unpacked per 16-token chunk.
     - prefill_layer's small-expert CUDA path runs at ~207 TFLOP/s, and ncu says it is `mma.sync`-bound.
     - decode_layer at T = 128–256 takes 340 µs vs a ~200 µs read floor for its experts, plus dense projections on cuBLAS.
   - What:
     - A CUDA (CuPy NVRTC, `-arch=sm_90a`) GEMM building block: wgmma m64nNk16 with FP32 accumulation, B (activations) through TMA/`cp.async` into swizzled shared memory, multi-stage pipeline.
     - A (weights) from registers, after a pluggable decode: BF16 passthrough, bf16_proj's lossless 12-bit code, NVFP4 with E4M3 block scales.
     - Grouped (per-expert) and plain variants, split-K with the atomic reduction.
     - Lives in a shared place (e.g. `tools/kernels/`); each problem copies or syncs it in, since a submission must be one file.
   - Starting points:
     - `muse_prefill_layer/dev/wgmma_t1.py`: wgmma with A from registers and the 128-byte-swizzle B descriptor, bit-exact vs torch.
     - `muse_prefill_layer/dev/versions/h18_wgmma_draft_submission.py`: the expert kernel draft.
     - `LEARNINGS.md` wgmma entry; bf16 `dev/mma_gemv.py` (decode, k-permutation, escapes); moe `submission.py` (NVFP4 unpack).
   - First milestone: a standalone wgmma GEMM that beats cuBLAS on bf16_proj's `pooler`/`unpooler` at m = 128 on the H100 (cuBLAS ~24.9 µs vs a ~19.7 µs read floor). Then each consumer integrates it.
3. **Per-problem backlogs**: the P1 items in each problem's `EXPERIMENTS.md` Backlog (bf16 B1, attention A1–A2, moe M1, decode_layer D1–D2, prefill P1–P2).

## How we work

### Roles
- One **main session** coordinates: it assigns problems to agents, reviews their reports, relays cross-problem findings, commits shared files (`AGENTS.md`, `LEARNINGS.md`, `tools/`), keeps the status table current and pushes.
- One **agent per problem** works only inside its problem directory and commits it (see Git), plus appending to `LEARNINGS.md` and careful, announced edits to shared tools.
- Agents read other problems' files freely to reuse kernels; the decode/prefill layers are built from the component problems' kernels.
- Freeze `tools/h100/run.sh`, `bench.py` and `gpu_lock.py` while any remote run is in flight. A shell may still be reading its script after the remote benchmark has printed, so a concurrent edit can turn a successful GPU run into a local wrapper `exit 2`. Check `status.sh` and get the running agent's acknowledgement before changing shared execution tools; commit those edits separately.
- Agent briefs must include this file's rules (or point to it), the problem's current state and next step, the check/submit budget, the H100 workspace name, and the final report format:
  - best judge result;
  - timeline of one-line conclusions;
  - gap with numbers;
  - next step;
  - judge jobs still queued.

### Experiment discipline (non-negotiable)
- Every run is an experiment with an entry in the problem's `EXPERIMENTS.md`, written as follows:
  - Hypothesis and Setting **before** running (exact command, file, configs, job id).
  - Result (numbers) and Analysis (what it means, keep/revert, next step) **right after**, before starting anything else.
  - `E` entries are judge runs, `H` entries H100 runs, numbered in order. Log failures too.
- No blind trial and error. Each run tests a stated hypothesis. A sweep is fine only to answer an explicit question ("is the gap configuration or structure?"), and its conclusion is recorded.
- Bound the problem first: measure the floor (read bandwidth or FLOP roofline under the judge's timing method, at the parallelism your kernel uses) and where your kernel sits against it, then pull the lever with the most headroom. Quantify a suspected bottleneck before building a fix. Twice we lost rounds by fixing an unmeasured guess (bf16 H04–H06, H10–H11).
- Real, upstreamable speedups only: no tampering with timing or the harness, no caching outputs, no lower precision than the rules allow. Lossless weight repacking/compression in `prepare()` is allowed and used.

### Iterate on the H100, confirm on the judge
- The H100 mini-judge (`tools/h100/bench.py`) reproduces the judge's method and takes seconds; the judge queue takes 0.5–3 h. Develop and decide on the H100; use the judge only to confirm and to score.
- The judge is not a tuning loop. Search, paired A/B, correctness, scored-shape evaluation and candidate promotion happen on the H100 first. A judge job should answer one remaining architecture-transfer question or put an already H100-proven candidate on the board; never send a parameter sweep or an unverified current working file.
- Isolation: each problem/agent uses its own workspace `OKC_WS=<name>` (separate remote copy of the repo, mirrored with `--delete`). Anything that runs on the GPU (timing, correctness checks, Triton/NVRTC compiles that launch kernels) holds the GPU lock: `bench.py` does; use `tools/h100/gpu_lock.py` in your scripts, or `run.sh --lock`. Keep each locked run to a few minutes; split long sweeps. 80 GB of GPU memory is shared.
- Agents may prepare code and pre-register experiments in parallel, but GPU work is deliberately serialized by the lock. Stage the script and hypothesis before joining the lock queue, then release the GPU before analyzing and writing the result.
- The node is preemptible. Code lives here and is copied over on every call. Write result files under `h100_out/` (copied back to `h100_out/$OKC_WS/`) and record results in `EXPERIMENTS.md` immediately.
- On a resumed or replaced node, first re-run one exact, versioned best candidate end to end. Record its SHA-256 and require it to reproduce the prior score within a pre-registered tolerance before changing `submission.py`; this distinguishes machine drift from a code change.
- H100 vs H200: the H200 has 1.43× the bandwidth at the same instruction rate. Rankings of memory-bound configurations carry over; instruction-heavy kernels (weight decode/unpack) may gain less on the H200. That is what judge checks calibrate.

### Judge budget (per problem, per day)
- The platform allows 10–20 checks and 10 scored runs per problem per day (reset 00:00 UTC = 17:00 PT); `okc problems --json` shows what is left. We cap ourselves at **at most 3 judge jobs per problem per day, at most one in flight**, because the queue makes more of them pointless.
- Submit (`okc submit`) a candidate that passed `bench.py --tests --scored` on the H100 and beats the problem's current best there by ≥ 2%. A scored run both confirms and scores. Use `okc check` only for calibration questions (does an H100 gain hold on the H200?).
- Submitted code must be hardcoded: no tuning inside `prepare()` or at import. Identical code returns the earlier result.
- **Send every judge job through `python3 tools/okc_submit.py <problem> <check|submit> <entry>`**, never `okc` directly. Write the `## <entry> — ...` entry (hypothesis, setting) first. The tool:
  - enforces the budget above;
  - copies the exact file to `<problem>/dev/versions/<entry>.py`;
  - sends it and logs the job id, snapshot path and hash in `<problem>/judge/SUBMITTED.md`;
  - commits the snapshot and the ledger at once.
  This exists because decode_layer E03/E04 lost their code: it was neither snapshotted nor committed before `submission.py` moved on.
- After jobs finish, run `python3 tools/okc_archive.py` and fill the E entries. Before every judge job, check `okc jobs`: a cancelled local command may already have queued one.

### Git
- Branch `okc-optimization`; remote is private.
- **Commit at the end of every experiment, not at checkpoints.** Each agent commits its own problem directory right after writing an entry's result: code + its log entry together, as a path-limited commit, e.g. `git add muse_x/EXPERIMENTS.md muse_x/submission.py muse_x/dev && git commit -m "..." -- muse_x/EXPERIMENTS.md muse_x/submission.py muse_x/dev`. Path-limited commits leave other agents' uncommitted work alone; if git reports `index.lock`, wait a second and retry.
  - The message says what changed and the result, and ends with the attribution line `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.
  - Never `git add -A`, never commit other problems' files.
- The main session commits shared files and pushes (`git push origin okc-optimization`) at least after every review and before a pause, so another machine can resume from GitHub.
- Everything needed to resume must be tracked: logs, judge archives and ledgers, dev scripts, version snapshots. `.scratch/` is for throwaway files only; anything an entry refers to belongs in `dev/`.

## Tools

### H100 (`tools/h100/`)
- `run.sh [--lock] <cmd>`: mirrors the repo to `~/okc-ws/$OKC_WS` on the H100 and runs `<cmd>` there from the repo root, in `~/okc-venv`, then copies `h100_out/` back. The venv matches the judge: torch 2.14.1+cu130, triton 3.8.0, SGLang at the baselines' commit `a55ab7d`, sglang-kernel 0.4.9, flashinfer 0.7.0.post1, deep_gemm, cutlass DSL 4.8.0, CuPy 14.2, so every `baseline.py` runs.
- Set `OKC_H100_IDENTITY=/path/to/key` when the node uses a non-default SSH identity. This is preferable to a session-local `ssh-agent`, because every agent and resumed shell gets the same explicit transport configuration.
- `bench.py <problem> [--file F] [--tests] [--scored] [--case 'k=v,...'] [--no-time]`: the mini-judge.
  - `--file` and `--baseline` are relative to `<problem>/`, not the repository root. For example use `--file dev/versions/e04.py`, not `--file muse_x/dev/versions/e04.py`.
  - Checks every case with the problem's `check_implementation` (calls `reference.collect()` and `case_fields()` when defined).
  - Times CUDA-graph replays of the submission and `baseline.py` like the judge: cold L2 before each replay (reading a buffer larger than L2), replay overhead subtracted, speedup as the median of paired ratios.
  - Prints per-load and geometric-mean speedups from TASK.md's table.
  - Judge-side steps it does not replicate: `weights_fields` (the layer problems' router-seed search). Problems needing them add their own probe scripts in `dev/`.
- `gpu_lock.py`: `with gpu_lock(label): ...`; no-op under `run.sh --lock`; reports the holder while waiting.
- `status.sh`: lock owner, GPU processes and memory, workspaces.
- `setup.sh`: rebuilds the venv on a fresh Ubuntu 24.04 node with a CUDA 13 driver (~10 min).
- Calibration: bf16_proj E05 measured 1.151× on the H100 vs 1.1675× on the judge; per-shape speedups agree within a few percent.

### CPU interpreter (`tools/interp/`)
- `tools/interp/run.sh <problem> [--file F] --case 'k=v,...'` runs Triton kernels under `TRITON_INTERPRET=1` on this machine (Docker image `okc-interp`, judge's torch/triton versions). GPU-only imports are stubs that raise if called.
- It patches a Triton 3.8 interpreter bug: bf16 `tl.dot` multiplied raw uint16 bits.
- It catches indexing/mask/layout/reduction-logic bugs. It does not catch races, shared-memory limits, compiler errors or speed. Its fp32→bf16 casts truncate, so expect ~4e-3 error on bf16 outputs.
- Mostly superseded by the H100, but useful when the node is gone.

### Judge submission (`tools/okc_submit.py`)
- `python3 tools/okc_submit.py <problem> <check|submit> <entry> [--file F] [--force]`: budget check, snapshot to `dev/versions/<entry>.py`, send, ledger `judge/SUBMITTED.md`, commit. `--force` bypasses the budget; justify it in the entry.

### Judge archive (`tools/okc_archive.py`)
- `python3 tools/okc_archive.py` stores every finished job as `<problem>/judge/<job>.json` (profiler spam stripped) and rewrites `<problem>/judge/INDEX.md`.
- `python3 tools/okc_archive.py <job.json>` prints that job's per-shape summary.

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
- `mma.sync` kernels plateau well below wgmma for large batches (prefill, moe). wgmma from NVRTC works with `-arch=sm_90a` (prefill `dev/wgmma_t1.py`).
- Triton `inline_asm_elementwise` with `pack > 1` depends on Triton's register layout and can silently read wrong bytes (prefill E01).
- PDL (programmatic dependent launch) saves ~0.5 µs per kernel boundary at best. `.ca` (L1-caching) `cp.async` beats `.cg` when blocks on an SM share activation rows (moe H07).

## Preferences of the user (Lei Liu)
- Converse in Chinese; code, logs and commit messages in English.
- Wants hypothesis-driven work with every result logged and analyzed; wants to be told plainly when something failed or an earlier conclusion was wrong.
- Wants nothing left behind uncommitted, so work can resume from GitHub on another machine or account.
- Allows scored submissions without asking, within the budget above; aims for top leaderboard ranks without gaming the judge.
