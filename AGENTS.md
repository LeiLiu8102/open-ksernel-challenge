# Open Kernel Challenge workspace

Our entries for the [Open Kernel Challenge](https://openkernelchallenge.dev): five kernel problems from serving Muse Spark Open on 8×H200, each scored as a geometric-mean speedup over SGLang's kernels on the judge's H200. This file is the single entry point: how to resume on a new machine, where things stand, how we work, and the tools. Read it fully before doing anything.

## Resuming on a new machine

1. `git clone https://github.com/LeiLiu8102/open-ksernel-challenge.git && cd open-ksernel-challenge && git checkout okc-optimization` (private repo; all work is on this branch).
2. Install `okc` (https://openkernelchallenge.dev/#get-started) and run `okc login` yourself: accepting the rules is a person's step, an agent cannot do it. Team `LeiLiu8102`. The CLI lands in `~/.okc/bin/okc`.
3. H100 access: `ssh lei1liu@89.169.112.153` (rented from Nebius, preemptible). Add this machine's SSH key to it. If the node is gone, provision a new one and run `ssh <host> 'sh -s' < tools/h100/setup.sh`, then `export OKC_H100=user@host`.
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
  EXPERIMENTS.md     every experiment, E (judge) and H (H100) entries, in order
  judge/             archived judge results: <job>.json + INDEX.md (tools/okc_archive.py)
  dev/               tracked dev scripts and probes; dev/versions/ = snapshots of checked/submitted code
  .scratch/          throwaway files only (git-ignored)
tools/h100/          H100 workflow: run.sh, bench.py (mini-judge), gpu_lock.py, status.sh, setup.sh
tools/interp/        CPU Triton-interpreter harness (Docker)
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

### Where each problem's gap is and what to do next

Details at the end of each problem's `EXPERIMENTS.md`.

- **bf16_proj** (dense projections, m = 1…256). The streaming shapes sit at the read-bandwidth floor. A lossless 12-bit weight code in a CUDA GEMV-MMA kernel (`dev/mma_gemv.py`, k-permuted fragments, CuPy NVRTC) wins at m ≤ 16 (H12/H13).
  - Next: hardcode H12/H13's m ≤ 16 winners and the k-permuted router kernel (`~+2–4%`). m = 32 needs x streamed in chunks through shared memory, with warps in lockstep.
  - verify16/32 (m = 128/256) are still cuBLAS-level: this needs a Hopper wgmma/TMA GEMM.
- **attention_decode** (gated attention, FP8 page-size-1 KV). Fused Triton split-KV kernels. Verify-full is the weakest (`1.16–1.17×`, bound by Triton's softmax arithmetic).
  - Next: split verify's 64 query rows over two 32-row programs, then a CUDA kernel for verify-full.
- **moe_w4a16** (NVFP4 routed experts). CUDA grouped GEMMs via NVRTC, merged GEMM1+GEMM2. bs8–32 run at ~88% of the read ceiling; bs1 at 60%, bs256 at 61% (weights re-unpacked per 16-token chunk).
  - Next: calibrate on the H200 (unpack may be instruction-bound there), then bs256 tile reuse / wgmma.
- **decode_layer** (whole decoder layer). Integrates the other four problems' kernels (`dev/sync_*.py` copies them in) plus fused glue and side-stream router GEMVs.
  - Next: confirm H19 on the judge and submit; then pull improvements from the component problems.
- **prefill_layer** (whole layer at 753–16K tokens). MoE is 65–70% of the time. Per-expert hybrid: grouped BF16 GEMM for heavy experts, CUDA W4A16 kernel for the rest.
  - Next: finish the Hopper wgmma expert kernel (`dev/versions/h18_wgmma_draft_submission.py`, the risky parts proven in `dev/wgmma_t1.py`).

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
3. **Per-problem next steps** as listed above (bf16 m ≤ 16 hardcoding and router kernel; attention verify-full; moe bs1/bs256; decode_layer sync; prefill wgmma experts, which overlaps with item 2).

## How we work

### Roles
- One **main session** coordinates: it assigns problems to agents, reviews their reports, relays cross-problem findings, and owns git commits and the status table above.
- One **agent per problem** works only inside its problem directory, plus appending to `LEARNINGS.md` and careful, announced edits to shared tools.
- Agents read other problems' files freely to reuse kernels; the decode/prefill layers are built from the component problems' kernels.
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
- Isolation: each problem/agent uses its own workspace `OKC_WS=<name>` (separate remote copy of the repo, mirrored with `--delete`). Anything that runs on the GPU (timing, correctness checks, Triton/NVRTC compiles that launch kernels) holds the GPU lock: `bench.py` does; use `tools/h100/gpu_lock.py` in your scripts, or `run.sh --lock`. Keep each locked run to a few minutes; split long sweeps. 80 GB of GPU memory is shared.
- The node is preemptible. Code lives here and is copied over on every call. Write result files under `h100_out/` (copied back to `h100_out/$OKC_WS/`) and record results in `EXPERIMENTS.md` immediately.
- H100 vs H200: the H200 has 1.43× the bandwidth at the same instruction rate. Rankings of memory-bound configurations carry over; instruction-heavy kernels (weight decode/unpack) may gain less on the H200. That is what judge checks calibrate.

### Judge budget (per problem, per day)
- The platform allows 10–20 checks and 10 scored runs per problem per day (reset 00:00 UTC = 17:00 PT); `okc problems --json` shows what is left. We cap ourselves at **at most 3 judge jobs per problem per day, at most one in flight**, because the queue makes more of them pointless.
- Submit (`okc submit`) a candidate that passed `bench.py --tests --scored` on the H100 and beats the problem's current best there by ≥ 2%. A scored run both confirms and scores. Use `okc check` only for calibration questions (does an H100 gain hold on the H200?).
- Submitted code must be hardcoded: no tuning inside `prepare()` or at import. Save the exact file to `dev/versions/` and log an E entry before submitting. The entry must name the job id and the snapshot path; decode_layer E03/E04 lost their code because this wasn't done. Identical code returns the earlier result.
- After jobs finish, run `python3 tools/okc_archive.py` and fill the E entries. Before every judge job, check `okc jobs`: a cancelled local command may already have queued one.

### Git
- Branch `okc-optimization`; remote is private. The main session commits; agents don't. This avoids index races between concurrent sessions.
- One commit per experiment or coherent step: code + its log entry together, explicit paths (never `git add -A` while agents run), a message saying what changed and the result. Push at checkpoints (`git push origin okc-optimization`) so another machine can resume.
- Everything needed to resume must be tracked: logs, judge archives, dev scripts, version snapshots. `.scratch/` is for throwaway files only.

## Tools

### H100 (`tools/h100/`)
- `run.sh [--lock] <cmd>`: mirrors the repo to `~/okc-ws/$OKC_WS` on the H100 and runs `<cmd>` there from the repo root, in `~/okc-venv`, then copies `h100_out/` back. The venv matches the judge: torch 2.14.1+cu130, triton 3.8.0, SGLang at the baselines' commit `a55ab7d`, sglang-kernel 0.4.9, flashinfer 0.7.0.post1, deep_gemm, cutlass DSL 4.8.0, CuPy 14.2, so every `baseline.py` runs.
- `bench.py <problem> [--file F] [--tests] [--scored] [--case 'k=v,...'] [--no-time]`: the mini-judge.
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
