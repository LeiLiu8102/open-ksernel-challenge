# `muse_moe_w4a16` experiment log

Each experiment changes one implementation choice where practical. The official H200 `okc check` is the source of correctness and performance results; a check does not enter the leaderboard. Per-shape times are per call; load totals multiply by the shape weight (60). The overall speedup is the geometric mean over the six loads of SGLang's load time over ours.

Speed-of-light floors (TASK.md): decode 1 `11.4 µs`, decode 16 `52.5 µs`, decode 32 `70.8 µs`, verify 1 (bs 8) `37.3 µs`, verify 16 (bs 128) `101.3 µs`, verify 32 (bs 256) `108.9 µs`. All are HBM-bound: about 2, 9, 13, 7, 18 and 19 experts' NVFP4 weights (27 MB each incl. scales).

Leaderboard at start (2026-10-23): first place `2.3353×`, tenth `2.1615×`, 472 ranked.

## Backlog (next steps; keep current)

State at the 2026-10-24 pause: judge best check `1.2019×` (E01); E02/E03 checks and S01 scored run queued; not on the board. Candidate `dev/versions/submission_e04.py` measures H100 `1.648×`. `submission.py` = E04 plans plus small kernel edits that were not re-run end to end. Compiled from the agent's pause report. Priorities: P1 = do next, P2 = next major lever, P3 = opportunistic. When an item is done or refuted, mark it with the experiment that settled it.

Open:
- **M1 (P1): calibrate on the H200 and get on the board.** Fill E02/E03/S01. Then submit the E04 candidate (or `submission.py` after a full `bench.py --tests --scored` re-run) if it beats the judge best.
  - Watch for H200 instruction-boundedness: the NVFP4 unpack costs ~2 instructions per weight, and the H200 has 1.43× the bytes per cycle, so the H100 rankings may not hold.
- **M2 (P2): bs256** (`336 µs` vs `~206 µs` ceiling, 61%). Each expert's weights are re-read and re-unpacked once per 16-token chunk. Unpack each weight tile once and use it for more tokens: a 32–64-token chunk shared across warps, or Hopper wgmma (the shared component in AGENTS.md).
- **M3 (P2): bs1** (`38.3 µs` vs `~23 µs`, 60%). The merged kernel runs only ~10 warps per SM at 1.98 TB/s. More parallelism is needed; family C (in-CTA split-K) helped bs1's GEMM2 (H04).
- **M4 (P3): bs128** at 78% of the ceiling (`252.8` vs `~198 µs`): same chunk-reuse levers as M2.
- **M5 (P3): fused finalize** (H09: `-1.5 µs` at bs1/bs8). Code is in `submission.py`, off by default; enable for bs ≤ 128 after verification.

Tried and rejected:
- PDL launches: correct but slower (H02).
- Split-K inside the merged kernel (H10); prefetching GEMM2's weights into L2 early (H11); deeper L2 prefetch (H12).
- Staging activations with `cp.async.cg` instead of `.ca`: 1.4–1.8× slower GEMM1, because blocks on one SM reuse activation rows from L1 (H07).

## E01 — Fused CUDA W4A16 path (route, two grouped GEMMs, finalize) with SGLang fallback

- Date: 2026-10-23 PT
- Code: `submission.py` at E01 (not committed).
- Hypothesis: the problem is HBM-bound at every scored shape (2–19 experts × 27 MB of NVFP4 weights), and SGLang spends 6+ kernels (expert-map gather, `moe_align_block_size`, two Marlin GEMMs, `silu_and_mul`, norm) with Marlin's block-M padding. A swap-AB `mma.sync` kernel that streams each expert's weights once per 8·NT-token chunk, dequantizes NVFP4 with a shift + mask + one BF16x2 FMA per 2 values (weights permuted in `prepare()`, losslessly, so each lane's 16-byte load holds two whole 16-element blocks), fuses SiLU·up into GEMM1 and the (1 + w) scale and sum of squares into GEMM2, should approach HBM bandwidth and beat SGLang by well over 1.5× at decode sizes.
- Setting: `okc check submission.py --json`; official H200 protocol (CUDA-graph replay, cold L2, paired with SGLang). Kernels compiled with CuPy/NVRTC in `prepare()`. `prepare()` (untimed) self-checks the new path against an FP32 reference on the five test shapes plus the scored ones (NT ∈ {1, 2, 4}), times SGLang vs. a few (NT, CTAs/SM) plans per scored shape with graph replays and a 512 MB L2 flush, and picks the fastest plan. If CuPy/compile/self-check fails, `kernel_fn` falls back to the SGLang path (then this run is the SGLang-equivalent B00). Check job `f98a3ea8b0a0479e`.
- Result: passed 5/5 tests; self-check errors `2.5e-3` relative L2 (worst row `2.8e-3`) on all shapes vs SGLang's `5.5e-3`. Overall speedup `1.2019×` (95% CI `1.1839–1.2200×`), score `11189.0 µs`. Per shape (ours vs same-run SGLang): bs1 `56.68` vs `77.15 µs` (`1.361×`); bs16 `156.14` vs `188.69` (`1.208×`); bs32 `204.49` vs `204.99` (`1.002×`); bs8 `116.82` vs `150.56` (`1.289×`); bs128 `392.03` vs `466.08` (`1.189×`); bs256 `516.82` vs `616.72` (`1.193×`). Profile (GPU time): bs1 gemm1 `17.3`, gemm2 `18.1`, finalize `2.0`, route `1.0 µs`; bs8 gemm1 `65.2`, gemm2 `37.8`; bs256 gemm1 `321.5`, gemm2 `179.9 µs`. NVRTC compile of 8 kernels `1.3 s`; regs 80–96 (NT=1), 128 (NT=2), 175 (NT=4). In-prepare plan picks: NT=1 up to bs32, NT=2 at bs128/256; NT=4 was slower everywhere.
- Analysis: correct on the first try and faster than SGLang on every shape except bs32 (parity), but the GEMMs reach only ~1.3–2.8 TB/s. At bs1 each GEMM takes ~18 µs for ~25–50 MB: about 64 groups × one L2 round trip, i.e. every K group waits for its x fragment, which was loaded only one group ahead. At bs128/256 the per-warp x loads (1 KB per n-tile per 512 B of weights) and re-streaming the weights once per 16-token chunk dominate. The wall time is also ~10 µs above the sum of kernel times (launch gaps between 4 kernels). Keep (beats SGLang); next: deep x pipeline (cp.async ring) for small batches and a CTA-shared x tile for large ones.

## E02 — Deep x pipeline (cp.async ring) for small batches, CTA-shared x tile for large ones

- Date: 2026-10-23 PT
- Code: `submission.py` at E02 (not committed); E01 kept as `dev/versions/submission_e01.py`.
- Hypothesis: E01's GEMMs are latency-bound on the x fragments (loaded one 64-wide K group ahead, so each of the 64 groups waits an L2 round trip; ~18 µs per GEMM at bs1 regardless of bytes), and at bs128/256 bandwidth-bound on per-warp x re-reads plus per-16-token-chunk weight re-streaming. (A) Moving x into a lane-private `cp.async` shared-memory ring 8 groups deep (no barriers: each lane reads back only what it copied) should take bs1–bs32 GEMMs close to the weight-streaming rate. (B) For large batches, a CTA of 4 warps that stages the chunk's x rows (up to 32 tokens) per 512-wide K slice in a 3-stage shared ring, with R tiles per warp, should cut x traffic by 4R× and weight re-streaming by up to 2×.
- Setting: one `okc check`; `prepare()` self-checks every kernel variant (family A: NT ∈ {1,2} × x in registers/ring × round-robin/contiguous item assignment; family B: (NT, R) ∈ {(1,1),(2,1),(2,2),(4,1),(4,2)}) on bs 1/4/16/33/257 and skewed 128, then times each GEMM separately per scored shape (CTAs/SM ∈ {1..4}, cold L2, graph replay), picks the fastest per GEMM, and prints full-path vs SGLang plus route/finalize alone. kernel_fn uses the picked plans. Check job `f1e89fa67ff3415b`.
- Result: pending.

## H01 — E02 on the rented H100 (calibration of the new kernels)

- Date: 2026-10-23 PT
- Hypothesis: the H100 mini-judge ranks variants like the judge, so the E02 harness output there tells which kernel family wins per shape within minutes instead of hours.
- Setting: `PYTHONPATH=~/lei_pylib python tools/h100/bench.py muse_moe_w4a16 --tests --scored` (CuPy 14.2.0 installed privately on the node, as on the judge). Code = E02 plus inert `griddepcontrol` instructions. In-`prepare()` tuner: one input seed per shape, L2 flush by writing a 512 MB buffer.
- Result: 5/5 tests pass (err `2.5e-3`). H100 geomean **`1.4948×`**: bs1 `40.35` vs SGLang `84.22 µs` (`2.087×`); bs16 `165.95` vs `216.27` (`1.305×`); bs32 `144.43` vs `164.11` (`1.135×`); bs8 `134.61` vs `187.81` (`1.394×`); bs128 `275.94` vs `465.36` (`1.689×`); bs256 `348.85` vs `535.18` (`1.535×`). Per-GEMM sweep (single-kernel graphs; TB/s = touched weight bytes / time): family B (CTA-shared x) wins nearly everywhere: g1 `2.0–2.15 TB/s` at bs8–128, `1.75` at bs256; g2 `1.6–1.9`. bs1 g1 `24.8 µs` (`1.5 TB/s`), g2 `21.4 µs` for 19 MB (`0.9 TB/s`). E01-style x in registers (`a1004`) is the slowest variant (`~1.0 TB/s` at bs1). Route `~1.7 µs`, finalize `~3 µs` (single graphs minus replay overhead).
- Analysis: the deep x pipeline and CTA-shared x tile both help (E01-style kernel ~35% slower at bs1). The tuner's single seed is not representative (its bs16 input had 6 active experts, the scored one ~12), so plan choices are noisy. Next: PDL to remove launch gaps (H02), then profile where the GEMMs lose bandwidth (H03).

## H02 — Programmatic dependent launch (PDL) for GEMM1/GEMM2/finalize

- Date: 2026-10-23 PT
- Hypothesis: E01 on the judge showed wall time ~10 µs above the sum of kernel times; launching the three dependent kernels with `cuLaunchKernelEx` + programmatic stream serialization (`cuda.bindings`), each calling `griddepcontrol.wait` before reading its predecessor's output and `launch_dependents` early, should hide launch gaps and let GEMM2 start streaming weights during GEMM1's tail.
- Setting: same command as H01; tuner now uses two seeds per shape and times the full path with PDL off/on; graph-replayed output with PDL checked against an FP32 reference on 6 shapes.
- Result: correct under graph replay (all 6 graph checks pass, err `2.5e-3`). But slower: full path (2 seeds summed) bs8 `200.3` (off) vs `202.8 µs` (on), bs16 `261.9` vs `272.6`, bs32 `334.5` vs `358.8`, bs128 `594.6` vs `615.8`, bs256 `804.5` vs `806.0`. Mini-judge with PDL on: geomean `1.4653×` (bs8 `149.95 µs` vs H01's `134.61`; bs1 `37.92` vs `40.35`).
- Analysis: with `launch_dependents` at kernel start, GEMM2's persistent CTAs become resident during GEMM1 and compete for its SM slots and bandwidth; on the H100 the plain launch gaps are small (full path ≈ sum of kernels). Revert to plain launches (PDL code kept, off). A late trigger (after the item loop) might still help bs1 only; low priority.

## H03 — Where do the GEMMs lose bandwidth? (ncu, H100)

- Date: 2026-10-23 PT
- Hypothesis: the ~2.1 TB/s plateau is either memory-latency bound (ring too shallow) or issue bound (dequant cost); stall reasons and DRAM utilisation at real clocks tell which.
- Setting: `dev/prof_run.py` (fixed plans, `reference.generate_input(bs, "ep8", seed=1234)`) under `flock /tmp/okc_gpu.lock ncu --clock-control none` with SpeedOfLight, WarpStateStats, SchedulerStats, Occupancy.
- Result: bs16 (12 active experts), plan g1=g2=`b114`: route `2.66 µs`, gemm1 `86.85 µs` at **79% of DRAM peak** (~2.65 TB/s), gemm2 `54.69 µs` at **64%**, finalize `5.06 µs`. gemm1 stalls per issued instruction: long scoreboard `2.13`, wait `1.19`, barrier `1.04`; `0.54` issued/scheduler, 3.8 active warps/scheduler. bs1 (3 experts), g1=`b112`, g2=`a1104`: gemm1 `33.3 µs` at 52% DRAM, gemm2 `21.7 µs` at 41%; only **1.6–1.7 active warps per scheduler**, issue `0.31–0.38`/scheduler, ~4.6 cycles per instruction per warp. Route is one CTA dominated by barrier stalls; finalize is a chain of dependent loads.
- Analysis: at bs16 gemm1 is near a practical ceiling; gemm2 loses to wave quantization (768 CTA items over 528 CTAs = 1.45 rounds, so the last round is half empty). At bs1 the kernels are latency-bound per warp: too few warps (one 64-group item each) to cover the per-warp dependency chain. Next (H04): split K inside a CTA (4× the warps on the same bytes) and stream units back to back per warp so pipelines never drain; trim route/finalize latency chains.

## H04 — Read-bandwidth floor, and split-K + continuous-stream GEMM (family C)

- Date: 2026-10-23 PT
- Hypothesis: (a) Bound first: a plain 16-byte streaming read of the same packed weights, timed like the judge, gives the achievable floor per byte count; small shapes (bs1: 2–3 experts, 19–57 MB) will sit well below peak because of ramp-up/tail. (b) H03 showed bs1 GEMMs run with 1.6 active warps per scheduler and are bound by the per-warp dependency chain. Family C (CTA item = one 16-row tile split into KS K-slices, one warp each, reduced through shared memory; each warp streams its units back to back so the weight/x rings never drain) should raise active warps ~KS× and approach the floor at bs1/bs8, and fix GEMM2's wave quantization by making items smaller.
- Setting: `dev/h04.py` under `flock` on the H100: floor probe (`readbw`, 4-way unrolled 16 B `ld.global.nc.L1::no_allocate`, grids 4/8/16 CTAs per SM of 256 threads, best of three) over 1–24 experts' packed codes; correctness of every family-C spec (NT ∈ {1,2} × KS ∈ {1,2,4}) via `reference.check_implementation` at bs 1/4/16/33/257; per-GEMM timing of families A/B/C over 3 judge-generated inputs per scored shape (`reference.generate_input(bs, "ep8", seed)`, seeds 101/202/303), read-flush + overhead subtraction as in `bench.py`.
- Result: (a) Floor (contiguous read, judge-style timing): `16.8 MB 6.72 µs = 2.50 TB/s`, `33.6 MB 2.73`, `50.3 MB 2.89`, `100.7 MB 3.02`, `151 MB 3.09`, `201 MB 3.11`, `302 MB 3.15`, `403 MB 3.17 TB/s`. (b) All six family-C specs pass `check_implementation` at bs 1/4/16/33/257 (err `2.44–2.57e-3`). (c) Per-GEMM mean over 3 judge inputs (µs; TB/s of touched weights; best first):
  - bs1 (2–3 experts): g1 `c144 22.8` (1.93), `b114 23.4`, `a1104 24.8`; g2 `c144 14.2` (1.55) vs `b114`/`a1104` ~`21` in H01. Route `1.79`, finalize `3.08 µs`.
  - bs8 (7–8 experts): g1 `b114 55.7` (2.60), `c144 58.8`; g2 `b114 31.4` (2.31), `c114 32.2`.
  - bs16 (11–13): g1 `b114 87.0` (2.68), `b214 92.3`, `c144 92.9`; g2 `b114 51.2` (2.28), `a1104 51.3`, `c144 51.4`.
  - bs32 (11–16): g1 `b114 99.8` (2.58); g2 `b214 55.6` (2.32), `b114 57.7`.
  - bs128 (19–24): g1 `b223 171.7` (2.42), `b222 178.6`; g2 `b223 95.9` (2.17).
  - bs256 (21–25, up to 161 tokens on one expert): g1 `b223 219.4` (2.01), `b422 231.0`; g2 `b223 120.7` (1.83).
- Analysis: against the floor at the same byte count, GEMM1 reaches 84–86% at bs8–bs32 and ~80% at bs128; GEMM2 75–78%; bs1 g1 ~69% (floor ~2.8 TB/s at 43 MB) and g2 ~61%; bs256 g1 ~64% (weights re-streamed once per 16-token chunk). Family C is the right shape for bs1 (g2 −33%) but not for bs8+, where family B's shared x and 4 warps on different tiles already give enough parallelism. Remaining levers, by size: fixed costs (route + finalize ≈ 5 µs + kernel ramp/tail) dominate bs1; GEMM2 efficiency and pipeline stalls for bs8–bs128; per-chunk weight re-streaming at bs256. Next: hardcode these plans (E03 candidate) and confirm on the judge; then fuse route/finalize and attack bs256 re-streaming.

## H05 — Trim per-group overhead in the GEMM loops (SASS-guided)

- Date: 2026-10-23 PT
- Hypothesis: SASS of `gb1_n1_r1` (NVRTC → cubin → `cuobjdump`) shows ~104 instructions per 64-wide K group for 512 B of weights: ~66 dequant (IMAD/SHF shifts, LOP3, 16 HMUL2; 11 logic ops per word is the minimum for this bit layout, confirmed by brute-force search over shift layouts), 4 HMMA, 4 scale ops, and ~30 overhead: 4 `CS2R` zeroing x fragments that are only read when loaded, and ~13 amortized from the per-supergroup x-staging loop (row offset re-read from shared memory and 64-bit address math per 16-byte `cp.async`, each padded with three `@!PT LDS`). Removing the zero-init and precomputing each thread's copy pointers once per item should cut ~15% of instructions; this matters wherever the kernels are partly issue-bound (bs256: 0.61 issued/scheduler in H03-style profile) and on the H200, where 1.43× the bandwidth per instruction is needed.
- Setting: `dev/h04.py small` and `large` on the H100 (same seeds 101/202/303, same timing method) with the modified kernels; compare per-GEMM times with H04.
- Result: per-GEMM means over the same 3 inputs (µs, H04 → H05; best spec each): bs1 g1 `22.8 → 21.9` (`b112`), g2 `14.2 → 14.2` (`c123`; `b112` now `14.7`, was ~21); bs8 g1 `55.7 → 55.1`, g2 `31.4 → 29.8` (`b114`); bs16 g1 `87.0 → 85.8`, g2 `51.2 → 48.0` (`b114`); bs32 g1 `99.8 → 98.0` (`b214`), g2 `55.6 → 52.7` (`b214`); bs128 g1 `171.7 → 169.6` (`b214`), g2 `95.9 → 90.5` (`b214`); bs256 g1 `219.4 → 216.1` (`b422`), g2 `120.7 → 118.6` (`b214`). First attempt kept 64-bit copy pointers per thread: `gb2_n2_r2` went from ~166 to 214 registers (3 → 2 CTAs/SM) and the R=2 variants lost ~5%; storing 32-bit element offsets instead brought registers back (`164–166`) and recovered them. Route `1.3–2.4 µs`, finalize `2.8–5.2 µs` (single-kernel graphs).
- Analysis: GEMM2 gains 5–6% and GEMM1 1–2% at every size: consistent with the kernels being partly issue-bound and GEMM2 (half the bytes per item, same per-item fixed cost) being more sensitive. Keep. The wins on the H100 are small because it is mostly bandwidth-bound; the H200 will show whether instruction count is the main limiter there (pending E02 judge run). Next: hardcode the per-shape best plans (no in-`prepare()` tuning) as the E03 candidate, run the H100 mini-judge, then confirm on the judge.

## H06 — E03 candidate on the H100 mini-judge (hardcoded H05 plans, no tuning, PDL off)

- Date: 2026-10-23 PT
- Hypothesis: with H05's per-shape best GEMM specs hardcoded (bs1 g1 `b112`, g2 `c123`; bs8/16 `b114`; bs32/128 `b214`; bs256 g1 `b422`, g2 `b214`), plain launches, and the H05 instruction trims, the H100 geomean should rise from H01's `1.495×` to ≈`1.7×` (sum of per-kernel times in H05 vs H01's full-path times: bs1 ~40 µs, bs8 ~89, bs16 ~139, bs32 ~155, bs128 ~266, bs256 ~342 on those inputs).
- Setting: `PYTHONPATH=~/lei_pylib python tools/h100/bench.py muse_moe_w4a16 --tests --scored`; `prepare()` runs only a quick guard (6 shapes vs FP32 reference over touched experts; failure → SGLang).
- Result: 5/5 tests pass (err `2.5e-3`); quick guard passes on 6 shapes; `prepare()` 0.8 s (kernels cached by CuPy on the node). H100 geomean **`1.5778×`** (H01 `1.4948×`): bs1 `36.14` vs SGLang `83.58 µs` (`2.314×`); bs16 `155.57` vs `215.54` (`1.388×`); bs32 `134.46` vs `162.56` (`1.210×`); bs8 `137.10` vs `189.39` (`1.383×`); bs128 `266.43` vs `472.82` (`1.774×`); bs256 `329.66` vs `535.57` (`1.625×`).
- Analysis: +5.6% geomean over H01, every shape faster (bs32 `1.135 → 1.210×`, bs1 `2.09 → 2.31×`). Below the ≈1.7× estimate because bench.py's inputs touch more experts than my sweep seeds (its bs8 case takes 137 µs vs ~92 µs summed over my bs8 seeds), so per-input sums are not directly comparable; the relative per-GEMM rankings are what carries over. Keep; confirm on the judge as E03.

## E03 — Hardcoded H100-tuned plans (families B/C, trimmed loops), no in-`prepare()` tuning

- Date: 2026-10-23 PT
- Code: `submission.py` at E03 (= H06; copy in `dev/versions/submission_e03.py`).
- Hypothesis: the H100 gains (H04–H06: family C for bs1 GEMM2, CTA-shared x for bs8+, trimmed per-group overhead, 3-seed plan choice) carry over to the H200. If the H200 is more issue-bound than the H100 (1.43× the bytes per SM-cycle), the instruction trims help more there and family rankings may shift towards fewer instructions per byte.
- Setting: `okc check submission.py --json`; plans hardcoded (bs1 g1 `b112`, g2 `c123`; bs8/16 `b114`; bs32/128 `b214`; bs256 g1 `b422`, g2 `b214`); quick 6-shape guard in `prepare()`. Check job `39776739326444b3`.
- Result: pending.

## S01 — First scored submission: E01 code

- Date: 2026-10-23 PT
- Code: `dev/versions/submission_e01.py` (byte-identical to the code of check `f98a3ea8b0a0479e`; includes E01's in-`prepare()` plan tuning).
- Hypothesis: E01 passed the judge at `1.2019×` (95% CI `1.1839–1.2200×`, lower bound > 1.0), so a scored run should land at ≈1.20× and give the team a leaderboard entry while E02/E03 checks are queued.
- Setting: `okc submit dev/versions/submission_e01.py --no-wait --json` → job `2d083f98fea34f1d` (scored; 1 of 3 submits allowed today).
- Result: pending.

## H07 — GEMM1 + GEMM2 merged into one persistent kernel (family M)

- Date: 2026-10-23 PT
- Hypothesis: at bs1 the path takes ~36 µs (H06) against a ~24 µs read floor for its ~66 MB; much of the gap is two separate ramp-up/tail phases (GEMM1's last round leaves SMs idle, then GEMM2 starts cold) plus a launch boundary. One persistent kernel running all GEMM1 items then all GEMM2 items, where a GEMM2 item first streams its weights and only then waits (acquire spin by one thread, `nanosleep`) for a per-(expert, chunk) counter released by the GEMM1 items (`__threadfence` + `atomicAdd`), should fill GEMM1's tail with GEMM2 weight streaming. Expect several µs at bs1/bs8 and a few % elsewhere. Deadlock-free only if all CTAs are co-resident, so the grid is capped by the occupancy API (no merged plan if occupancy is unknown).
- Setting: `dev/h04.py merged` under `flock`: `check_implementation` for 4 merged specs on bs 1/4/16/33/257 and skewed 128; full-path time (route + GEMMs + finalize, graph, read-flush, overhead subtracted) averaged over seeds 101/202/303, separate kernels (E03 plans) vs merged specs (NT, R, CTAs/SM).
- Result: all 4 merged specs pass `check_implementation` on the 6 shapes. First run used `cp.async.cg` (L2 only) for the x/intermediate staging (to avoid stale L1 lines) and everything slowed down, including the separate kernels (bs1 seed 101: GEMM1 `50.1 µs` vs `28.5 µs` with `.ca`; bs16 GEMM1 `115.7` vs `77.8`, GEMM2 `56.0` vs `43.4`). With `.ca` restored, full path (route + GEMMs + finalize; mean of seeds 101/202/303), separate (E03 plans) → best merged spec (NT, R, CTAs/SM): bs1 `40.6 → 39.6 µs` (`m113`); bs8 `90.4 → 83.8` (`m114`); bs16 `139.2 → 129.3` (`m114`); bs32 `156.4 → 146.6` (`m214`); bs128 `265.6 → 253.2` (`m214`); bs256 `339.1 → 335.1` (`m214`). R=2 merged specs are worse except near-ties at bs256.
- Analysis: merging gains 6–7% at bs8–bs32, 5% at bs128, 1–2.5% at bs1/bs256: GEMM2's weight streaming now fills GEMM1's last round, and one kernel boundary is gone. bs1 gains little because its separate plan already used split-K family C for GEMM2. Separately, staging x through L1 (`cp.async.ca`) is worth up to 1.8× on GEMM1: the 4–16 CTAs on an SM that work on the same expert/chunk re-read the same x rows, and L1 serves them. `.ca` is safe for the intermediate in the merged kernel: a row is read only after its producer's counter is acquired, nothing rewrites it within the kernel, and L1 does not survive kernel launches. Keep merged plans; next: fuse finalize as a third phase, and check H200 behaviour (E02/E03 judge runs).

## H08 — E04 candidate: merged plans on the H100 mini-judge

- Date: 2026-10-23 PT
- Hypothesis: H07's merged kernel cut the full path by 6–7% at bs8–bs32 and 1–5% elsewhere on my seeds, so the mini-judge geomean should rise from H06's `1.578×` to ≈`1.65×`.
- Setting: `PYTHONPATH=~/lei_pylib python tools/h100/bench.py muse_moe_w4a16 --tests --scored`; plans: merged `m113` (bs1), `m114` (bs8/16), `m214` (bs32/128/256); separate-kernel plans kept as fallback if occupancy cannot be queried; quick guard in `prepare()`.
- Result: 5/5 tests pass (err `2.5e-3`). H100 geomean **`1.6480×`** (H06 `1.5778×`): bs1 `36.03` vs `83.70 µs` (`2.325×`); bs16 `143.33` vs `214.54` (`1.500×`); bs32 `125.28` vs `161.60` (`1.288×`); bs8 `125.34` vs `189.15` (`1.512×`); bs128 `252.66` vs `472.42` (`1.868×`); bs256 `337.44` vs `534.19` (`1.586×`).
- Analysis: +4.4% geomean, as predicted; bs8/bs16/bs32/bs128 gain 5–9% each. bs256 is slightly slower than H06's separate `b422`+`b214` on this input (`337.4` vs `329.7 µs`) although merged `m214` won on my three seeds (`335.1` vs `339.1`): within input-to-input variation, revisit with a large-chunk design. Keep merged plans (E04 candidate). Next: fold finalize into the merged kernel as a third phase.

## H09 — Finalize folded into the merged kernel as a third phase

- Date: 2026-10-23 PT
- Hypothesis: the separate finalize costs ~3–5 µs per call (H05 single-kernel times 2.8–5.2 µs, mostly launch ramp and a chain of dependent loads). As a third phase of the merged kernel (one item per token × 1024 columns; up to 8 lanes acquire the per-(expert, chunk) counters that GEMM2 items release after their epilogue; y and ss read through L2), its work overlaps GEMM2's tail and the launch disappears: expect −2–4 µs per call, most visible at bs1/bs8.
- Setting: `dev/h04.py merged` on the H100: `check_implementation` for 4 fused specs + 1 unfused on bs 1/4/16/33/257 and skewed 128; full-path time over seeds 101/202/303 for separate kernels, merged (`m`) and merged + fused finalize (`mf`), NT ∈ {1,2}, R=1, 3–4 CTAs/SM.
- Result: all 5 specs pass `check_implementation` on the 6 shapes. Full path, mean of 3 seeds (best unfused `m` → best fused `mf`): bs1 `39.6 → 38.2 µs` (`mf113`); bs8 `84.4 → 82.9` (`mf114`); bs16 `129.1 → 128.6` (`mf114`); bs32 `146.6 → 146.1` (`mf214`); bs128 `253.9 → 253.0` (`mf214`); bs256 `336.6 → 338.8` (`m214` stays best).
- Analysis: −1.5 µs at bs1/bs8, within noise at bs16–bs128, +2 µs at bs256 (1024 finalize items queue behind the last GEMM2 items). Keep `mf` for bs ≤ 128, `m` at bs256. The bs1 path (38 µs vs a ~23 µs read floor) is now bounded by the dependency chain inside the kernel: a GEMM2 item can only finish one full per-warp K chain (64 groups ≈ 15 µs at ~1 warp per scheduler) after the GEMM1 items of its expert, so the critical path is two serial 64-group chains. Next: split K inside each item (KS warps per tile) in the merged kernel to shorten both chains ~KS× and put more warps on the bytes.

## H10 — Split-K items inside the merged kernel (family MC)

- Date: 2026-10-23 PT
- Hypothesis: H09 left bs1 at ~38 µs vs a ~23 µs floor because the critical path is two serial 64-group per-warp chains (GEMM1 item, then the dependent GEMM2 item) at ~1 warp per scheduler. Splitting each tile's K range over KS warps (reduction in shared memory) shortens each chain KS× and multiplies the warps on the same bytes, so bs1 (and possibly bs8/bs16) should approach the floor; larger shapes should prefer family-B merged items (shared x tile).
- Setting: `dev/h04.py merged` on the H100: `check_implementation` for 5 `mc` specs on bs 1/4/16/33/257 and skewed 128; full path over seeds 101/202/303 for `mc` (NT ∈ {1,2}, KS ∈ {1,2,4}, 2–4 CTAs/SM, capped by occupancy) vs H09's best `mf`/`m`.
- Result: all 5 `mc` specs pass `check_implementation` on the 6 shapes. Full path, mean of 3 seeds: bs1 best `mf113 38.3` vs best `mc124 38.4 µs`; bs8 `mf114 83.1` vs `mc114 88.4`; bs16 `128.5` vs `135.5`; bs32 `146.1` vs `157.6`; bs128 `252.8` vs `317.9`; bs256 `336.0` vs `488.3`.
- Analysis: hypothesis falsified: splitting K does not shorten bs1, and lane-private x (no shared tile) loses 5–45% at larger sizes. The bs1 bound is elsewhere: a GEMM2 item can only have its 8-group weight ring and two L2-prefetched supergroups (~12 KB per warp) in flight before it waits for GEMM1, so most of GEMM2's 22 MB still streams from HBM after GEMM1 finishes; the phases are effectively serial in bandwidth. Next (H11): at kernel start, prefetch all GEMM2 weights of the active experts into L2 (they fit at bs1: ~22 MB) with an evict-last hint, and stream GEMM1 weights with an evict-first L2 policy, so GEMM2 then computes from L2. Family MC dropped.

## H11 — Prefetch GEMM2 weights into L2 during GEMM1 (few active experts)

- Date: 2026-10-23 PT
- Hypothesis: (H10) at bs1 GEMM2's 22 MB still stream from HBM after GEMM1 finishes. If every CTA first issues `prefetch.global.L2::evict_last` for its share of all active experts' GEMM2 codes and scales (when ≤ `pf_max` experts are active), and GEMM1 loads its weights with an L2 evict-first cache policy (`createpolicy` + `ld.global.nc.L1::no_allocate.L2::cache_hint`), the HBM traffic of both GEMMs overlaps and GEMM2 computes from L2: bs1 should drop from ~38 µs towards ~30 µs. At bs8 (~75 MB of GEMM2 weights > 50 MB L2) only partial benefit, possibly harm.
- Setting: `dev/h04.py merged` (BSS=1,8,16) on the H100: `check_implementation` for 3 specs with prefetch enabled; full path over seeds 101/202/303 for `mf` NT=1/2, 3–4 CTAs/SM, `pf_max` ∈ {0 (off), 4, 8}.
- Result: all 3 prefetch specs pass `check_implementation`. Full path, mean of 3 seeds (µs; suffix = `pf_max`): bs1 `mf113` off `39.7` vs on `43.9–44.2`; bs8 `mf114` off `83.3`, `pf 4` `83.3` (not triggered: ~8 experts), `pf 8` `104.9`; bs16 unchanged (not triggered).
- Analysis: falsified: prefetching GEMM2's weights at kernel start makes bs1 4 µs slower and bs8 (75 MB > L2) 26% slower. The prefetches compete with GEMM1's first loads for HBM and L2 bandwidth and do not reliably survive in L2 (H100's L2 is two 25 MB partitions). Disabled (`pf_max = 0`). Measure the bs1 timeline before the next idea.

## H12 — Deeper L2 prefetch lookahead for weights

- Date: 2026-10-23 PT
- Hypothesis: ncu on the bs1 merged kernel (seed 1234, 3 experts): `44.1 µs` at `1.98 TB/s` (59% of DRAM peak), only 9.7 active warps per SM, top stall long scoreboard (`1.86` per issued instruction): too few bytes in flight per warp. Each warp holds an 8-group register ring (4 KB) and L2-prefetches 2 supergroups (8 KB) ahead. Prefetching 3–6 supergroups ahead (`prefetch.global.L2`, one 128-byte line per lane per supergroup) should raise bytes in flight without registers and lift bs1/bs8.
- Setting: `dev/h04.py merged` (BSS=1,8,16,32) on the H100: `mf` NT=1 at 3/4 CTAs/SM and NT=2 at 4, with lookahead `pfd` ∈ {2 (current), 3, 4, 6}; full path over seeds 101/202/303; `check_implementation` for `pfd` 6 and 4.
- Result: both specs pass `check_implementation`. Full path, mean of 3 seeds (spec suffix = CTAs/SM, `pfd`): bs1 `mf113 pfd2 38.5` < `pfd3 39.9` < `pfd4 41.4` < `pfd6 41.6 µs`; bs8 `mf114 pfd2 83.1` < `pfd3 87.0` < `pfd4 90.5` < `pfd6 93.4`; bs16 `128.7` (pfd2) vs `134.0 / 138.3` (pfd3/4); bs32 `mf214 pfd2 147.6` vs `160.0` (pfd4).
- Analysis: falsified: every extra supergroup of L2 lookahead makes every shape slower (+4–8% per step). More outstanding prefetches crowd the memory system rather than hiding latency. Keep `pfd = 2` (the default in the current code). The bs1 gap is therefore not a simple lookahead problem; it needs a finer look (e.g. a per-SM bandwidth/latency trace) before the next attempt.
