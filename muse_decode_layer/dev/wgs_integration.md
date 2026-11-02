# Wiring the WGS MoE (G1/G2 kernels) into submission.py

For the other executor. Nothing here edits submission.py; everything below was run on the H100 through `dev/wgs_bench_h200.py --selftest [--full]`
(the emitted block is the reference implementation of every call listed here). The block is self-contained text: `python3
muse_decode_layer/dev/wgs_bench_h200.py --emit` (works without torch) prints CUDA source + Python helpers (~46 KB).

## What exists (names in the emitted block)
- `_WGS_SRC`: one CUDA source, specialised by NVRTC flags: `-DMODE=1` (G1: gate/up rows, SiLU*up epilogue, x = token rows) or `-DMODE=2` (G2: x = G1
  intermediate by route slot, epilogue z = y*gs*(1+w) fp32 + per-route sum of squares); `-DSPLIT=2 -DSNAKE=0` (stk0 scheduling, the adopted one;
  SPLIT=0 = static round-robin); `-DSC6=1` (6-bit scales) or `0`. Compile options: `("--std=c++17", "-arch=sm_90a", flags...)` through `cp.RawModule`,
  entry `wgs_g1s` (both modes), dynamic smem `_WGS_SMEM = 209152` set with `fn.max_dynamic_shared_size_bytes`.
- `_wgs_sc6_ok(scales_u8)`: prepare-time range check, True iff every E4M3 scale byte of the bank is in 0x40..0x7F (judge generator: 0x58..0x7E).
  Call it on BOTH `mw["w13s"]` and `mw["w2s"]`; use SC6 only if both pass, else build with `-DSC6=0` and `sc6=False` (the 8-bit layout, tested equal
  to production on out-of-range scales: `dev/results/W03/fallback.txt`).
- `_wgs_repack(words, scales, sc6)`: lossless repack of production's packed bank into stage-contiguous units. Inputs are exactly
  `mw["w13q"]` (int32 [32,512,64,32,4]) / `mw["w13s"]` (uint8 [32,512,8,32,16]) for G1 and `mw["w2q"]` / `mw["w2s"]` (256 tiles) for G2. Output uint8
  [32, units(32|16), 16 stages, 4 WG, 9216 B (SC6: 8960 B)]. ~3 s, +0.60 GB (G1) and +0.30 GB (G2) of GPU memory on top of production's bank (keep
  production's bank: the other buckets use it).
- `_WgsStage` (full block) / `_WgsRun` (G1 only): argument packing and launch. `_bench_wgs`, `_bench_wgs_full`: the benches.

## Launch contract (per call, same CUDA stream as the surrounding kernels; graph-capturable, no host sync)
Kernel args, in order (device pointers as np.uint64, ints as np.int32):
`wl` (repacked bank), `gsc` (`mw["g13"]` for G1, `mw["g2"]` for G2; already x 2^22), `xa` (scratch bf16 [m*8+576, 4096], rows of padded x), `cnt`, `lst`
(production route buffers `b["cnt"]`, `b["lst"]`), `x` (G1: the pre-normed expert input [T,4096] bf16; G2: `b["inter"]`), `M` (= T, the list stride), `inter`
(`b["inter"]`: G1 writes it, G2 does not touch it), `ctl`, `xready`, `fcnt` (= `ws`, `ws[64:]`, `ws[256:]` of an int32[1024] zero-initialised workspace),
`fix` (float32 [(160+2)*4*4096] zero-initialised), `stat` (0 = off), `yout` (`b["y"]`, G2 only), `ssum` (`b["ss"]`, G2 only; the route kernel already zeroes it),
`nw1` (`mw["nw1"]`, G2 only). Unused pointers: pass 0. Grid = `state["sms"]` (132), block = 640, dynamic smem = `_WGS_SMEM`. No cooperative launch,
no PDL attribute (the kernels use no griddepcontrol yet).
- One workspace (`ws`, `fix`) and one `xa` per (stage, bucket); GEMM1 and GEMM2 must not share a workspace; the kernels must not run concurrently with
  themselves (single stream). `ws` self-resets (launch parity from an exit counter; `fix` and the counters are cleaned by the kernel), so allocate it
  once in prepare() with torch.zeros and never re-zero. A graph capture or an abandoned launch that killed a CTA mid-kernel leaves them dirty: re-zero then.
- Full path replacing `_cuda_moe` for the T=256 plan: `_cuda_moe_route(...)` (unchanged) -> `g1()` -> `g2()` -> `_launch_fin(...)` (unchanged); set
  `mw["pdl"] = False` for these launches (production's finalize may still be PDL-launched; both orders worked in the bench). The output buffers are
  production's (`b["out"]`). Verified on the H100: `dev/wgs_full.py`, error vs production 1.4e-5 rel L2, 32-48 of 1 M bf16 differ.
- Numerics: G1 equals production bit for bit except on units split between CTAs (fp32 red order: <= 1.3e-7 rel, 2-13 bf16 per 0.7-1.4 M); G2 adds the
  fp32 sum-of-squares red order. Not bit-reproducible run to run on the split units; well inside the checker tolerance on every set tried.

## The merged kernel (W05) - the one to ship for T=256
`wgs_merged` (source `_WGS_MSRC` in the emitted block, `-DSC6=0|1` only; `_bench_wgs_merged` is its bench) runs G1 and G2 units in one persistent
launch, so the full path is `_cuda_moe_route(...)` (unchanged) -> `mg()` -> `_launch_fin(...)` (unchanged); `mw["pdl"] = False` as above. Args, in order:
`wl1` (`_wgs_repack(w13q, w13s, sc6)`), `wl2` (`_wgs_repack(w2q, w2s, sc6)`), `gsc1` (`mw["g13"]`), `gsc2` (`mw["g2"]`), `xa` and `xb` (two scratch bf16
[m*8+576, 4096], zero-init once per (bucket, m)), `cnt`, `lst`, `x` (pre-normed token rows), `M` (= T), `ws` (int32[2048] zero-init once: exit counter,
x-ready and per-job done counters double-buffered by launch parity, fix counters), `fix` (float32 [(160+2)*4*4096] zero-init once), `yout` (`b["y"]`), `ssum`
(`b["ss"]`, zeroed by the route kernel), `nw1` (`mw["nw1"]`). Grid = `state["sms"]`, block 640, dynamic smem `_WGS_SMEM`; no `inter` buffer is needed (G1 writes
G2's x operand directly). Memory on top of production: wl1 0.60 GB + wl2 0.30 GB (SC6: 0.59 + 0.29), xa/xb 21 MB each at T=256. The kernel is
deterministic up to the fp32 order of the sum-of-squares reds (err vs production ~1e-5 rel L2 on the final output).
H100 numbers (full path, ratio to production's plan): cal256 0.83, cal256f 0.83, cal128 0.96, cal128f 0.99, hot 0.55, cold 0.92. Use it for the T=256 bucket
(H100 gate 15% met); T=128 is a marginal 0.96-0.99 on the H100, decide from the H200 table. Compile: 1 module (~25 s) for the merged kernel.

## Routing in prepare() (do not read ~/okc-cache)
The cache only saves the H100 dev runs the layer prepare. In the judge's prepare use what exists: `state["calib"][(batch, q_len, sliding)]` =
`{"ids": int32 [T,8], "start": int32 [1], "stats": ...}` written by `_calibrate_routing` (flag CALIB_ROUTING, runs in the DEV loop before the benches).
T=256 sliding is key `(32, 8, True)`, T=128 `(16, 8, True)`; `_bench_wgs`/`_bench_wgs_full` read exactly these and fall back to nothing (skip the case)
when a key is missing. The kernels themselves need no routing state: they read `cnt`/`lst` from the route kernel at run time.

## Cost and ordering inside prepare()
- NVRTC: ~25 s per module on the H200 class host (first build; cupy caches on disk afterwards). `_bench_wgs`: 3 modules (rr, stk, stk+sc6);
  `_bench_wgs_full`: 2 modules (MODE 1, 2). For the production wiring compile only the 2 modules that ship (MODE 1 and 2, SPLIT=2, SC6 per the check): ~50 s.
- Repack: ~3 s per bank on GPU, 3 banks of memory as above. Benches: ~20 s each on the H200 (4 cases x 6 launchers x 21 paired replays).
- Put the `("wgs", _bench_wgs)` / `("wgs-full", _bench_wgs_full)` entries after `("calib", _calibrate_routing)` in the DEV tuple list; enable one bench per check
  (BENCH_WGS flag in the block), they print last (lines start with `WGS`, <= 1 K characters, inside `log_tail`).
- Pass/fail rule suggested by W04: wire it in for a bucket when the H200 full-path ratio (`x` column of `WGS FULL`) is <= 0.90 at cal256; at T=128 (merged
  production plan) it lost on the H100 (x1.03) until W05 (phase merging) lands, so leave T=128 on production.

## Known limits (all asserted in the H100 harness, none checked at run time)
- T <= 257 routes per expert chunk logic (jobs <= 96, x row ids < 4096, <= 160 CTAs); `grid` must be <= 160 (`GMAX`); 1 CTA/SM needs the full 209 KB smem.
- Experts with no routes cost nothing; an expert with > 64 routes becomes several 64-token jobs (chunks share W through L2 when run adjacently, which
  the expert-order job numbering keeps).
- T <= 16 is not covered (skinny mma.sync units are a later W entry); do not route T=1/8/16 buckets to these kernels.
