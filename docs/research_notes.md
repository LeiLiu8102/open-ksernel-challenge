# Research notes: public designs against our measured gaps (2026-11-01)

Scope: literature and public-repo survey only; no GPU, judge or file other than this memo was touched. Numbers marked (inferred) are
my arithmetic on public numbers, not measurements. Our baseline is the S04 judge profile in `docs/gap_theory.md` (1.661x).
Correction to the brief: `reference.py:30` has `HEAD_DIM = 64` (16 q heads, 2 KV heads), not 128; 8 q heads x 8 tokens = 64 rows per KV head.

## 0. Headline: public Apache-2.0 kernels already run 1.32x faster than S04 on every load

Three public teams posted full decode-layer sources and measurements. All descend from vjeux's base (github.com/vjeux/okc-2026, f35a41e).
Per-shape judge times of alygg77's published row (2.2058x, `RESULTS.md` in github.com/alygg77/okc-muse-spark-kernels @6cae49a)
against our S04 layer times (gap_theory), us per layer, sliding / full:

| load | ours S04 | alygg77 2.2058x | ours / theirs (load time, 46:16) |
|---|---|---|---|
| d1 | 94 / 105 | 69.3 / 74.4 | 1.37 |
| v1 | 146 / 150 | 110.1 / 117.2 | 1.31 |
| d16 | 156 / 243 | 129.4 / 204.0 | 1.20 |
| d32 | 181 / 348 | 149.1 / 304.3 | 1.19 |
| v16 | 340 / 474 | 244.2 / 327.8 | 1.41 |
| v32 | 435 / 726 | 303.9 / 464.1 | 1.48 |
| geomean | | | 1.32 (= 2.2058 / 1.661 = 1.328, cross-check ok) |

The newest public file (github.com/keell0renz/muse-open-kernel-challenge @8e30e1b, `kernels/muse_decode_layer.py`) judge-checked
2.2641, board row 2.2659 (#38 on 2026-10-31); the 2.407 cutoff is 6.2% above it. Our component boards (MoE 1.81x, bf16 1.24x,
attention 1.59x) trail their component rows (MoE 2.40-2.42x, bf16 1.55-1.59x, attention 2.65-2.72x) by 30-70%, so the whole-layer gap is
mostly component quality, not layer-level fusion. Their own critical-path budgets (alygg77 `docs/H200_MEASURED_FACTS.md` section 4, CUPTI):
d32s 154.1 us = MoE 84.0 + 5 dense GEMVs 51.5 + glue 8.8 + attention 9.8; v32s 305.6 = MoE 188.2 + dense 83.4 + attention 14.8 + glue 18.4.
Ours (gap_theory) sums to 550 us of kernel time at v32s against a 435 us layer, so our component table includes overlap and is
only roughly comparable. Layer-level differences at v32s: 130 us, of which dense 17.6, attention 9.5, glue 8.6, rest (MoE) about 94 (inferred).

Policy flag for the user, not decided here: llms.txt (openkernelchallenge.dev/llms.txt) licenses every submission under Apache-2.0 and
says only "you can import and build on anything in the image"; it sets no rule on reusing other entrants' published code. The three
public teams do it with NOTICE files. AGENTS.md says "start from existing correct code" and "real, upstreamable gains only".

## 1. Lossless weight compression beyond the 12-bit BF16 code

### Measured entropies (numpy, 2^25 samples per matrix, repo generator semantics)
`generate_weights` (reference.py:94-95): `dense = randn(n,k)/sqrt(k)` rounded to BF16, iid. NVFP4 (`nvfp4.random_weights`): packed codes
`randint(0,256)` (uniform over 16 nibble patterns), block scales `exp2(7 + 0.4 z).clamp(8,448)` cast to E4M3, per-expert FP32 scale.

| tensor | sign | exponent | mantissa | total bits/value | note |
|---|---|---|---|---|---|
| BF16 qkv/pooler (K=8192) | 1.000 | 2.544 | 6.92 given exp | 10.464 | 12-bit code is 1.54 bit above entropy |
| BF16 o (K=1024), unpooler (K=4096) | 1.000 | 2.545 | 6.92 | 10.465 | exponent pmf peaks at 2^-6..2^-8 |
| NVFP4 E2M1 codes | - | - | - | 4.000 (3.875 if +0/-0 merged) | uniform: incompressible |
| NVFP4 E4M3 block scale | 0 (always positive) | - | - | 3.714 of 8 per 16 values (0.232 bit/value) | 32-34 distinct codes, all >= 16 |

Exponent escape rate of the best fixed window: 4 consecutive exponents 14.5%, 8 consecutive 1.3-1.4%, 7 consecutive about 2.2%.
Huffman on the exponent: 2.58-2.59 bits (10.58-10.59 total). Public teams measured the same: alygg77 facts section 7 ("entropy 10.46 bits,
1.3% escapes, upper bound with free decode +2.4%, realistic +0.5..1%"; expert scales "3.71 bits, 34 distinct codes, best practical
code saves about 5%"), trxphxle (github.com/trxphxle/okc-2026-muse-kernels README: "~10.9-bit codec, decode 6-11% slower").

### Public codes
- ZipServ (arXiv 2603.17435, ASPLOS'26, github.com/scitix/ZipServ-vLLM): TCA-TBE, 3-bit codeword over the 7 most frequent consecutive
  exponents (000 = escape to full BF16) plus 8-bit sign+mantissa, per 8x8 tile 3 bitmaps, popc+shfl decode, about 11.3 bits/value (paper
  floor 10.6). Fused ZipGEMM decode gains on RTX4090/L40S (avg 1.31-1.36x vs cuBLAS) but "may not always match" cuBLAS on A100/H800
  (ALU decode not hidden under abundant HBM). No H100/H200 number. Its window scheme is our 12-bit scheme with fewer bits and more ALU.
- DFloat11 (arXiv 2504.11651, github.com/LeanModels/DFloat11): Huffman exponent, 70% size, separate decompress kernel; batch-1 inference
  1.4-2x slower than BF16. ANS/Huffman/rANS (arXiv 2606.15789, A100/H200, tile-level rANS into smem) states small batches are decoder-bound.
  All bit-serial codes need >> 1.75 instr/weight; none fits the issue budget of a 3.2-3.9 TB/s GEMV.

### What this means for us
- Fewer bits: 12 -> 11.2 (ZipServ-like) saves 6.7% of dense bytes; 12 -> 10.46 (ideal, free decode) 12.8%. Dense is 27-42% of the layer at
  T<=32 (d1 42%, v1 27%, d16 38%, d32 33%) and T>=128 uses cuBLAS BF16, so ideal free-decode gain is +2.3% geomean (arithmetic: dense
  time -10% x share, ln-mean over 6 loads). Decode is not free (our 1.75 instr/weight; B1 at T=16 loses 5-25%; public: +6-11% slower), so
  realistic gain is about 0. Do not pursue.
- The real dense gap is against the 12-bit floor, not the BF16 floor gap_theory uses. gap_table.py floors dense with 130.0/188.7 MB BF16
  bytes (38.6/53.5 us), so ours "39.7/38.6" looks closed. The 12-bit floor is 130x0.75/3.94 + 4x1.41 = 30.4 us (T<=8) and
  188.7x0.75/3.94 + 5.6 = 41.6 us (T>8). Ours: 39.7 (1.31x), 59.8 (1.44x), 60.2 (1.45x). Public in-layer d32s: 51.5 us vs their floor 34.9
  (1.24x); public bf16 board rows qkv+o+pooler+unpooler: d1 31.0, d16 42.3, d32 46.2 us standalone. Closing to the public level is about
  -6 (d1), -3 (v1), -12 (d16), -9 (d32) us per layer (inferred from the above); v16/v32 -15/-18 from rs128/WGMMA routes. ln-mean over the
  6 loads: +4.6% geomean (range 3-5%). This corrects gap_theory's "dense 5% share, closed".
- Their dense recipe (keell0renz README, alygg77 README): `sk2` swapped-operand TMA-ring GEMVs for T<=32 over the 12-bit code with exact
  escape correction; pooler+FP32 router in one launch (router 8.5/12.6 us in ours -> about 1.5-2.5 us extra at v1, alygg77 facts section 5);
  pre-wait weight stages (2 optimal; 4-6 cost 0.9-1.7 us); `griddepcontrol.launch_dependents` right after the last weight issue (+0.9% layer).
- MoE scales: E4M3 scale bytes lie in 0x40..0x7F in the judge generator, so a lossless 6-bit code (byte - 0x40) saves 2 bits per 72 = 2.8%
  of expert bytes; keell0renz measured ~+2% on the MoE board at 32-256 tokens, with prepare() verifying the range and falling back otherwise
  (`muse_moe_w4a16.py:186`, `:699-721`). A 5-bit code would need <= 32 distinct values (we count 32-34): no.

| candidate | mechanism | transfers? | est. gain (geomean %) | effort (days) |
|---|---|---|---|---|
| ZipServ TCA-TBE (11.2 bit) | 3-bit window code + escape, popc decode | no: decode ALU >= ours, no Hopper gain reported | ~0 | 4 |
| DFloat11 / ANS / Huffman | entropy-coded exponent | no: bit-serial, decoder-bound at small batch | negative | 5 |
| Ideal 10.46-bit code | bound only | no: needs free decode | +2.3 upper bound | - |
| Match the 12-bit floor (sk2 TMA-ring GEMV, fused pooler+router, pre-wait stages) | public alygg/keell0renz dense stack | yes | +3 to +5 | 2-3 (port) |
| 6-bit lossless E4M3 block scales | byte-0x40 code, prepare() range check | partly: helps byte-bound T<=32 and instruction count at T>=17 | +0.4 to +0.8 | 1 |

## 2. MoE W4A16 (NVFP4 weights, BF16 activations) on Hopper

Source keys as in `docs/moe_design_notes.md`; new ones: [kM] = keell0renz `kernels/muse_moe_w4a16.py` @8e30e1b, [aF] = alygg77
`docs/H200_MEASURED_FACTS.md` and `NEGATIVE_RESULTS.md` @6cae49a, [tR] = trxphxle README @72db638.

### Marlin, Machete, TRT-LLM, FlashInfer (not repeating the table in moe_design_notes.md)
- Re-dequantization per token chunk: Marlin dequantizes W once per k-tile and applies it to `thread_m_blocks` x 16 = up to 64 tokens;
  `moe_block_size` in {8..64}, so beyond 64 tokens per expert it re-reads and re-dequantizes (same as our rho). CUTLASS/TRT grouped GEMM
  takes N tile up to 128 tokens (rho = 1 up to 128) but runs 1 CTA/SM at about 3 us launch-to-first-byte per kernel and uses MXFP4 (group 32).
  Machete: dense only, RS wgmma, "competitive with FP16 at batch >= 128", sub-32 batch listed as future work (Red Hat article, 2024-10-14).
- Reported numbers: SGLang issue #22459 (H20, GLM-5-NVFP4, Marlin): 117 us/layer at 24% of bandwidth vs FP8 Triton 72 us at 72% (28 us
  theoretical for 100 MB). Marlin NVFP4 loop 2.75-2.83 lane instr per FP4 value, d1 expert kernel 2.48 ([aF] section 6). TokenSpeed PR #1664
  (H20, 48 experts, 5120x2304): Marlin W4A16 656/1552/2855/7999 us vs FlashInfer CUTLASS W4A16 502/621/671/4517 us at 96/192/576/8192 tokens
  (1.3-4.3x); all MXFP4. No public H100/H200 TB/s figure for any of them at M=1..256.
- FlashInfer 0.7.0.post1 (wheel unpacked locally): `data/csrc/fused_moe/cutlass_backend/flashinfer_cutlass_fused_moe_binding.cu:239-243,681`
  has SM90 W4A16 but only `isWFP4A16Quant()` = MXFP4, `wfp4a16_group_size = 32` (`moe_gemm_kernels.h:196`), BF16 activations only. NVFP4
  (E4M3 per 16) is not supported and cannot be re-expressed losslessly (E2M1 x E4M3 products need 5 significand bits). W4A8 "Humming"
  variants round activations to FP8, which the rules forbid; vLLM PR #38728 (NVFP4 -> FP8 weights) is a lossy weight change, also forbidden.
- AOT: the pure-Python wheel (33.7 MB) JITs. Prebuilt SM90 objects (`gen_cutlass_fused_moe_sm90_module`, `aot.py:733`) ship only in the separate
  `flashinfer_jit_cache_sm90a-0.7.0.post1+cu130` wheel (294 MB, GitHub release v0.7.0.post1); the plain `flashinfer_jit_cache` wheel is a 4.5 KB stub.
  We cannot pip-install in the judge, and H43's 241-object JIT shows our H100 image lacked it. Since NVFP4 is unsupported anyway: dead end.

### What the public NVFP4 kernels do that a register-ring mma.sync design does not
[kM] lines 1895-1905, 2142, 2320; `muse_moe_w4a16.py` header docstring. Persistent 1 CTA/SM, 576 threads at 96 regs (producer warps on TMA, 4
consumer warpgroups on RS wgmma m64nNk16, W as A from registers, tokens as B in smem):
- W stage: 36,864 B = 4 warpgroups x 64 rows x 256 K FP4 (+ scales), TMA bulk, 3 slots (108 KB in flight); slot freed as soon as the codes
  are in registers. A 4th slot changed every load by -1.0..+0.9 us ([aF] section 6: "saturates at 3 slots").
- Token tile: `OKC_FT_T 64` (fat job = 64 tokens, wgmma N up to 64): measured duplicate weight bytes 8.6% at v32 and 0% at d32 ([tR] ceiling
  tests), i.e. rho ~1.09 versus our 1.29 (T=128) / 1.68 (T=256). Experts with <= SK_T tokens use 16-row skinny units on mma.sync.
- Decode cost: 18.44 instr per weight word after KPERM3 (20.12 before). KPERM3 permutes K inside each 256-K stage so one scale pair decodes
  once per four k16 steps; the permutation of data alone gains 0, the scale decode gives all of +2.6% d32, +3.9% v16, +3.1% v32 on the judge
  ([aF] section 7; +1.25% MoE board). [tR] deletion tests: removing almost all FP4 unpack gives only +0.5-0.9% of the expert board: experts are
  transfer/sync-bound, not arithmetic-bound.
- Scheduling: stream-K over 16-stage units (256 rows x 4096 K) with per-unit cost tables (fat jobs first, warp-parallel prefix scan in the
  prologue, +0.9% at 32 tokens); fp32 split-unit fixups; per-expert completion counters instead of a grid barrier (MFIN); bf16 `ybuf`.
- Measured loss model ([aF] section 6): steady stream 3.87-4.05 TB/s; whole-kernel 2.5-3.7 TB/s because every 16-stage unit end stalls a CTA
  1-7 us (release 0.9 us, epilogue 0.4-0.6, gap 0.3; 10.5-21.7 us per CTA) and unit ends synchronize across 40-90 CTAs. A GPU-scope fence
  costs about 0.13 us each. No public design avoids G1->G2 waits; they shrink them by counters.
- Dead ends they measured (so we skip them): deeper rings/4+ slots (-1 to -3%), 32-token job tile (-2.2..-3.0 us at d32), dual-lane wgmma
  and per-unit barriers (-8..-20%), fused-slice MoE (-5..-13%), prefetch of first weights into L2 during the previous tail (x0.99-1.00),
  side-stream splits of router/experts (each junction costs >= 2 us), Marlin extra CTAs/SM (-1.2..-4 us).

Transfer to us: our own T>=128 work (H88/H94/H112-H129) tried large-N and SS/swap designs and parked at parity; the public WGS differs in
having a 1-CTA persistent 4-consumer-WG RS-wgmma structure with 64-token jobs and unit-level stream-K. Arithmetic (inferred): if our v16/v32
MoE-attributable time matched theirs (layer 340 -> about 244, 435 -> 304 us at the sliding shapes, MoE share about 60-90 us and 94 us), the
MoE part of the +32.8% is about +10% geomean (d1 6, v1 10, d16 8, d32 4.5, v16 16, v32 18 percent of load time; ln-mean). Risks: their
`prepare()` JIT took 273-275 s locally (312 s once; limit 300 s; [aF] section 3), 208-224 s for a leaner build.

| candidate | mechanism | transfers? | est. gain (geomean %) | effort (days) |
|---|---|---|---|---|
| Marlin MoE (vLLM) | cp.async W, mma.sync, m-block 16-64, DP+stream-K tail | partly: nothing new vs production (H78/H88 covered) | 0 | - |
| TRT-LLM / FlashInfer CUTLASS W4A16 | TMA + RS wgmma, group 32 MXFP4 | no: MXFP4 only, no NVFP4 path, AOT not installable | 0 | - |
| Machete | prepacked layout, RS wgmma | no: dense, no FP4, no MoE | 0 | - |
| Public WGS (vjeux/alygg/keell0renz) | 1 CTA/SM, 3x36 KB TMA slots, 4 consumer WGs, FT_T=64, stream-K cost tables, MFIN | yes (Apache-2.0; policy flag) | +8 to +12 | 2-4 (A/B, port) |
| KPERM3 | K permute per stage, scale pair decoded once per 4 k16 | partly: needs WGS-style consumer; scale decode is what pays | +1.3 (d32/v16/v32 only) | 1 |
| SC6 scales | 6-bit lossless scales | yes (see section 1) | +0.4 to +0.8 | 1 |

## 3. Decode attention: FP8 paged KV, page 1, 16 q heads / 2 KV heads, head dim 64, 80K

- FlashInfer 0.7 (unpacked wheel): `batch_decode` with `use_tensor_cores`; `scheduler.cuh` `FA2DetermineCtaTileQ` (cta_tile_q 16 for
  GQA 8) and `PartitionKV` split by min chunk size; page size 1 is "vector-sparse" blocks (FlashInfer paper arXiv 2501.01005, 0.2 release
  post). Gathers are KV-row granular: here K and V for both KV heads are 128 B contiguous per token (layout `[total, 1, 2, 64]`).
  XQA (`data/csrc/xqa`, TRT-LLM): `jit/xqa.py:82` accepts only `page_size` in {16,32,64,128}, so it cannot read our page-1 cache;
  SM90 spec-dec uses `Q_HEADS_PER_CTA 64` with GMMA (the verify row count) but swap-AB only if `q_len*group <= 32` (`xqa.py:36-39`).
  TRT-LLM multiblock attention reports up to 3.5x at tiny batch by engaging all SMs (NVIDIA blog); that is the split-KV we already do.
  I did not re-fetch FA3 or FlashDecoding++ papers; their relevant ideas (FP8 wgmma with V^T by producer warps, split-KV, async softmax)
  are all present in the public kernels below.
- The public attention that works here is vjeux's `muse_attention_decode.py` plus ZhimaoL's verify kernels (public sglang fork branch,
  deleted 2026-11-01, but copied with Apache-2.0 headers into keell0renz `kernels/muse_attention_decode.py:3241-5780`):
  - (b) register pressure: `wst_ct14b` (full-layer verify, batch 16-24 only, `ZH_WST_MIN/MAX_BATCH`) is producer/consumer with `setmaxnreg`
    (dec 32-56 for producers, inc 160-216 for consumers, lines 3671-3786). QK^T runs as FP8 wgmma m64n64k32 / m64n128k32, P is rounded to
    E4M3 in registers (as SGLang's FA3 FP8 path), PV is FP8 wgmma m64n72k32 whose extra "ones" column yields the row sums for free; V^T
    is built by idle producer warps with `ldmatrix.trans` + `stmatrix` (measured -1.5..-2.5% variants noted in comments). Exp is exact
    ex2 on packed f16x2 (one MUFU per 2 scores); a Schraudolph piecewise-linear exp existed in the original and was removed for exactness.
    This is the FA3-style rewrite gap_theory deferred; the H105 bound was +1.7% geomean.
  - (a) fixed latency chain: one fused kernel does QK-norm, RoPE, FP8 cache write, split-KV, merge, RMSNorm x sigmoid gate; the merge is a
    TMA bulk reduction (`cp.reduce.async.bulk`, 72-float rows, from Madhavan113/ParadigmKernelChallenge) instead of fp32 atomics; q_len 8 one
    request uses 8 copies so every copy's loads are one round trip (line 833). alygg77: d1 attention is "2 dependent DRAM round trips before the
    stream, 3 L2 round trips after the last merge" (2.5-2.8 us), the same chain we measured (6-9 us T<=8 total in ours vs 4.6 us decode-1 board
    row in ruwwww's single-kernel version).
  - (c) page-1 gathers: page indices fetched by TMA only for q_len 1 flat (gain 1.7-2.4%); q_len 8 flat lost 0.7%; K/V rows by `cp.async` in
    64-key tiles. Public L2 experiments: prefetching K/V rows slowed v32s; keeping old rows in L2 saved 0.2-0.3 us at T<=8.
  - Co-running: verify attention slows 50-80% beside any GEMM ([aF] section 4), so overlap with GEMMs is not a lever (trxphxle: 0).
  - Bandwidth: no public GB/s at 80K for these shapes. Our floors (gap_theory) say verify full is 1.9-2.0x KV floor.
- Estimate (inferred): sliding-layer attention at public level (d32s 9.8 vs our 15.2, v32s 14.8 vs 24.3, v16s 11.6 vs 23.3) is worth about
  +1.9% geomean (weight 46 of 62; per-load 1.4-2.4%). Full-layer verify via `wst` covers only v16f in keell0renz's dispatch (batch 16-24):
  ours 156 us vs floor 79; reaching 1.5x floor saves about 38 us x 16 / 23224 = 2.6% of v16, 0.45% geomean; v32f stays on the vjeux kernel.

| candidate | mechanism | transfers? | est. gain (geomean %) | effort (days) |
|---|---|---|---|---|
| FlashInfer batch_decode / XQA | tensor-core decode, split-KV plan / spec-dec GMMA | no: XQA page size >= 16; FlashInfer decode is not FP8-q wgmma | 0 | - |
| Public fused attention (vjeux + TMA bulk-reduce merge) | single kernel, split-KV, `cp.reduce.async.bulk` merge | yes (Apache-2.0) | +1.5 to +2 (sliding, T<=8 and 16-32) | 1-2 |
| ZhimaoL `wst_ct14b` verify-full | producer/consumer WG, FP8 wgmma QK+PV, ones-column rowsum, stream-K over requests | yes for v16f only | +0.45 (v16f), up to +1.7 if extended to v32f | 3-5 |
| ZhimaoL `vfg` + merge | sliding verify, batch 8-64 | yes | included in the +1.5-2 | 1 |

## 4. Decode-step fusion: megakernels, Mirage, PDL

- Hazy Research, "Look Ma, No Bubbles" (hazyresearch.stanford.edu/blog/2025-05-27-no-bubbles, Llama-1B, H100): dummy kernel launch 2.1 us on a
  stream, 1.3 us in a CUDA graph; they assume 5 us of stall per kernel (tail, launch, memory bubble) for 7 kernels x 16 layers (770 vs 1350
  passes/s ceiling); megakernel reaches 78% of H100 bandwidth vs <= 50% for vLLM/SGLang. Structure: smem split into 13 pages of 16 KiB so weights load
  before predecessor work finishes; cross-op dependencies are global-memory counters (each MLP intermediate split in 4 chunks with its own counter).
  B200 breakdown (600 us total): about 500 ns per global load/store round trip, 60 ns per async barrier.
- Mirage MPK (arXiv 2512.22219; zhihaojia Medium post): per-SM tasks, events with counter thresholds, worker/scheduler SMs; inter-task overhead
  "typically 1-2 us"; A100 decode 14.5 -> 12.5 ms (floor 10 ms); gains shrink as batch grows. ForgeMegakernel (arXiv 2609.12379): graph-replayed
  SGLang costs 4.63 us per launch (fit R^2 0.9993) and a decode step is 1.06-1.45x a single persistent kernel; it replaces grid barriers by counters
  (4L counters, no grid barrier) and does not discuss PDL.
- Against our numbers: 9 kernels x 1.3 us (Hazy graph dummy) = 12 us versus our measured 7-10 us launch/sync tax with PDL (H101) fits: PDL
  already hides part of it. keell0renz measured that cross-SM flags cost 1.4 us idle but 6.3 us under a 4.3 TB/s stream (132-CTA flag hop),
  "killed every persistent layer / megakernel plan"; [aF] measured a ready-counter publish+acquire at 0.9 us, grid barrier 1.0-1.7 us,
  `launch_dependents` at kernel end 1.1 us. A megakernel entry (ruwwww, 2.0751x, #148) lands below the PDL chain entries (2.2-2.27x).
  All three PDL-chain teams stay at about 9 kernels (keell0renz) to 14 (trxphxle) and report T<=8 as "one serial PDL path with <1.1 us idle":
  deleting one glue launch saves 1.2-2.0 us, all three 4.0-4.8 us ([aF] section 2), consistent with our D14 bound of 2-4 us.
- What the public chain does with PDL that is measurable for us: (1) trigger `griddepcontrol.launch_dependents` right after the producer's last weight
  issue: +0.9% layer (keell0renz); (2) next kernel streams exactly 2 weight stages before `griddepcontrol.wait` (4-6 stages slow attention by
  1.7 us, boundary by 0.9 us); (3) PDL only at T<=128 (a ~1% loss at T=256: `PDL_MAX_T = 128`, decode-layer file); (4) merge router into the pooler
  launch instead of a side stream (side stream starts 21-33 us late in a graph, each join costs >= 2 us); (5) cluster-based residual/RMSNorm boundary
  (keell0renz README, no numbers published); (6) separate FP32 router GEMV costs +5.5/6.5 us at d1/v1; fused FP32 router in the pooler tail costs
  1.5 us at v1 and gains 0.7-1.0 us at d1.
- Estimate (inferred): our glue 11-13 us at T<=8 (12 us of norm kernels in the brief) to public 8.8 us at d32s and attainable -2..-4 us; gap
  decomposition d1s (94 vs 69.3): dense -6, router -7, glue -5, MoE -6, attention -2.8 (inferred from public board rows). The launch part is closed.

| candidate | mechanism | transfers? | est. gain (geomean %) | effort (days) |
|---|---|---|---|---|
| Hazy megakernel | pages + global counters, one persistent kernel | no: flag hop 6.3 us under HBM load, 9 kernels already PDL-chained | negative (ruwwww 2.075x) | 10+ |
| Mirage MPK | task/event graph, schedulers | no: 1-2 us per task hop; gains shrink at batch > 1 | 0 | 10+ |
| PDL trigger after last weight issue | earlier `launch_dependents` | yes (D15) | +0.9 | 0.5-1 |
| 2 pre-wait weight stages, PDL only at T<=128 | tuned pre-wait | yes | +0.3 to +0.5 | 0.5 |
| Pooler + FP32 router in one launch | fused small GEMV | yes at T<=8 (hi+lo pair above 8) | +1 to +2 (d1, v1) | 1-2 |
| Glue folding (boundary into neighbours) | fewer launches | partly: public gain 1.2-2 us per launch | +0.5 to +1 | 1-2 |

## 5. This challenge: what is public (as of 2026-11-01)

Only what repos state; no identity inference. Public repos found (gh/WebSearch): github.com/keell0renz/muse-open-kernel-challenge
(decode 2.2659 #38, MoE 2.4203 #58, attention 2.7168 #35, bf16 1.5876 #26, prefill #29; LESSONS.md from about 460 experiments),
github.com/alygg77/okc-muse-spark-kernels (decode 2.2058, MoE 2.4015, attention 2.6530, bf16 1.5502; `docs/H200_MEASURED_FACTS.md`,
`docs/NEGATIVE_RESULTS.md`, `timing_kit/`), github.com/trxphxle/okc-2026-muse-kernels (decode 2.1756), github.com/ruwwww/open-kernel-challenge
(decode 2.0751, megakernel), github.com/vjeux/okc-2026 (base, Apache-2.0), github.com/NathenFernandes/muse-bf16-proj (MIT, small-m routes),
github.com/Kushagrabainsla/muse-spark-open (1.496), github.com/infraax/okc-kernel-challenge (agent campaign, archived 10-27). Leader rows
quoted in keell0renz README (2026-10-31): decode 2.4178, attention 3.2221, MoE 2.7578, bf16 1.6523. No blog, X thread or openkernelchallenge.dev
write-up found. ZhimaoL's sglang fork branches (verify attention) were deleted on 2026-11-01 (keell0renz README); copies live in keell0renz's file.

Judge facts from their logs: fixed 4.1-4.7 us replay cost; board noise +-1.5% per check (1 sigma 0.63%), +-1% between judge clusters `sfo3`/`sfo3c`;
random 0-32 MiB layout pad moves a candidate by 1.5-2.5 us at v32 and 0.6-0.9 us at d1/v1/d32, so single-layout wins < 1.5 us (0.7 us at d1/v1/d32)
are not results; a 3 MB larger prepare() scratch buffer cost d1/v1 0.5-1.3 us with identical SASS; HBM ceiling with a TMA ring 4.2-4.6 TB/s depending
on size (66 MiB read: 3.6-3.8), and a 55 MB read from kernel entry averages about 3.5 TB/s even for a bare ring (first 36 KB lands about 4 us after launch).
These explain our H200 floor 1.41 us + MB/3.94 TB/s and say the MoE d1 floor is entry-ramp bound.

Where they win over us, in order: sk2 TMA-ring dense GEMVs at the 12-bit floor, WGS MoE with KPERM3/SC6/MFIN, fused pooler+FP32 router, vjeux
fused attention with TMA bulk-reduce merge and ZhimaoL verify kernels, per-batch-size builds (MoE builds for T = 1, 8, 16, 32+; "several % per
shape"), PDL chain trigger/pre-wait tuning. Their advice, consistent with ours: one-lineage tweaks give low single-digit percent; structural
changes (weight re-encoding, per-size builds, stream-K MoE) gave the large steps.

| candidate | mechanism | transfers? | est. gain (geomean %) | effort (days) |
|---|---|---|---|---|
| keell0renz whole `muse_decode_layer.py` as control arm | complete public stack, judge-checked 2.2641 | yes if the user accepts reuse; H100 vs H200 risk | up to +36 (2.2641/1.661); +32.8 measured for alygg77's file | 1-2 for A/B |
| per-batch-size MoE builds | compile-time variants by T | yes (idea); ours already has size plans | part of MoE +8-12 | in port |
| prepare() time budget | JIT of 1 MB source | risk: 273-312 s on their MoE file vs 300 s limit | gate, not gain | 0.5 |

## Ranked shortlist (at most 5), each with a first measurable gate

1. **Public-stack control arm (A/B before any rewrite).** Run keell0renz `kernels/muse_decode_layer.py` (and alygg77's file as second control)
   through our harness on the H100: paired cold-L2 in-layer A/B against `submission.py` per load, then decompose per component with
   `%globaltimer`/CUPTI. Gate: geomean >= +15% on H100 across the 6 loads and cold `prepare()` <= 250 s, 13 tests pass. Expected +25-33% on the
   judge (alygg77 file +32.8% measured by judge-to-judge ratio). Needs the user's go-ahead on reusing public code and on cross-problem write-in.
2. **Port the MoE part if (1) is not adopted wholesale: WGS skeleton at T>=17 (FT_T=64, 3x36 KB slots, 4 consumer WGs, stream-K cost tables,
   MFIN) with KPERM3 and SC6.** Gate 1: standalone T=256 calibrated MoE >= 1.25x faster than our production at the same bytes; gate 2: in-layer
   v32/v16 -20% MoE-attributable time. Expected +8-12% geomean (KPERM3 alone +1.3%, SC6 +0.4-0.8%); 2-4 days.
3. **Dense to the 12-bit floor: sk2 TMA-ring GEMVs (T<=32) and fused pooler + FP32 router.** Gate: in-layer dense time at d32s <= 52 us (public 51.5;
   ours 60.2) and d1s <= 35 us; correctness with the hi+lo router pair above 8 tokens and exact FP32 at T<=8. Expected +3-5% (dense) plus +1-2% (router at
   d1/v1); 2-3 days.
4. **PDL tuning on the existing chain: `launch_dependents` right after the last weight issue, exactly 2 pre-wait stages, PDL off above T=128.**
   Gate: paired in-layer A/B >= +0.5% geomean (public +0.9%; noise floor 0.7 us at d1/v1/d32, 1.5 us at v32). Effort 0.5-1 day; this is D15 with a
   known recipe.
5. **Attention: adopt vjeux fused kernel with TMA bulk-reduce merge for T<=8, ZhimaoL `vfg` for sliding verify (batch 8-64) and `wst_ct14b` for v16f.**
   Gate: sliding attention d32s <= 11 us and v16s <= 13 us in-layer (ours 15.2, 23.3), v16f attention <= 120 us (ours 156). Expected +1.5-2% sliding,
   +0.45% v16f; 3-5 days. Explicit non-goals from the data: bit-level compression below 12 bits, W4A8/FP8-weight paths, megakernel or flag-based persistent
   layer, FlashInfer/XQA MoE or attention modules (MXFP4-only, page size >= 16, JIT or uninstallable AOT).

Sources (all fetched 2026-11-01): arxiv.org/abs/2603.17435 (ZipServ), arxiv.org/abs/2504.11651 (DFloat11), arxiv.org/abs/2606.15789 (rANS tiles),
hazyresearch.stanford.edu/blog/2025-05-27-no-bubbles, arxiv.org/abs/2512.22219 and zhihaojia.medium.com (Mirage), arxiv.org/abs/2609.12379 (Forge),
developers.redhat.com/articles/2024/10/14/introducing-machete-mixed-input-gemm-kernel, github.com/sgl-project/sglang/issues/22459,
github.com/lightseekorg/tokenspeed/pull/1664, github.com/vllm-project/vllm/pull/38728, nvidia.github.io/TensorRT-LLM/blogs/XQA-kernel.html,
arxiv.org/abs/2501.01005 (FlashInfer), flashinfer-python 0.7.0.post1 wheel and GitHub release v0.7.0.post1 asset list, the repos named in section 5.
