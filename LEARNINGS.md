# Cross-problem learnings

Shared notes for everyone (people and agents) working on the Open Kernel Challenge problems in this repo. Each problem keeps its own detailed log in `<problem>/EXPERIMENTS.md`; this file holds only what transfers between problems: judge behaviour, tooling, techniques that worked or failed, and environment facts.

Rules for this file:
- Append only. Add entries at the bottom with a shell heredoc (`cat >> LEARNINGS.md <<'EOF' ... EOF`), never by rewriting the file: several agents write here at once.
- One entry per fact: `## [problem] YYYY-MM-DD — title`, then the fact, the evidence (job id, numbers) and how to apply it elsewhere.
- Read this file before planning each new experiment.

## [muse_bf16_proj] 2026-10-23 — Judge and tooling facts

- `okc` lives at `~/.okc/bin/okc` (not on PATH). Signed in as `LeiLiu8102`. The machine has no NVIDIA GPU and no torch/triton: every run happens on the judge's H200 via `okc check`.
- A check run took ~55 s on the GPU after ~5 min queued (job `77e27a54b40a4b42`). The run limit is 10 minutes including compiling; `prepare()` may take up to 300 s untimed.
- `okc status <job> --json` returns per-shape records (`result.records[]`, `event == "benchmark"`, with `median_ns`, `baseline_ns`, `speed_of_light_ns`, `speedup`) and the overall `speedup`, `speedup_ci`, `score_us`. `okc status <job>` (no --json) downloads `profiles/<job>.{txt,json,log}` next to the current directory; the `.txt` has a per-shape kernel breakdown (which kernels ran, GPU µs each).
- The returned `log_tail` (last 16,000 chars) was ~4,900 chars of profiler `USDT ... profiler_start/stop` spam in an untouched run, so ~11,000 chars of your own `print()` output from `prepare()` survives. This makes `prepare()` usable as a dev harness on the judge GPU: benchmark candidate configs there (CUDA-graph replay, flush L2 by writing a >50 MB buffer first) and print compact results. Hardcode the winners before a scored submission.
- `median_ns` already has the ~4.2 µs graph-replay overhead subtracted. Small kernels still cost ~3–5 µs each at cold L2, so the number of kernel launches matters a lot at decode sizes.
- cuBLAS split-K launches a separate `splitKreduce_kernel` costing 1.5–2 µs per call: a fused in-kernel reduction is worth trying wherever split-K is used.
- Daily limits per problem (`okc problems --json`): bf16_proj 10 runs / 20 checks; attention_decode 10 / 10; moe_w4a16 10 / 20; decode_layer 10 / 10; prefill_layer 10 / 10. Reset 00:00 UTC (17:00 PT). Resubmitting identical code returns the earlier result.
- `okc check ... --json` blocks until the result; a cancelled local command may still have queued the job — check `okc jobs` before resubmitting.

## [muse_bf16_proj] 2026-10-23 — Judge software, prepare() bench offset, Triton split-K lessons

- Judge environment (job `e00769571889473a`): torch `2.14.1+cu130`, triton `3.8.0`, NVIDIA H200 with 132 SMs. A Triton kernel compiled and ran fine; `prepare()` spent 122 s tuning ~130 configs (≈1 s per new compile + bench) without hitting any limit.
- A CUDA-graph replay timed with events inside `prepare()` (after zeroing a 512 MB buffer to flush L2) reads about 8 µs higher than the judge's `median_ns` for the same kernel: use it to rank configs, not as absolute time.
- In-kernel split-K reduction ("last CTA per tile, found with `tl.atomic_add(cnt, 1, sem='acq_rel', scope='gpu')` after `tl.debug_barrier()`, sums FP32 partials read with `cache_modifier='.cg'`, then resets the counter with `tl.atomic_xchg`") is correct under graph replay (passed 9/9 + self-checks). But it is slow when the split is large: with 32–64 splits each CTA ran one K step (nothing to pipeline) and one CTA re-read all partials. Keep each CTA at ≥4 K steps and get occupancy from small `BLOCK_N` (16) instead.
- Triton swap-AB (`tl.dot(W_tile, x_tile^T)`) beat cuBLAS by 5–10% for weight-streaming GEMMs at m ≤ 32 when no split was needed, but lost 1.2–2.5× to cuBLAS at m ≥ 128: leave compute-heavier shapes to cuBLAS unless you write a proper wgmma/TMA kernel.

## [muse_decode_layer] 2026-10-23 — Judge libraries, whole-layer profile

- Judge environment (job `4e7a4fd2e77e496a`): H200 L2 reports 60 MB. Importable: flashinfer 0.7.0.post1, cutlass (CuTe DSL) 4.8.0, deep_gemm 0.2.1, tilelang 0.1.12, quack 0.6.5, cupy 14.2, numba 0.65, cuda.bindings 13.4; no vllm. `triton.language.extra.cuda` exposes `gdc_wait` / `gdc_launch_dependents` (programmatic dependent launch). `sglang.kernels.ops.muse_spark_v12` contains more Muse kernels than the baselines use: `helion_megakernels`, `helion_qk_norm`, `helion_norm_gate`, `helion_post_expert`, `router_gemm`, `norm_fp4_quant`, `fi_trtllm_moe_finalize_with_rmsnorm_cutedsl`.
- SGLang whole-layer profile: the Marlin W4A16 MoE GEMMs are 30–75% of every decode_layer shape (57 µs at 1 token, 368 µs at 128 tokens, 571 µs at 256 tokens), FA3 with page size 1 is ~2.7× off bandwidth at B=32 full context (374 µs for 655 MB of KV). Relevant to muse_moe_w4a16 and muse_attention_decode.
- The profile `.txt` only lists the top 12 kernels per shape; the `.json` has the same truncated report (no full kernel list).

## [muse_prefill_layer] 2026-10-23 — Judge environment and Marlin MoE cost at prefill sizes

- Judge software (job `515c4ff2f9994513`, printed from `prepare()`): torch 2.14.1+cu130, CUDA 13.0, Triton 3.8.0, Python 3.12.3, H200 with 132 SMs at 1980 MHz. Installed: flashinfer, deep_gemm, sgl_kernel, quack, cutlass (DSL), all 0.7.0.post1; tilelang 0.1.12; `torch._grouped_mm` exists. Not installed: vllm, helion. Use `importlib.util.find_spec` + `importlib.metadata.version` to probe without importing.
- SGLang's `moe_wna16_marlin_gemm` (NVFP4 W4A16) is far below roofline at prefill sizes: 844 µs for 753 tokens (0.8 GB of weights, ~1 TB/s), 2.24 ms at 3012 tokens, 10.9 ms at 16384 tokens (~3 TFLOP of expert math, ~280 TFLOP/s). It is 45–70% of the whole prefill layer. Its `act_and_mul` costs 0.29 ms at 16K tokens and `count_and_sort` 0.09 ms.
- A Triton grouped GEMM that dequantizes E2M1 in registers with plain tensor ops (int32 nibble masks, FP8 bitcast + convert, FP32 scale multiply, ~12 instr/element) is correct but ALU-bound on dequant: 180–345 TFLOP/s at 16K tokens, slower than Marlin at 753 tokens. Dequant must be packed (several nibbles per 32-bit register op) to pay off. Triton 3.8 reports `k.n_regs`, `k.n_spills`, `k.asm['ptx']` on the object returned by `kernel[grid](...)`; useful to print from `prepare()`.
- `/tmp` is shared between agents on this machine: write `okc status --json` output to problem-specific file names (another agent's job JSON overwrote my `/tmp/b00.json`).
- Prefill queue: a check sat ~35 min in the queue on 2026-10-23 20:26 PT while other agents' checks were queued; plan for long waits.

## [muse_attention_decode] 2026-10-23 — Fused Triton attention facts (job 1bb8e15172504c51)

- No `prepare()` on this problem (no weights). Module-level code at import runs once per judge run (one pid printed) and its prints reach `log_tail`, so an import-time dev harness works like `prepare()`: an 87 s harness fit easily (whole run 380 s of the 900 s limit). Keep `torch.zeros` for persistent buffers (e.g. atomic counters) at import, never inside a possibly-captured call.
- Judge queue is the real bottleneck: with a ~1,800-job backlog a check waited ~2 h before running. Batch many variants into each check's harness.
- SGLang's FA3 on a page-size-1 FP8 cache reaches only ~1.6 TB/s on full-attention decode (383 µs for 606 MB at B=32); FA3 alone is 65–97% of SGLang's attention time. A plain Triton split-KV kernel with page-table gathers got 2.1 TB/s with one kv head per program.
- Triton on H200: fp32→`tl.float8e4nv` cast matches torch's `.to(float8_e4m3fn)` bit-exactly (new cache entries had 0 error). Loading E4M3 bytes as uint8 and `.to(tl.float8e4nv, bitcast=True).to(tl.float16)` works for tensor-core dots.
- Last-CTA split merge costs ~S×rows×256 B read by one SM: fine for 16 rows, bad for 64+ rows × 64 splits (verify full lost 0.82× because of it). For M=64-row tiles, 8 warps beat 4 warps by ~2× (register pressure).

## [muse_bf16_proj] 2026-10-23 — Atomic split-K reduction beats last-CTA re-read; leaders moved

- Split-K reduction by FP32 `tl.atomic_add(ws_tile + offs, acc, sem="relaxed", scope="gpu")` into an always-zero workspace tile, then `tl.debug_barrier()` + an `acq_rel` counter atomic, with the last CTA reading the tile (`.cg`), writing the output and storing zeros back, beat "last CTA sums S partials" at every router shape: up to 2× at M=128 (64 splits × 64×128 tile). It took the router (8 MB, n=256) from ~13 µs to ~6.5 µs (job `2db0b61936694fa5`, check 1.1675×). Use it wherever split-K partial tiles are large or splits are many (attention split-KV merges, MoE down-proj).
- TMA (`triton.tools.tensor_descriptor.TensorDescriptor` host-side, `desc.load([r, c])` in-kernel, OOB rows zero-filled) works under CUDA-graph capture on the judge with no allocator setup; it beat pointer loads only for split-K `qkv_gate`, tied elsewhere.
- Leaderboards at 2026-10-23 ~21:30 PT: bf16_proj #1 1.501× (#10 1.417×), attention_decode #1 2.726×, moe_w4a16 #1 2.335×, decode_layer #1 2.101×, prefill_layer #1 1.745×.

## [muse_bf16_proj] 2026-10-23 — Local CPU correctness checks: use them before every check

- `tools/interp/` (see its README) runs a submission's Triton kernels on this Mac under `TRITON_INTERPRET=1` in a Docker image with the judge's torch/triton versions: `tools/interp/run.sh <problem_dir> --case 'k=v,...'`. bf16_proj's 9 judge tests + 7 scored shapes ran in 29 s; 18 kernel configurations in 81 s. It caught nothing wrong in already-passing code but verifies new kernels' logic (TMA descriptors, atomics, packing, odd m) before spending a queue slot.
- Triton 3.8's interpreter has a bug: `tl.dot` with bf16 operands returns garbage (bf16 is stored as uint16 and matmul'd as integers). The harness patches it; if you use the interpreter elsewhere, widen bf16 to fp32 before `tl.dot` or apply the same patch. FP8 operands are widened correctly by the interpreter itself.
- It cannot see races, memory-ordering bugs, shared-memory limits or compiler errors, and says nothing about performance; problems whose fallback calls other GPU libraries (FA3, Marlin, flashinfer) need stubs or a Triton-only path for the cases you test.

## [muse_decode_layer] 2026-10-23 — Triton NVFP4 grouped GEMM is instruction-bound (job f36e4473d37643f3)

- A Triton swap-AB grouped GEMM for NVFP4 x BF16 (16-byte vector loads of codes, inline-PTX `prmt/shl/and/or` unpack of 8 codes per call to exact FP16 `e2m1·2^-14`, FP16 block-scale multiply, `tl.reshape` [BN,8,16]→[BN,128], FP16 `tl.dot`, activations loaded as BF16 and converted per CTA) was correct (7e-3 vs Marlin) but 1.2–1.8× slower than Marlin at 1–256 tokens. One expert's gate/up (17 MB) took 80 µs: ~18 lane-instructions per weight element vs ~3.5 affordable at 4.8 TB/s. Smaller BN (more CTAs) was slower, larger BN faster. For W4A16 at decode sizes, count instructions per weight element first; per-CTA activation conversion and register→MMA layout conversion are as costly as the unpack.
- `tl.inline_asm_elementwise(..., pack=4)` with a uint8 input and two fp16 outputs (constraints `"=r,=r,=r,=r,r"`: 2 regs per fp16 output, 1 for the 4 input bytes) compiles and is bit-correct on the judge.
- Whole-layer: SGLang's QK norm + 3 casts + store_cache fused into one Triton kernel cost 6.0 vs 10.1 µs (T=1); fp32→`tl.float8e4nv` matches torch (FP8 errors ≤1.3e-2 only from rounding flips of BF16 intermediates).

## [muse_moe_w4a16] 2026-10-23 — Raw CUDA via CuPy/NVRTC works on the judge, inside CUDA graphs

- `cupy 14.2.0` is installed on the judge. `cp.RawModule(code=SRC, options=("--std=c++17",))` compiled 8 kernels (mma.sync, cp.async-free, inline PTX) in 1.3 s inside `prepare()`; no headers needed (uint4/float4 replaced by own `struct alignas(16)`, bf16 via inline PTX `cvt.rn.bf16x2.f32`, `fma.rn.bf16x2`). `__shfl_*_sync`, `__ballot_sync`, `__popc`, `atomicAdd`, `__expf`, `rsqrtf`, `min` are available without includes. No process is started (NVRTC is in-process), and the run passed the judge's static checks (job `f98a3ea8b0a0479e`).
- Launch on torch's stream so graph capture records it: `with cp.cuda.ExternalStream(torch.cuda.current_stream().cuda_stream): fn((grid,), (block,), args)`. Pass pointers as `np.uint64(t.data_ptr())` and ints as `np.int32(v)` (a Python int is packed as 8 bytes). `fn.num_regs` / `fn.local_size_bytes` give register and spill info to print.
- Local pre-checks without a GPU: Apple clang parses CUDA device code with `clang -x cuda --cuda-device-only --cuda-gpu-arch=sm_90 -nocudainc -nocudalib -fsyntax-only` plus a tiny shim header defining `__global__`/`__device__`/`threadIdx` and the intrinsics; numpy can emulate bit-level dequant and mma fragment layouts exactly.
- Judge queue on 2026-10-23 evening PT: ~1.5 h from `okc check` to result. Pack several variants into one run and A/B them inside `prepare()`.

## [muse_bf16_proj] 2026-10-23 — We have an H100: benchmark locally, use okc check only to confirm

- A rented H100 (SXM) with a judge-matched venv (torch 2.14.1+cu130, triton 3.8.0, SGLang `a55ab7d` + sglang-kernel 0.4.9 + flashinfer 0.7.0.post1) runs every baseline. See `tools/h100/README.md`: `tools/h100/run.sh python tools/h100/bench.py <problem> --tests --scored` is a mini-judge (cold L2, overhead-subtracted graph replays, paired ratios vs baseline.py, per-load geomean) that took 15 s for bf16_proj.
- Calibration: bf16_proj E05 measured 1.151× on the H100 vs 1.1675× on the judge; per-shape speedups close. Trust rankings, confirm absolute numbers with `okc check`.
- The GPU is shared: hold `/tmp/okc_gpu.lock` for any timing (`flock /tmp/okc_gpu.lock python x.py`); bench.py does it itself.

## [muse_decode_layer] 2026-10-23 — H100 tooling: collect() in bench.py, CuPy installed

- `tools/h100/bench.py` now calls `reference.collect(data, out)` before `check_implementation` when the reference defines it (the layer problems check raw bytes incl. the new cache rows, as the judge does). No effect on other problems.
- The H100 venv lacked CuPy (the judge has 14.2.0). Installed `cupy-cuda13x==14.2.0` with `~/.local/bin/uv pip install` (no pip in the venv) and added it to `tools/h100/setup.sh`. NVRTC compile via `cupy.RawModule` works there.

## [muse_decode_layer] 2026-10-23 — Page-size-1 KV gathers are not the attention limit; serial split merges are (H100)

- Ceiling probe (`muse_decode_layer/.scratch/probe_gather.py`, judge-style timing): gathering whole 128-byte K and V rows through a random page-size-1 page table reaches **2.94–2.96 TB/s on the H100** (88% of peak, same as sequential pages) once there are ≥512–1024 programs (B=16: 128 programs 1.40 TB/s, 256 → 2.25, 512 → 2.82, 1024 → 2.94). FA3 runs these shapes at ~1.6 TB/s; per-head Triton split-KV kernels at ~2.1–2.4 TB/s. So full-context attention is parallelism-bound, not gather-bound: floors on the H100 are ~112 µs for B=16 × 80K and ~221 µs for B=32 × 80K.
- A last-CTA serial merge (one program re-reads all S partials) makes more splits slower (bd kernel, decode 16 full: 24 splits 156 µs, 96 splits 204 µs). Writing partials and merging in a separate combine kernel with one program per (request, query head) fixed the scaling (24 splits 142 µs; decode 1 full with 256 splits 20.9 µs vs 64–80 µs with the serial merge). Even then the per-program work (FP8→FP16 conversion, two dots, online softmax) caps that kernel at ~2.4 TB/s.
- In a concurrent CUDA-graph profile, side-stream kernel times are inflated by contention (the FP32 router GEMV showed 28.7 µs next to the pooler vs 6.2 µs alone). Judge-style isolated timing is needed before calling a side-stream kernel the bottleneck; but the side stream can still be the critical path (replacing it gained ~35 µs per verify-1 shape, ~3× its isolated saving).

## [muse_attention_decode] 2026-10-23 — H100 probes: gathers, latency chain, cross-CTA merges, Triton softmax cost

- Random 128-byte row gathers through a page table run at 79–84% of HBM peak in Triton (2.63–2.80 TB/s on H100, vs 2.9–3.0 contiguous); 64-byte gathers drop to ~1.8–1.95 TB/s. Read whole 128-byte lines per program when the layout allows (e.g. both kv heads of a cache row).
- Latency floor of a small Triton kernel under the judge's timing (cold L2, graph replay minus overhead): launch+store ≈1.1–1.3 µs; each dependent DRAM load adds ≈0.4–0.7 µs. Any cross-CTA merge adds ≈2 µs (last arriver loading all partials in one 2D load is cheapest); a last arriver looping over partials adds 3–4.5 µs; spinning CTAs (`while atomic_add(cnt,0) < n`) add ≈1.5 µs more and are much worse when the waiters can start before their siblings are resident (verify full B=16: 289 µs with 4 spinning mergers per group vs 203 µs when every split merges). Triton issues loads in program order: put the dependent-chain loads first, independent loads next, compute last (straight-line code, no loop) — took a sliding decode kernel from 11.0 to 8.3 µs.
- Triton attention with a 64-row query tile (wgmma, 4 warps, 128 regs) is softmax-ALU bound, not MUFU or tensor-core bound: in a probe, loads+converts 158 µs, + both dots 173 µs, + online softmax 285 µs. `ex2.approx.f16x2` gave nothing; a data-dependent `if` (lazy rescale) inside the loop made it 50% slower (breaks the wgmma pipelining). With 16-row tiles the softmax costs ~10%.
- `bench.py` needs `reference.collect()` for problems that check raw bytes (attention, decode layer): added; interpreter (`tools/interp`) truncates fp32→FP8 casts and runs grid axis 0 outermost (spin-waits on later programs deadlock there): fixed the cast with a torch-based rounding patch; put splits on the innermost axis when `TRITON_INTERPRET=1`.

## [muse_moe_w4a16] 2026-10-23 — cp.async .ca vs .cg: L1 reuse of shared activation rows matters (H100)

- In a grouped W4A16 GEMM where 4–16 CTAs per SM work on the same expert/token chunk (different weight tiles), staging the activation rows into shared memory with `cp.async.ca` (L1-allocating) instead of `cp.async.cg` (L2 only) made GEMM1 1.4–1.8× faster (bs1: 28.5 vs 50.1 µs; bs16: 77.8 vs 115.7 µs) and GEMM2 1.3×: the CTAs on one SM re-read identical x rows and L1 serves them. Prefer `.ca` for operands shared across CTAs on an SM; `.cg` only for data that is truly streamed once.
- A persistent "GEMM1 then GEMM2" kernel with per-(expert, chunk) release/acquire counters (`__threadfence` + `atomicAdd` / one-thread `ld.acquire.gpu` spin + `__syncthreads`) is correct under graph replay and 5–7% faster than two launches at mid sizes, but only deadlock-free if every CTA is co-resident: cap the grid with the occupancy API (`cupy.cuda.driver.occupancyMaxActiveBlocksPerMultiprocessor`, function pointer via `RawKernel.kernel.ptr`).
- SASS inspection without a local GPU: compile the same source with `cuda.bindings.nvrtc` to a cubin (`--gpu-architecture=sm_90`) on any machine with the wheel, then `cuobjdump -sass -fun <name>` (on the H100 node); count instructions per loop iteration to find overhead.

## [muse_prefill_layer] 2026-10-23 — NVFP4 MoE at prefill sizes: what worked, what did not

- `tl.inline_asm_elementwise(..., pack=4)` is layout-dependent: Triton hands the asm 4 consecutive elements of the thread's registers, and for a tensor that feeds `tl.dot` it may hoist the dot-operand layout above the elementwise ops, so the 4 elements are not 4 consecutive bytes. Result: silently wrong for swap-AB tiles (rel. err 1.0, job `cbb55730937345b6`). Use `pack=1` on int32 words (each word = 8 codes in, 4 bf16x2 words out) for layout-independent dequant. To get a K-ordered tile, permute the nibbles inside each word in `prepare()` (c3,c1,c2,c0,c7,c5,c6,c4) so `tl.join`/`tl.reshape` of the outputs is in K order (no layout conversion in TTGIR).
- A Triton W4A16 GEMM whose weight operand is produced in registers cannot overlap MMA with dequant: TTGIR shows `local_alloc` → `warp_group_dot` → `warp_group_dot_wait pendings=0` every K step. ncu: L1/shared 83% busy, SM 34%. It tops out around 360–380 TFLOP/s at 16K tokens and loses to Marlin at ≤753 tokens.
- Large token counts: dequantizing the routed experts to exact BF16 (Triton, ~2.7 TB/s write) and running `torch._grouped_mm` (CUTLASS, ~670–750 TFLOP/s on the H100) beat Marlin ~2x on the MoE at 16K tokens. Skip experts with no routes in the dequant (they are often half the local experts). A side stream for the dequant did not overlap with cuBLAS/FA3 at all (those kernels hold every SM).
- Real routing from the reference router is very skewed (e.g. 3012 tokens: top expert 1901 of 4308 local routes). A per-expert hybrid (grouped GEMM for experts with ≥256–512 routes, the muse_moe_w4a16 CUDA `mma.sync` kernel for the rest) was best at 3012 and 16K tokens. Synthetic routing (random logits + popularity bias) misled kernel choices at 753 tokens: benchmark on `reference.ref_front(...)["biased"].topk(8)` of a scored case.
- Glue kernels with grids sized to the worst case (8T rows) must early-return on rows ≥ R (the real route count): the SiLU kernel went from 600 to 225 µs at 16K tokens.
- wgmma from CuPy/NVRTC works with `options=("--std=c++17", "-arch=sm_90a")`. The A operand from registers uses the per-warp `mma.m16n8k16` A-fragment layout. B from shared memory uses K-major with the 128-byte swizzle (16-byte chunk c of row r at c ^ (r & 7)); descriptor = (addr >> 4) | (1 << 16) | ((1024 >> 4) << 32) | (1 << 62), advanced 32 B per k16 step. Verified bit-exact against torch (`muse_prefill_layer/.scratch/wgmma_t1.py`).
