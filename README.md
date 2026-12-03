# Open Kernel Challenge — Muse Spark Kernels

> Hand-written CUDA/Triton kernels for serving a large sparse MoE model, chasing every microsecond SGLang's baseline leaves on the table.

---

## What this is

Five inference-serving kernels for **Muse Spark Open**, a large mixture-of-experts transformer, each scored by replacing one hot path of SGLang's reference implementation and timing the result on real decode/prefill shapes. Development happened on a rented H100; every number that matters is measured on the judge's H200.

The work spans attention, dense projections, NVFP4-quantized routed experts, and a fused whole-decoder-layer path that ties all of it together under tensor- and expert-parallel sharding.

## The five problems

| Kernel | What it computes | Best result |
|---|---|---|
| `muse_decode_layer` | A full decoder layer at decode time: QKV + attention + router + MoE + norms, fused end to end | **1.765x** over baseline |
| `muse_moe_w4a16` | Top-8-of-256 routed experts, SwiGLU, NVFP4 weights | **1.806x** |
| `muse_attention_decode` | Gated GQA decode over a paged FP8 KV cache, sliding window + full attention, QK-norm | **1.588x** |
| `muse_bf16_proj` | Dense BF16 attention/MoE-block projections and the router | **1.243x** |
| `muse_prefill_layer` | The decoder layer at prefill shapes: long-context chunks as one large grouped NVFP4 GEMM | **1.313x** |

## An agent framework drives the optimization loop

The kernels above weren't hand-tuned one-off — they came out of an **autonomous agent framework** that runs the whole optimize-measure-decide loop with minimal human steering:

- **Staged, gated pipeline.** Each optimization idea is broken into stages with a measured gate: compute a theoretical bound first, implement, measure on real hardware, and only advance if the gate is cleared. A miss is closed with the measured structural reason, not abandoned mid-way.
- **Dual-hardware orchestration.** Agents iterate freely on a cheap development GPU (correctness, bisection, A/B ranking) and reserve the scarce, judged scoring GPU for the moment a design needs its real verdict — queuing one measurement job at a time and continuing other work while it runs.
- **Self-logging experiments.** Every run the agents perform is recorded as a short, structured entry — hypothesis, change, command, result, decision — building an append-only experiment ledger that later agent runs read back before proposing the next step.
- **Multi-agent execution.** A supervising agent decomposes the work into bounded tasks and hands them to executor agents, which implement a kernel variant, run correctness and performance checks, and report numbers back — the loop that took each kernel here from a plain PyTorch reference to a fused, hand-scheduled CUDA/Triton implementation.

In short: this repo is as much a demonstration of an agent framework that can autonomously drive low-level GPU kernel optimization as it is a set of fast kernels.

## Engineering approach

- **Structure over micro-tuning.** The large wins came from changing what moves through memory and when — item granularity, bytes in flight per SM, launch/dependency count, operand reuse — not from parameter sweeps. Knob-tuning (tile sizes, ring depth, CTA occupancy) is swept once per shape right before a submit, never iterated kernel-by-kernel.
- **Gate everything on the target hardware.** The development GPU is bandwidth-bound where the scoring GPU is latency-bound, so every structural idea earns a measured bound before it earns engineering time, and the real gate is always the scoring-hardware number, not the dev-box number.
- **One measurement discipline.** Every experiment is logged as a short, numbered entry: question, what changed, command, result, decision — append-only, no rewritten history of the reasoning.
- **Build to completion.** A new kernel is only compared against production once it carries the full production feature set; "closed" means a measured structural ceiling was hit, never "the draft lost."

## Layout

```
muse_decode_layer/      the fused layer kernel (carries every optimization into the score)
muse_attention_decode/  attention kernel development
muse_bf16_proj/         dense projection kernel development
muse_moe_w4a16/         routed-expert (MoE) kernel development
muse_prefill_layer/     prefill-shape layer kernel development
docs/                   design notes, measured facts, status snapshots
tools/                  harness, scheduling, and submission tooling
```

Each problem directory follows the same shape: `submission.py` (the scored kernel), `TASK.md`/`reference.py`/`checks.py` (the spec), `EXPERIMENTS.md` (the measurement log), `dev/` (iteration and frozen candidates).

## Status

Closed campaign. Final scored result: `muse_decode_layer` at **1.765x**, the others as listed above. See `docs/STATUS.md` for the full closing snapshot and `LEARNINGS.md` for the transferable technical takeaways.
