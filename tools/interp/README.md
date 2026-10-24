# Local correctness checks without a GPU

The judge queue can take hours, so catch logic bugs locally first. This runs a submission's Triton kernels on the CPU with Triton's interpreter (`TRITON_INTERPRET=1`), in a Linux container with the judge's versions (torch 2.14.1, triton 3.8.0).

```bash
docker build -t okc-interp tools/interp           # once (Docker Desktop must be running)
tools/interp/run.sh <problem_dir> [--file submission.py] --case 'm=1,layer=qkv_gate' --case '...'
```

Each `--case` is passed to the problem's `reference.generate_input` (plus `device="cpu"` and a seed); the problem's own `check_implementation` judges the output. Files must live inside the repo (it is mounted at `/work`); put throwaway copies in `<problem>/.scratch/` (git-ignored).

What it does:
- GPU-only packages (`sglang`, `sgl_kernel`, `flashinfer`, `deep_gemm`, ...) are import stubs that raise if called; `_bf16_gemm_dispatch_impl` is mapped to `F.linear`. A submission whose fallback path calls another GPU library needs a stub added in `run_check.py`.
- `torch.cuda.synchronize` is a no-op; `torch.cuda.*` timing/graphs are not available, so run with any in-`prepare()` tuning switched off.
- Fixes a Triton 3.8 interpreter bug: `tl.dot` on bf16 operands multiplied raw `uint16` bits. The harness widens bf16 to fp32 first.

What it catches: indexing, masks, out-of-bounds, layout/packing math, split-K and atomic-reduction logic, precision against the reference.
What it cannot catch: races and memory ordering (programs run one after another), shared-memory limits and other compiler errors, anything about speed. Expect bf16 outputs to show ~4e-3 relative error: the interpreter's fp32→bf16 cast truncates instead of rounding (the GPU gives ~1e-4).

`bf16_plans.py` is an example of checking specific kernel configurations directly (muse_bf16_proj).
