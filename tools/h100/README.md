# Rented H100 (Nebius): a local stand-in for the judge

One H100 80GB HBM3 (SXM, 132 SMs, 3.35 TB/s, 50 MB L2), shared by everyone working in this repo. Reach it with `ssh lei1liu@89.169.112.153`. Its venv `~/okc-venv` matches the judge: torch 2.14.1+cu130, triton 3.8.0, SGLang at the baselines' commit `a55ab7d` (installed without its Rust extensions), sglang-kernel 0.4.9, flashinfer 0.7.0.post1, deep_gemm, cutlass DSL 4.8.0. So every `baseline.py` runs here.

```bash
tools/h100/run.sh python tools/h100/bench.py <problem_dir> --tests --scored      # mini-judge
tools/h100/run.sh python tools/h100/bench.py <problem_dir> --file .scratch/x.py --case 'm=8,layer=router'
tools/h100/run.sh python <any script in the repo>                                # ad-hoc work
```

`run.sh` rsyncs the repo (without `.git`/`profiles`) to `~/okc` and runs the command there from the repo root, in the venv.

`bench.py` checks each case with the problem's `check_implementation`, then times CUDA-graph replays of the submission and `baseline.py` like the judge: cold L2 before every replay, the replay overhead subtracted, the speedup as the median of paired ratios with alternating order. `--scored` reads TASK.md's table and prints per-load and geometric-mean speedups; `--tests` runs TASK.md's correctness tests. For problems with judge-side steps (`case_fields` is applied; `weights_fields`, e.g. the layer problems' router-seed search, is not), extend it carefully: others use it.

The node is **preemptible**: it can be taken away at any time, along with anything stored on it.
- Source lives here; `run.sh` copies it over on every call, so code is never at risk.
- Anything a command writes on the box is at risk. Print results to stdout or write files under `h100_out/` (repo-relative); `run.sh` copies `h100_out/` back here after every command (git-ignored). Record results that matter in your EXPERIMENTS.md right away.
- If the node is lost or replaced, rebuild it with `ssh <host> 'sh -s' < tools/h100/setup.sh` (~10 min) and point `OKC_H100=user@host` at the new one.

Rules for sharing the GPU:
- Every run that executes anything on the GPU (timing, correctness checks, Triton compiles, which launch kernels) must hold `/tmp/okc_gpu.lock`: a kernel from another process during someone's timed replay inflates their numbers. `bench.py` takes it itself; wrap everything else: `flock /tmp/okc_gpu.lock python my_script.py`. Pure CPU work (editing, the interpreter harness) needs no lock.
- Keep each locked run to a few minutes so others are not starved; split long sweeps into several runs.
- The 80 GB of GPU memory is shared too: free large allocations promptly (layer problems' KV caches are big).
- Don't leave processes running on the GPU; free large allocations.

Calibration: muse_bf16_proj E05's plans measured 1.151× here vs 1.1675× on the judge's H200, with per-shape speedups close (router m=8: 4.25× here, 4.15× judge). Rankings of configurations carry over; absolute numbers do not (H200 has 1.43× the bandwidth and a larger L2). Confirm wins with `okc check` before submitting.
