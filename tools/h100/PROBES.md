# Fast H100 iteration and ready queue

The queue executes reviewed independent experiments through the existing `run.sh --lock`.
It does not choose hypotheses, run the judge, or decide that a family is closed.
The coordinator decides what is ready; owners keep preparing the next small experiment
while the worker executes. There is no new mandatory deadline or utilization target.

## Start with the smallest useful measurement

1. Reuse a production input/control and write the question and comparison before running.
2. Compile and launch one representative shape on H100 early. Python `py_compile`
   does not validate embedded CUDA. Check addressing, graph capture, resource capacity
   and a short paired sample before writing a multi-shape harness.
3. If still promising, add exact traffic/core counts, relevant shapes and paired seeds.
   Use more repetitions for close decisions; a large failure usually needs less sampling.
4. Save small stable gains as candidates. The >=2% policy applies to complete promotion
   candidates, not every diagnostic. Evaluate combinations before the daily judge decision.

Do not create a 400-line harness when an existing input plus one stripped kernel can
answer the current question. A cheap barrier-only probe can precede full row processing;
preserve relevant geometry/residency and explain what it does and does not bound.

## Shared Python harness

Problem scripts add `tools/h100` to `sys.path` and import `Probe`. Only GPU methods import
Torch/CuPy. Timing delegates to the existing `bench.Timer` graph capture, cold-L2 flush
and replay-overhead estimate; raw alternating samples and paired differences are saved.
Non-positive net times are retained and marked unusable for ratios rather than clamped.

```python
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]  # adjust for the script's depth
sys.path.insert(0, str(ROOT / "tools/h100"))
from probe import Probe

# Define source, inputs, reference, candidate() and incumbent() in this script.
# Enter the context before compilation so errors also produce an artifact.
with Probe("Hxx", __file__) as probe:
    module = probe.compile(SOURCE, options=("--std=c++17", "-arch=sm_90a"))
    kernel = module.get_function("candidate")
    with probe.phase("checking"):
        # Probe.launch binds CuPy to Torch's CURRENT stream, including graph capture.
        # Pass pointers/scalars explicitly (np.uint64 / np.int32 / np.float32).
        # Generate/check real data and repeat outputs here before timing.
        resources = probe.resources("candidate", kernel, threads=128, dynamic_shared=SMEM)
        probe.check("output", check_output(), reason="matches the problem checker")
        probe.check("resident_capacity", resources["block_capacity"] >= GRID,
                    reason="required for cooperative launch")
        probe.check("shared_estimate", resources["static_shared_bytes"] == EXPECTED,
                    kind="diagnostic", reason="report compiler padding; capacity checked separately")
    timing = probe.paired("representative", candidate, incumbent, reps=8)
    # A diagnostic result is evidence, not a promotion or architecture rejection.
    probe.conclude("diagnostic_complete", "record result and decide next measurement")
```

`resources()` reports ordinary block occupancy. Cluster-aware occupancy and problem
specific safety/numerical checks remain the owner's responsibility. The harness does
not infer that a small spill or register difference is automatically disqualifying.
Use `check(..., kind="validity")` for actual invalidity or required residency/safety;
`diagnostic` for estimates and performance observations; `promotion` for full-candidate
acceptance checks. A failed validity check stops timing and saves `invalid_probe`.
Compiler/runtime errors save `execution_error`. Other outcomes are `diagnostic_complete`,
`implementation_failed`, `promising`, and `promotion_ready`; the last requires explicitly
passing promotion checks. None authorizes an official submission automatically.

Every phase is timestamped and emitted as `OKC_EVENT {json}`. Default structured output
is `h100_out/runs/<run-id>/result.json`, including checks, resource records, samples,
script hash and error/conclusion. Use the context manager so failure artifacts survive.
Existing probes continue to work without conversion; the transport still reports their
sync/wait/acquired/released/copy-back phases, but cannot invent internal phases.

## Queue commands

Commit the problem's pending experiment entry, probe/dependencies, and a small manifest
(normally `<problem>/dev/queue/Hxx.json`). Pick a fresh H ID and workspace. Example
manifest, with placeholder ID/path replaced by real ones:

```json
{
  "problem": "muse_bf16_proj",
  "experiment": "Hxx",
  "owner": "bf16 owner",
  "workspace": "bf16-hxx-smoke-machine1",
  "question": "Does the measured handoff leave room for the complete kernel?",
  "independent": true,
  "priority": 10,
  "argv": ["python", "muse_bf16_proj/dev/my_probe.py"]
}
```

`independent: true` means this exact experiment is already reviewed and does not need
another queued result to become valid. It is not permission for the worker to invent
follow-up runs. Higher integer priority runs first, FIFO within a priority.

```sh
export OKC_H100_IDENTITY=/Users/cokeice/.ssh/nebius_personal
python3 tools/h100/ready_queue.py add muse_bf16_proj/dev/queue/Hxx.json
python3 tools/h100/ready_queue.py status
python3 tools/h100/ready_queue.py work
```

`work` drains the current ready pool and exits when empty. `work --watch` explicitly
keeps a foreground worker available for newly added independent jobs until Ctrl-C.
Run it in a visible terminal/session, not an unobserved background process. Stop it
before a user-requested pause. A second worker on the same common Git directory is
rejected; workers on other machines are still serialized by the remote GPU lock.

Enqueue freezes **committed HEAD**, records script and whole-source hashes, and rejects
dirty problem/tools paths, duplicate experiment IDs/workspaces or non-pending entries.
Later worktree edits cannot change the queued source. Each job has its own snapshot
and copy-back directory. All execution uses `run.sh --lock`; no additional remote
waiter is needed for this first version because dispatch immediately follows copy-back.
The in-memory/SQLite ready pool may contain several independent jobs.

The worker continues after an ordinary nonzero result from an independent experiment.
A nonzero return code does not declare architecture failure. On a signal, lost worker
or SSH exit 255, the job remains `running` with unresolved remote state and dispatch
stops. Check the remote lock/processes before resolving; there is no automatic retry:

```sh
python3 tools/h100/ready_queue.py resolve RUN_ID --reason "Confirmed remote lock free; recorded partial result"
python3 tools/h100/ready_queue.py cancel RUN_ID --reason "User paused before dispatch"
```

`cancel` applies only to ready jobs. On interruption, inspect captured events/logs and
the remote result directory; incomplete copy-back may need ordinary manual recovery.
Corrections use a new H entry/manifest and preserve earlier attempts.

## Status and evidence

`status` shows counts, worker activity, each job's state, latest stage and its locally
received timestamp. Typical stages are `ready`, `dispatching`, `syncing`, `waiting_gpu`,
`acquired`, `preparing`, `compiling`, `checking`, `benchmarking`, `probe_finished`,
`released`, `copying_back`, and `completed`/`failed`. Legacy scripts only emit the
transport stages. Report "developing; no ready experiment" when that is the truth.

Queue state is stored in the common Git directory (`okc-h100-queue.sqlite3`); it is not
mirrored to the VM or GitHub. Full stdout and the frozen source live under ignored
`h100_out/queue/<run-id>/`. For a terminal job, export the compact evidence before
committing the problem's result:

```sh
python3 tools/h100/ready_queue.py export RUN_ID
```

This creates `<problem>/dev/results/<H-id>/` with commit/command/hash metadata,
timestamped events, stdout, and the shared harness result (including raw samples) if
present. It refuses to overwrite an existing export. For legacy probes, also copy
the referenced result JSON from the job's copy-back directory into that evidence
folder. Fill `EXPERIMENTS.md` and commit only that problem's files. The next independent
GPU job may already be executing while the previous owner analyzes the result.

Keep the existing single GPU lock, cold-L2 timing, exact correctness, real routing,
and official immutable-snapshot/deduplication workflow. The queue improves handoff
and evidence capture; it does not make H100 and H200 identical or replace the judge.
