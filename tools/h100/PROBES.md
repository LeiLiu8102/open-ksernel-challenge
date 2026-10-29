# Fast H100 iteration and ready queue

The queue executes reviewed independent experiments through the existing `run.sh --lock`.
It does not choose hypotheses, run the judge, or decide that a family is closed.
Each problem owner reviews and queues its own independent experiments; the coordinator
sets cross-problem priorities and handles official judge jobs. Owners interpret their
own results while the worker executes other ready jobs. There is no mandatory deadline
or utilization target. This is the only queue/operations workflow; do not add a second scheduler.

## Owner loop

1. Read the selected problem's compact context, spec and relevant evidence. Design the
   smallest useful probe and preregister its fresh H entry, inputs, command and gates.
2. Path-limit commit that pending entry, probe/dependencies and manifest. This source
   preregistration commit is allowed before results because queue admission freezes HEAD.
3. Call `add` yourself. One shared `work --watch` worker runs when the VM is available;
   stay active with `wait RUN_ID --timeout 300` and inspect the result when it returns.
   A timeout is not completion; continue useful preparation or wait again.
4. Interpret the numbers, update the problem's Backlog, then call `finish` with the
   analysis and decision. It exports evidence, fills Result/Analysis and commits only
   the owned problem. Prepare another experiment only after finishing this one.

Owners do not wait for coordinator approval or result relays during routine local work.
The coordinator checks `status`, wakes owners whose results await analysis, and reassigns
idle agent slots to independent hypothesis preparation. Do not start GPU work while the
user has stopped the VM; prepare code and reasoning locally.

## Start with the smallest useful measurement

1. Reuse a production input/control and write the question and comparison before running.
2. Compile and launch one representative shape on H100 early. Python `py_compile`
   does not validate embedded CUDA. Check addressing, graph capture, resource capacity
   and a short paired sample before writing a multi-shape harness.
3. If still promising, add exact traffic/core counts, relevant shapes and paired seeds.
   Use more repetitions for close decisions; a large failure usually needs less sampling.
4. Save small stable gains as candidates. The >=2% policy applies to complete promotion
   candidates, not every diagnostic. Evaluate combinations before the daily judge decision.

Retention has no universal minimum effect size. Use paired samples with uncertainty,
independent inputs/sessions and a stated regression-risk limit. A positive estimate
whose interval crosses zero is provisional; do not label it a performance failure
solely because it misses an arbitrary 0.2% or 2% threshold. Correctness and actual
launch safety remain hard gates. For existing atomic reductions, repeated formal
checker success may be the appropriate validity test; raw-byte equality is a diagnostic
unless exact determinism is a real algorithmic requirement. Check the control symmetrically.
If a historical gate was too strict, preserve its result and register the revised
decision rule before collecting independent confirmation; never silently lower a gate
after seeing that run's data.

When a change provably leaves some dispatched paths identical, changed-path weighted
attribution may help size a small effect without adding noise from unrelated A/A paths.
Label that attribution explicitly, retain full observed timings when collected, and
still validate a composed candidate with the normal complete correctness/scored run.
It does not authorize skipping real work, changing the official harness, or claiming
an attributed estimate as an official score.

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

`independent: true` means the owner has reviewed this exact experiment and it does not need
another queued result to become valid. It is not permission for the worker to invent
follow-up runs. Both `python` and `python3` are accepted. Higher integer priority runs first, FIFO within a priority.

```sh
export OKC_H100=lei1liu@89.169.110.239  # use the currently confirmed endpoint
export OKC_H100_IDENTITY=/Users/cokeice/.ssh/nebius_personal
python3 tools/h100/ready_queue.py add muse_bf16_proj/dev/queue/Hxx.json
python3 tools/h100/ready_queue.py status
python3 tools/h100/ready_queue.py work
python3 tools/h100/ready_queue.py wait RUN_ID --timeout 300
```

`work` drains the current ready pool and exits when empty. `work --watch` explicitly
keeps a foreground worker available for newly added independent jobs until Ctrl-C.
Run it in a visible terminal/session, not an unobserved background process. Stop it
before a user-requested pause. A second worker on the same common Git directory is
rejected. Designate one dispatching checkout across machines; do not combine the shared
worker with other workers, manual runs or manual prequeues. The project-wide limit is
one GPU holder and at most one remote waiter, not a requirement to create a waiter.

Admission requires explicit `OKC_H100`; there is no silent queue endpoint default.
Endpoint and identity are frozen by `add`, so exporting them only on `work` cannot
repair an incorrectly admitted job. A transport-only failure gets a fresh recorded
retry; do not repeatedly connect to a known stale endpoint.

Enqueue freezes **committed HEAD**, records script and whole-source hashes, and rejects
dirty problem/tools paths, duplicate experiment IDs/workspaces or non-pending entries.
Later worktree edits cannot change the queued source. Each job has its own snapshot
and copy-back directory. All execution uses `run.sh --lock`. The worker invokes remote
calls sequentially, dispatching the next after copy-back; it does not promise a prequeued
GPU handoff. The SQLite ready pool may hold several independent local jobs.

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
`h100_out/queue/<run-id>/`. After a terminal result, supply the English numeric
interpretation and decision yourself:

```sh
python3 tools/h100/ready_queue.py finish RUN_ID \
  --decision close --analysis 'Measured values, interpretation, and next question.'
```

`finish` exports `<problem>/dev/results/<H-id>/` if needed, with commit/command/hash
metadata, timestamped events, stdout and the shared harness result (including raw
samples) when present. It fills the pending Result/Analysis and makes a path-limited
result commit. Update the Backlog before calling it. Decisions are `close`, `next`,
`retry` and `promote`; none sends a judge job or replaces full promotion validation.
Retry an interrupted finish with the same analysis/decision. `export RUN_ID` remains
available for inspection before analysis; preserve any additional referenced legacy
JSON from copy-back in the evidence folder. The next independent GPU job may already
be executing while the previous owner analyzes the result.

## Judge and machine boundaries

Only the coordinator sends official jobs, within one total per PT day and one in
flight. Inspect live `okc jobs` before using `python3 tools/okc_submit.py <problem>
<check|submit> <fresh-entry> --file <candidate>`; archive with `tools/okc_archive.py`
after completion and let the owner interpret it. Preserve durable submit intents.
Normal promotion still requires the full H100 correctness/scored evaluation, at least
2% over the current best and credible H200 transfer. Keep smaller measured wins for
combination; `promising` is not `promotion_ready`.

On a new machine, use branch `okc-optimization`, install `okc`, and have the user run
`okc login`. Configure `OKC_H100` and optional `OKC_H100_IDENTITY`. Verify an initial
host key interactively; changed keys require independent confirmation. VM lifecycle
is user-operated; do not start, stop or restart it. After a VM restart, check trusted
host keys/identity, the GPU lock and leftover work, but do not run performance calibration
solely for the restart (explicit user instruction, 2026-10-28). A material GPU-model or
software change still needs one exact versioned incumbent revalidation with hash/tolerance.
`tools/h100/setup.sh` rebuilds the supported Ubuntu/CUDA
environment; `status.sh` inspects the lock and processes. Do not replace live locks
or disable their file-identity checks.

Keep the existing single GPU lock, cold-L2 timing, exact correctness, real routing,
and official immutable-snapshot/deduplication workflow. The queue improves handoff
and evidence capture; it does not make H100 and H200 identical or replace the judge.

## Offline owner rehearsal

`tools/tests/workflow_dry_run.py init /private/tmp/<fresh-directory>` creates an isolated
Git repository with the real queue/Probe and CPU-only transport/sample mocks. Start
its worker with `OKC_DRY_RUN_ROOT=<directory>` and `PATH=<directory>/.guard-bin:$PATH`,
then assign one sub-agent to each synthetic problem's TASK.md. Give each owner its
brief once; owners enqueue, interpret and finish their rounds without command/result
relays. `workflow_dry_run.py verify <directory>` checks all five results, frozen source,
scoped commits, serialized execution, analysis-before-follow-up, overlap with another
owner's analysis, and absence of forbidden external calls. Stop the local worker when
finished. The VM stays off; all rehearsal measurements are explicitly synthetic.

For failure recovery, use `workflow_failure_dry_run.py init <fresh-root> --case
recovery` and a second root with `--case commits`. The first owner manages its
mocked worker and verifies surviving remote work before resolving SIGKILL/exit255.
Two owners in the second fixture coordinate actual Git lock contention and a kill
after commit, then retry their identical finish intents. Its TASK.md files define
the roles and safe fault controls. `workflow_failure_dry_run.py verify <root1>
<root2>` checks six single-execution jobs, scoped commits, preserved uncertainty,
verified lock release, and no duplicate result commit. These hooks exist only in
the disposable fixtures; production tools and the stopped VM are untouched.
