# Running experiments

Root `AGENTS.md` defines policy. This is an operations reference, not required startup context.

## Autonomous owners, shared GPU

An owner does the uncertain work: hypothesis → score budget → probe design → interpretation → next direction. Programs do the repeatable work: input freezing, scheduling, running, metrics, receipts and path-limited commits. The coordinator selects cross-problem priorities and handles official judge jobs; it does not relay every owner's experiment.

Start one dispatcher in a persistent terminal when the VM is available:

```sh
export OKC_H100_IDENTITY=/Users/cokeice/.ssh/nebius_personal
python3 tools/flow.py dispatch --watch
```

Owners independently call `prepare`; this watcher picks up ready records. Two local wrappers permit one GPU holder plus one remote waiter through the existing `flock`. A ready queue may contain more independent local plans; they do not all become remote waiters. FIFO scheduling avoids starvation; the coordinator sets priorities by what owners prepare next. Without `--watch`, dispatch drains ready work and exits. An empty queue is reported explicitly. Do not start a dispatcher while the VM is stopped.

After enqueueing, the owner stays active and waits for its own result:

```sh
python3 tools/flow.py wait muse_bf16_proj H28 --timeout 300
```

Use the execution tool's yielding/session mechanism while waiting; a wait timeout leaves the job intact and can be repeated. On `needs_analysis`, the owner reads its own record/metrics and decides immediately, without waiting for the main agent to relay the result. The coordinator only intervenes if an owner has exited or needs cross-problem help.

One owner finishes and interprets each problem's experiment before preparing its next one. Other problems can run during that analysis. Sub-agent completion is not a scheduler event: the coordinator should wake/reassign owners to analyze `needs_analysis` results. This tool does not start language models or schedule future chat wakeups.

## Prepare one experiment

Write a small JSON plan in `.scratch/` (the command below preserves it in the experiment record). Example only; substitute a **fresh** H ID and real hypothesis/budget before running:

```json
{
  "problem": "muse_bf16_proj",
  "entry": "H28",
  "owner": "bf16-owner",
  "workspace": "lei-mac-bf16-h28-unique",
  "independent": true,
  "stage": "A",
  "hypothesis": "Describe a measured bottleneck and a materially new mechanism.",
  "decision_question": "Can the real transfer topology fit the residual budget?",
  "budget": {
    "complete_ceiling_us": 10.0,
    "stage_ceiling_us": 6.0,
    "derivation": "Replace example numbers with weighted-score arithmetic and justified overlap/reserves."
  },
  "gate": "Correct and feasible; measured floor <=6 us. A pass authorizes only the exact core.",
  "inputs": ["muse_bf16_proj/dev/new_probe.py"],
  "command": ["python", "muse_bf16_proj/dev/new_probe.py"],
  "metrics": "probe.json",
  "checks": [
    {"path": "correct", "op": "eq", "value": true},
    {"path": "floor_us", "op": "le", "value": 6.0}
  ]
}
```

```sh
python3 tools/flow.py prepare .scratch/plan.json
python3 tools/flow.py status
```

The owner reviews its plan before setting `independent: true`; no main-agent approval is required. This declares that another experiment's outcome cannot invalidate the command. Stages `A` and `B` require positive ceilings and a derivation; `probe` and `candidate` cover other stated questions. The gate template contains the required architecture reasoning; the parser checks shape/basic arithmetic, not scientific validity.

`prepare` appends the next H entry, saves the exact plan and source hashes, and snapshots **only explicit changed inputs** under `dev/runs/Hxx/inputs/`. Execution reconstructs the recorded Git HEAD plus those overlays in a temporary checkout. Commit shared tool changes before using them. Include every new/changed imported source within the owned problem. Other problems run from the recorded HEAD; their in-progress edits are intentionally excluded. Workspaces cannot be reused, preventing stale results from looking current. No full source archive is added to Git.

The command must write its metric JSON below `h100_out/`, e.g. `h100_out/probe.json`. `metrics` is relative to that output directory. Checks use dot-separated object keys and `eq`, `le`, `ge`; missing/invalid metrics fail. Boolean equality is strict. Unregistered checks produce `unassessed`, never an inferred pass. Resource observations need not all be gates: distinguish diagnostics from actual correctness/feasibility limits.

For a full mini-judge run use the existing harness with its optional structured output:

```sh
OKC_WS=globally-unique tools/h100/run.sh --lock python tools/h100/bench.py muse_bf16_proj \
  --file dev/versions/h16_b1_flat.py --tests --scored --json h100_out/benchmark.json
```

In a plan, put the `python ...` part in `command` as an argv array. Register at least `complete == true` and `checks_passed == true`, plus the numeric comparison justified by the experiment. A relative GM vs SGLang from separate runs is not a substitute for paired candidate/incumbent A/B when effects are small. `--file`/`--baseline` are relative to the problem directory. JSON includes input seeds, candidate SHA, per-case checks/times, weighted per-load totals, GM and partial-error information. It uses the same Timer and checking implementation as text output. Empty runs and invalid overhead-adjusted timings fail.

Two-layer benchmarks label routing `partial-public-proxy`; the unknown judge run seed/target pair is not recoverable merely by calling `case_fields`. Use the existing problem-specific router probes and a second seed for small decisions. `--no-time` has correctness evidence only and cannot qualify for promotion.

## Analyze and finish

```sh
python3 tools/flow.py finish muse_bf16_proj H28 \
  --decision close --analysis 'Measured values, bottleneck interpretation, what is rejected, and the next question.'
```

`finish` fills Result/Analysis and commits the original inputs, log, small metric/receipt files and experiment entry together, leaving other paths alone. Update this problem's Backlog before finishing so the commit contains the new decision. Decisions are `close`, `next`, `retry`, `promote`; none automatically sends a judge job. `promote` requires registered machine checks to pass; owners still must meet the full project promotion policy. Commit failures can be retried with the same analysis/decision. Frozen input changes are detected; restore the recorded source before attributing an experiment to it.

Use the receipt to separate facts: command return code, output completeness, correctness checks, resource feasibility, performance gates, and AI conclusion. Exit 0 alone establishes none of the others. A resource-only stop is not timing evidence. A missed additive estimate is not an impossibility proof if omitted work can overlap.

## Observe and recover

`flow.py status` lists owner/state/gate, wall/locked time, analysis delay and the fraction of the observed run window spent inside the remote lock. Each `record.json` includes preparation/start/finish/analysis timestamps, local wrapper PID, wall time and remote locked duration. Locked duration includes compilation/checking; it is **not measured GPU utilization**. Wall minus locked time combines copying, connection and lock wait. Use these receipts to identify queue starvation and preparation/analysis delay before changing scheduling limits. No always-on monitor is required.

Returned files are retained in ignored `h100_out/<workspace>/`; only the stdout log, selected metric JSON and execution receipt enter Git. Metric/receipt files above 2 MiB are rejected for automatic archival. Summarize bulk profiles instead of committing them. Old receipts/experiments are loaded only by explicit ID.

If transport dies or the dispatcher is interrupted, a `running`/`uncertain` record halts new admission. **Never blindly retry it:** the remote GPU child may still hold the lock. Interrupting dispatch stops admission and waits for already submitted wrappers; it does not cancel remote CUDA work. The local PID and existing `status.sh` help inspect it. Avoid force-killing a dispatcher merely to free its lock.

After verifying that the remote task has stopped (or the VM is definitely off), stop the old dispatcher and run:

```sh
python3 tools/flow.py recover muse_bf16_proj H28 --remote-stopped --reason 'How remote stop was verified'
```

This moves an interrupted `preparing`/`running`/`uncertain` record to analysis; it does not resend. Finish it as `retry` or `close`, then preregister a fresh ID for any real rerun. An interrupted `finish` is recovered by rerunning the exact same `finish` command. Do not run two dispatchers or manual prequeues alongside the shared dispatcher. Across different machines, designate one dispatching checkout/host; others may prepare code and coordinate via Git, but must not create their own remote waiter.

## Budget helper and architecture stages

```sh
python3 tools/flow.py budget --load-us 200 --component-us 80 --loads 6 --target 1.02 --reserve-us 4
```

For **one affected load** among `N` equal GM loads, required load multiplier is `target^N`. The complete component ceiling is `component - load * (1 - target^-N)`. This helper states that assumption; multiple affected loads require the actual score expression. Subtract reserves only for work proven not to overlap. With no positive residual, stop on paper. Stage A measures actual production traffic/synchronization, Stage B adds the exact core loop, then integration/full weighted validation follows. Do not treat estimated padding or a theoretical serial sum as a hard hardware limit.

## Official judge and machine setup

Only the coordinator sends judge jobs. Check live `okc jobs` and `okc problems --json`; enforce one in flight and one total per PT day. Write a fresh pending E/S entry, run `python3 tools/okc_submit.py <problem> <check|submit> <entry> --file <candidate>`. The existing tool freezes/hashes code, writes a durable send intent, reconciles interrupted acceptance and commits its ledger. Never bypass it or delete an ambiguous intent. On completion, pause that problem's owner while `python3 tools/okc_archive.py` writes judge files; owners interpret the result. No new judge service was added.

On a new machine, clone the private repository's `okc-optimization` branch, install `okc` and have the user run `okc login`. Configure `OKC_H100` and optional `OKC_H100_IDENTITY`. Verify/accept the initial host key interactively; a changed key requires independent confirmation. `tools/h100/setup.sh` rebuilds a new Ubuntu 24.04/CUDA 13 node; follow one exact incumbent revalidation afterward. `status.sh` reads lock owner/processes/memory. Do not replace lock files; their uid/type/link-count/private-permission checks are deliberate.

Optional GPU-free Triton logic checks: build `tools/interp/Dockerfile` as `okc-interp`, then `tools/interp/run.sh <problem> --file <file> --case 'k=v,...'`. It catches indexing/logic, not races, resource limits, compiler behavior or speed. Its BF16 casts truncate. The actual H100 mini-judge uses cold-L2 paired graph replay; eager timings do not select production kernels.
