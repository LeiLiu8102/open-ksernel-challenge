# H100 architecture viability gate template

Copy the relevant fields into `EXPERIMENTS.md` before the run. Start with a small compile/launch/representative-shape smoke using `Probe` (`PROBES.md`); expand only after that measurement justifies it. Keep timings paired, cold-L2 and under `tools/h100/run.sh --lock`.

## Hxx — [architecture and stage]

- Date: [YYYY-MM-DD PT]
- Hypothesis: [one structural claim this run can accept or reject]
- Budget:
  - Exact incumbent and shape/load: `[file/hash]`, `[time] us`.
  - Diagnostic question: `[what this run resolves]`; potential combined promotion target: `[score gain]`; affected calls and weights: `[list]`. A diagnostic need not independently yield 2%.
  - Maximum complete-kernel time that still reaches the target: `[time] us`; show the load/score arithmetic.
  - Reserved omitted work: epilogue `[time]`, reduction `[time]`, decode `[time]`, launches/integration `[time]`, other `[time]` us. State whether each number is measured, a lower bound or a conservative estimate.
  - Dependency/overlap model: `[which stages must serialize; which may overlap]`. Count each byte/work item once. Sum only proven serial components; a conservative prediction is not a mathematical lower bound. Explain whether the isolated probe preserves or destroys the intended overlap.
  - Diagnostic threshold/prediction interval: `[value, assumptions, uncertainty]`. Small-gain retention rule: `[paired interval, independent confirmation, regression-risk limit; no universal minimum percentage]`. Any architecture-rejection bound: `[necessary condition and proof, or none]`.
- Setting:
  - Frozen file and SHA-256: `[path]`, `[hash]`.
  - Geometry: `[grid, CTA/warpgroups, occupancy target]`.
  - Exact traffic and synchronization: `[bytes sourced/delivered/stored, barriers/handoffs, stages]`.
  - Exact core work when Stage B: `[instruction family, iteration count, dependency-chain length]`.
  - Validity gates: `[required correctness, repeatability, graph safety, physical capacity]`. Resource diagnostics: `[registers/local/shared/occupancy estimates and actual constraints]`. Tie hard resource predicates to a real requirement, not an arbitrary exact-byte estimate.
  - Timing gate: `[paired control, repetitions/seeds, absolute and relative thresholds]`.
  - Exact command: `OKC_H100_IDENTITY=... OKC_WS=... tools/h100/run.sh --lock ...`.
  - Next decision: `[what warrants repair, bounded follow-up, deferral or promotion]`. Compile/indexing defects invalidate the attempt; repair under a fresh entry. Performance misses reject the measured implementation. Close a family only when a valid necessary bound rules it out. Record revised hypotheses without changing historical observations.
- Result: pending.
- Analysis: pending.

Stage A progressively isolates the relevant traffic/synchronization; state exactly what it bounds. Stage B restores the production core-loop count and intended overlap. Passing either stage does not authorize a judge job; the completed candidate still needs the normal H100 correctness and full scored-shape promotion gate. Preserve small stable wins for combination and in-layer validation.
