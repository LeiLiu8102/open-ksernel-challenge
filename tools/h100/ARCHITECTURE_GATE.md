# H100 architecture viability gate template

Copy this into the problem's `EXPERIMENTS.md` before implementing a new architecture family. Replace every bracketed field. Keep timings paired, cold-L2 and under `tools/h100/run.sh --lock`.

## Hxx — [architecture and stage]

- Date: [YYYY-MM-DD PT]
- Decision question: [smallest uncertainty this experiment resolves]
- Hypothesis: [one structural claim this run can accept or reject]
- Budget:
  - Exact incumbent and shape/load: `[file/hash]`, `[time] us`.
  - Promotion target: `[>=1.02x problem score or stricter]`; affected calls and weights: `[list]`.
  - Maximum complete-kernel time that still reaches the target: `[time] us`; show the load/score arithmetic.
  - Reserved omitted work: epilogue `[time]`, reduction `[time]`, decode `[time]`, launches/integration `[time]`, other `[time]` us. State whether each number is measured, a necessary lower bound or an estimate, and which work can overlap. Only proven non-overlapping work can be subtracted as a necessary stage ceiling.
  - This stage's hard ceiling: `[complete ceiling - reserved omitted work] us`; required paired speedup/margin: `[value]`.
- Setting:
  - Frozen file and SHA-256: `[path]`, `[hash]`.
  - Geometry: `[grid, CTA/warpgroups, occupancy target]`.
  - Exact traffic and synchronization: `[bytes sourced/delivered/stored, barriers/handoffs, stages]`.
  - Exact core work when Stage B: `[instruction family, iteration count, dependency-chain length]`.
  - Correctness/resource gates: `[checks, repeatability, actual launch/capacity, spill/occupancy limits]`. Keep compiler padding and estimated byte counts diagnostic unless they violate a real hardware/occupancy constraint.
  - Timing gate: `[paired control, repetitions/seeds, absolute and relative thresholds]`.
  - Exact command: `OKC_H100_IDENTITY=... OKC_WS=... tools/h100/run.sh --lock ...`.
  - Stop rule: [what must not be implemented, swept or integrated if any gate fails].
- Result: pending.
- Analysis: pending.

Stage A must preserve the intended traffic and synchronization topology. Stage B must use the production core-loop count. Passing either stage does not authorize a judge job; the completed candidate must still pass the normal H100 correctness and full scored-shape promotion gate.

Use `tools/flow.py prepare` to register and freeze the probe. Machine checks establish facts; the owner interprets them. A valid measurement that misses an engineering target is not automatically a structural impossibility. Budget the smallest next question before reopening a mechanism.
