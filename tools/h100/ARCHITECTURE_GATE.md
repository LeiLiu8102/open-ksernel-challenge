# H100 architecture viability gate template

Copy this into the problem's `EXPERIMENTS.md` before implementing a new architecture family. Replace every bracketed field. Keep timings paired, cold-L2 and under `tools/h100/run.sh --lock`.

## Hxx — [architecture and stage]

- Date: [YYYY-MM-DD PT]
- Hypothesis: [one structural claim this run can accept or reject]
- Budget:
  - Exact incumbent and shape/load: `[file/hash]`, `[time] us`.
  - Promotion target: `[>=1.02x problem score or stricter]`; affected calls and weights: `[list]`.
  - Maximum complete-kernel time that still reaches the target: `[time] us`; show the load/score arithmetic.
  - Reserved omitted work: epilogue `[time]`, reduction `[time]`, decode `[time]`, launches/integration `[time]`, other `[time]` us. State whether each number is measured, a lower bound or a conservative estimate.
  - This stage's hard ceiling: `[complete ceiling - reserved omitted work] us`; required paired speedup/margin: `[value]`.
- Setting:
  - Frozen file and SHA-256: `[path]`, `[hash]`.
  - Geometry: `[grid, CTA/warpgroups, occupancy target]`.
  - Exact traffic and synchronization: `[bytes sourced/delivered/stored, barriers/handoffs, stages]`.
  - Exact core work when Stage B: `[instruction family, iteration count, dependency-chain length]`.
  - Correctness/resource gates: `[checks, repeatability, register/local/shared/occupancy limits]`.
  - Timing gate: `[paired control, repetitions/seeds, absolute and relative thresholds]`.
  - Exact command: `OKC_H100_IDENTITY=... OKC_WS=... tools/h100/run.sh --lock ...`.
  - Stop rule: [what must not be implemented, swept or integrated if any gate fails].
- Result: pending.
- Analysis: pending.

Stage A must preserve the intended traffic and synchronization topology. Stage B must use the production core-loop count. Passing either stage does not authorize a judge job; the completed candidate must still pass the normal H100 correctness and full scored-shape promotion gate.
