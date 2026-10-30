# Building a new kernel (replaces the former architecture-gate template)

A new kernel is built to completion in stages. Each stage is one H entry (<=12 lines) and one
Probe script. A stage that is slower than expected is profiled and fixed under the next entry;
it is not a reason to stop unless a structural bound (bytes at measured bandwidth, registers,
shared memory, launch capacity) proves the design cannot reach its target.

1. **Core correctness.** One CTA, one tile, representative K. Bit-level or rel-L2 check against a
   torch reference. Report registers/spills/shared.
2. **Full stage on the real cohort.** The complete kernel for one GEMM (all experts, real routing,
   real epilogue) on the registered input (`bs256 seed 777`, `bs128 seed 777`), checked against
   the production kernel's output and timed paired cold-L2 against the production launch.
   Target is written down before the run as a load-time number, not a ratio of a stripped probe.
3. **Full path.** Both GEMMs plus finalize through `reference.check_implementation` on every
   TASK test shape and all scored shapes; paired timing against the current `submission.py`.
4. **Promotion.** `bench.py --tests --scored` on H100, >=2% over the judged best, then one
   judge job through `tools/okc_submit.py`.

Profile with the counters that answer the question (DRAM bytes, L2 sectors, issue slots, stall
PCs); do not reason from logical byte counts alone. Keep the production kernel as the control in
every timing run.
