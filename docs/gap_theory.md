# Gap theory: why 1.661x, where the gap to the top-10 cutoff sits (updated 2026-11-01 12:50 PT, H89-H120; H78/H88/H94 H200 values; cutoff moved to 2.407x as of this update, was 2.380x at session start)

Source: judge profile of S04 (`muse_decode_layer/judge/b69c2e6b68814fcb.profile.txt`, H200 kernel times) through
`muse_decode_layer/dev/gap_table.py`. Floor = H200 real floor per kernel, 1.41 us + MB / 3.94 TB/s (H71); dense floor on the 12-bit code bytes (corrected 2026-11-01, was the BF16 byte floor); head_dim is 64 (16 q heads, 2 KV heads), not 128; MoE floor
from H78's TASK inversion (active experts); attention floor = KV bytes only; glue floor 0 (fusable).
Bar: time x 0.690 on every load (ln gap 0.371, cutoff 2.407x as of 2026-11-01 12:50 PT; was x0.698/0.360 at 2.380x). Note: the "all five levers together" scenario below (2.389x) now falls just short of the bar (was just over it at the old cutoff).

## Per shape, H200 us (ours / floor), sliding layer (weight 46); full layer differs only in attention

| load | dense | MoE | router | attn sl / full | glue | layer sl / full |
|---|---|---|---|---|---|---|
| d1 (T1) | 39.7 / 30.4 (1.31x) | 30.5 / 14.9 (2.0x) | 8.5 / 3.5 | 7.8 / 18.7 (6.6) | 10.9 | 94 / 105 |
| v1 (T8) | 39.2 / 30.4 (1.29x) | 66.7 / 41.8 (1.6x) | 12.6 / 3.5 | 13.8 / 22.8 (6.6) | 12.6 | 146 / 150 |
| d16 | 59.8 / 41.6 (1.44x) | 74.0 / 42.3 (1.7x) | 4.0 / 3.5 | 13.2 / 102 (77) | 10.3 | 156 / 243 |
| d32 | 60.2 / 41.6 (1.45x) | 98.4 / 49.3 (2.0x) | 8.0 / 3.5 | 15.2 / 179 (156) | 14.4 | 181 / 348 |
| v16 (T128) | 79.9 / 41.6 (1.92x) | 233 / 100 (2.3x) | 3.1 / 3.5 | 23.3 / 156 (79) | 13.5 | 340 / 474 |
| v32 (T256) | 101 / 41.6 (2.43x) | 395 / 116 (3.4x) | 3.1 / 3.5 | 24.3 / 300 (156) | 27.0 | 435 / 726 |

## Share of the ln gap, each component alone at a realistic target (gap_table.py scenarios)

| component -> target | geomean | share of gap | where | mechanism blocking it (measured) | experiment |
|---|---|---|---|---|---|
| MoE -> 1.3x floor | 1.986x | 50% | v32 +49%, v16 +31%, d1/d32 +12% | H200 calibrated (H78): T1 34.6 us x2.19 floor, T8-T32 x1.47-1.55, T128 x1.78, T256 x2.02. T>=128: every design is consumer-bound on the H200 at 2.0-2.65 TB/s while TMA transport reaches 4.2 TB/s (H88): production ~0.085 inst/value at 60% issue times rho 1.5-1.8 re-reads; g17 large-N (rho 1.1, 0.64x instructions) loses 8-14% on calibrated sets (cold experts 2.3 vs 2.65 TB/s, hot passes at ~240 TFLOP/s; H94). T1: G1->G2 boundary (G2 dep-wait 31%, idle 37%, H88); removing it with a fused split-K item (H98) only gives -5% because the 128 items stream serially per CTA | T1/T8: 16-deep ring / 2-warp geometries are -8..-13% isolated on the H200 (H78/H88), untested in-layer there -> H200 in-layer A/B. Separately, H111's co-resident G1-only+gs2 split hit a CUDA scheduler fairness gap (closed); CUDA Green Contexts (H115: verified real disjoint-SM concurrency, confirmed correct) port it (H116/H117) with a working `torch.cuda.graph()`-compatible child-graph-node splice -- a real engineering result -- but the MoE split itself is slower than production, not faster: H116/H117's first timing (no L2 flush, eager-vs-replay asymmetry) wrongly showed a large win, retracted after a corrected cold-L2/symmetric re-check (T1 +36%, T8 +74% slower) matched H119's independently-found full-layer regression (decode1 +19.5%, verify1 +38-42% slower). An nsys trace explains why: `gs2_n1` (1 CTA/SM TMA consumer) is cold-DRAM-transport-bound on its own, and the split's 3 launches (G1, G2, finalize) lose the PDL `griddep_launch()` trigger production's single fused "mf" kernel uses to hide `_ffn_boundary_kernel` underneath it. Closed; the Green Context mechanism is validated and reusable, this application is not. T>=128: H112's wgmma-SS-mode dequant/MMA warp split gate 1 reopened after a peer review found the original 15.1 values/clk/SM ceiling was a ~48x shared-memory bank conflict (ncu-confirmed), not an ALU limit; a conflict-free rewrite reaches 30.5 values/clk/SM (clears the 26-32 target and a ~4.0 TB/s smem-bandwidth bound). Gate 2 (a real wgmma SS-mode consumer): correctness is now proven (H121/H122) -- a from-scratch A-operand SS descriptor (reusing `desc_sw128`'s exact encoding) and a hand-written 128B-swizzle smem write both match a torch reference bit-exact (max diff 4.5e-08), clearing the silent-wrong-answer risk the gate-2 deferral flagged. Throughput (H123 non-pipelined 8-17 values/clk/SM; H124 volatile-flag pipeline hung) is closed by H127, a correct mbarrier full/empty-ring build (4 dequant warps + consumer warpgroup, torch-verified): 15.7 values/clk/SM at the best config (NB 4, P 4, 2 CTAs/SM; cold = L2-resident, so not W-feed-bound), vs the >=26 gate and production's ~26. ncu names it: at N=64 tokens wgmma SS reads A+B = 128 smem wavefronts per 4096-value tile (alone it saturates the smem pipe at 32 values/clk/SM), the dequant `st.shared.v4` stores add ~64, so the SS design is capped at 192 wavefronts = 21.3 values/clk/SM before inefficiency (measured: smem pipe 75%, tensor 48%, issue 49%, dispatch stalls only when wgmma runs); the operand-swapped variant (X as A from registers) halves the smem read yet is slower (13.5), so a second wgmma-vs-dequant-warp coupling sits near 13-16. RS mode (production/WT, W never in smem) avoids the smem budget entirely. H129 then re-based the gate on unique throughput (production 26 values/clk/SM is per pass; rho 1.68 at T=256, 1.29 at T=128 -> 15.5 / 20 unique) and tested the operand swap (X as A from registers via ldmatrix, dequantized W as B from smem) with a coarse handshake: 17.9 values/clk/SM (15.4 at nominal 1.98 GHz, 2.0 TB/s-equiv), plateau across NR 128/256, NB, P, KC, CTAs/SM; smem pipe 69% (X fragments + W write + B read = 25.6 at 100%), tensor 55%. That is parity at T=256 and below the T=128 bar (20) before gather/epilogue/G2 costs, so the SS/swap line is closed on the unique-throughput footing; T>=128 has no open design |
| attention -> 1.2x floor | 1.773x | 18% | T<=8: d1/v1 attention 7.8-22.8 us vs 1.5-6.6; verify full 1.9-2.0x floor | T<=8 is fixed cost (H95): 6-8.6 us even with 1 split and no keys, 7-14 us with production splits; the kernel is a chain of dependent DRAM round trips (seq -> qkv -> norm/rope -> cache write; page table -> K/V; partials -> counter -> merge -> gate). Verify full (H120, named): no pipe saturates (DRAM highest 53.5%); MUFU/exp2 costs more active-cycle share (32.8%) than QK+PV tensor combined (23.8%), but the actual constraint is register-pressure-limited occupancy (192 regs/thread -> 8 warps/SM, 12% of max) leaving the dependency chain's latency un-hidden (wait/scoreboard/barrier stalls all ~0.8-1.0/issue); H106 already ruled out register-reducing configs | prefetch page table + K/V before `griddepcontrol.wait` (D15's PDL-attention penalty is the risk); verify full: FA3-style producer/consumer warp-group rewrite (H105 bound -110/-60 us v32f/v16f, +1.7% geomean), not attempted (large rewrite, modest return) |
| glue -> 5 us | 1.727x | 11% | T1/T8 (11-13 us of 94-150) | 5-7 launches of 1-4 us (norms, boundary, routing) | fold into neighbours (D14 step 3 untested) |
| router -> 1.2x | 1.694x | 6% | d1 8.5, v1 12.6 us vs 3.5 | router GEMV + routing + route kernels at T<=8 | fuse router GEMV + top-k |
| dense -> 1.24x of the 12-bit floor (public level) | about +4.6% geomean (range 3-5%, inferred, research_notes sec. 1) | ~12% (ln 1.046 / 0.371) | d1 -6, v1 -3, d16 -12, d32 -9 us per layer; v16/v32 -15/-18 us need a 12-bit WGMMA route (cuBLAS cannot read the 12-bit code) | the earlier "closed" (H72) measured against the BF16 byte floor, the wrong floor: the data is stored as a 12-bit code, so the floor is 12-bit bytes (130 MB x 0.75 / 3.94 TB/s + 4 x 1.41 us = 30.4 us at T<=8; 188.7 MB x 0.75 / 3.94 + 5.6 = 41.6 us at T>8). Public stack (keell0renz, alygg77): swapped-operand TMA-ring GEMV with exact escape correction (sk2), 2 pre-wait stages, launch_dependents right after the last weight issue, pooler + FP32 router in one launch; their standalone qkv+o+pooler+unpooler 31.0 (d1), 42.3 (d16), 46.2 us (d32) | item C |
| all five together | 2.389x | 100% | | | |
| everything at floor | 2.921x | | | | |

## What we do not understand yet

- Leaders at 2.38-2.48x need every component near these targets at once; no single lever closes it. The MoE share (50%) is the only one large enough to be decisive; without it the other four give at most ~1.95x.
- The H200 runs the production MoE no faster than the H100 at T>=128 (H89): the instruction stream, not bandwidth, sets MoE time there. H94 tests whether g17 (0.64x instructions) converts that into time on the H200.
- Verify full attention at 2x floor (H120, 2026-11-01): named, not a mystery anymore. No pipe saturates (DRAM highest at 53.5%); MUFU/exp2 (softmax) costs more active-cycle share (32.8%) than the tensor pipe's QK+PV matmuls combined (23.8%), but the real constraint is register-pressure-limited occupancy (192 regs/thread -> 8 warps/SM, 12% of max) leaving the QK->softmax->PV chain's latency un-hidden (wait/scoreboard/barrier stalls all ~0.8-1.0/issue, no single dominant reason). H106 already ruled out register-reducing configs. The only real lever is a structural FA3-style producer/consumer warp-group rewrite (H105 bound: -110 us v32f / -60 us v16f, +1.7% geomean); not attempted, large rewrite for a modest return.

## T<=8 critical-path accounting resolved (H97+H101+H110 cross-read, 2026-11-01; H100 proportions, not new GPU time)

H97's d1s link trace (H100, span 102.2 us) partitions the whole span across exactly 9 kernels with no
residual: qkv 15.3, attention 8.3, o 7.4, attn boundary 4.4, pooler 25.3, pre-expert rmsnorm 3.1, MoE gmf 28.4,
unpooler 5.2, ffn boundary 4.8 us. This resolves the apparent H101-vs-gap-theory conflict the user flagged
(does "9 kernels x 1.5-2 us switch cost" = 14-18 us sit on top of the 44 us gap, or is it already counted?):
it is already counted, and it is the smallest piece. H101's post-attention chain (o -> pooler+router -> G1 ->
G2 -> unpooler) gives a transport floor of 56.8-61.1 us for separate kernel launches vs 50.0-50.9 us for one
fused stream -> the pure launch/sync tax across all 5 phases is ~7-10 us total, not 9 x 1.5-2 us = 14-18 us (that
multiplies the per-transition number by a kernel count from a different partition: H97's 9 links include 3 full
glue kernels and the MoE split, which H101 counts as real work, not transition tax). The real chain measures
78.6 us against that 56.8-61.1 us floor; H101 attributes essentially all of the remaining ~21 us to the 3 glue
kernels' own compute (~12 us, matches H110's 1-5 us/kernel removal bound) and the MoE G1->G2 wait (~9 us,
H111's target), not to launch overhead.
Reading of the full 102.2 us d1s span: ~50 us pure byte transport + ~7-10 us launch/sync tax (closed, H101: not
worth a megakernel) + ~12 us glue compute (H110: ~2-4 us realistically recoverable after fold-in barrier costs)
+ ~9 us MoE G1->G2 wait (open, H111) + ~24 us attention+qkv before the chain (already close to their own
floors). None of the glue/MoE pieces can be hidden by `griddepcontrol.wait`-time prefetch the way the GEMV
hides its own loads, because each needs its predecessor's actual output, not just a known address; H111's
smem-resident-G2 (prefetch W while waiting on G1's counter) is the one design that fits the pattern, and
PDL KV prefetch for attention (H96) was closed because KV addresses are not resolvable that early. Conclusion:
the T<=8 lever is not kernel count (closed) but G1->G2 latency (H111, ~9 us bound) and glue folding (H110,
~2-4 us bound); a leader needing d1 ~66 us from 94-102 us cannot get there from launch-tax reduction alone.
