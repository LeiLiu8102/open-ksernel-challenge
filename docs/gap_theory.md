# Gap theory: why 1.661x, where the 0.72x to 2.380x sits (updated 2026-11-01 00:00 PT, H89-H94)

Source: judge profile of S04 (`muse_decode_layer/judge/b69c2e6b68814fcb.profile.txt`, H200 kernel times) through
`muse_decode_layer/dev/gap_table.py`. Floor = H200 real floor per kernel, 1.41 us + MB / 3.94 TB/s (H71); MoE floor
from H78's TASK inversion (active experts); attention floor = KV bytes only; glue floor 0 (fusable).
Bar: time x 0.698 on every load (ln gap 0.360).

## Per shape, H200 us (ours / floor), sliding layer (weight 46); full layer differs only in attention

| load | dense | MoE | router | attn sl / full | glue | layer sl / full |
|---|---|---|---|---|---|---|
| d1 (T1) | 39.7 / 38.6 | 30.5 / 14.9 (2.0x) | 8.5 / 3.5 | 7.8 / 18.7 (6.6) | 10.9 | 94 / 105 |
| v1 (T8) | 39.2 / 38.6 | 66.7 / 41.8 (1.6x) | 12.6 / 3.5 | 13.8 / 22.8 (6.6) | 12.6 | 146 / 150 |
| d16 | 59.8 / 53.5 | 74.0 / 42.3 (1.7x) | 4.0 / 3.5 | 13.2 / 102 (77) | 10.3 | 156 / 243 |
| d32 | 60.2 / 53.5 | 98.4 / 49.3 (2.0x) | 8.0 / 3.5 | 15.2 / 179 (156) | 14.4 | 181 / 348 |
| v16 (T128) | 79.9 / 53.5 | 233 / 100 (2.3x) | 3.1 / 3.5 | 23.3 / 156 (79) | 13.5 | 340 / 474 |
| v32 (T256) | 101 / 53.5 | 395 / 116 (3.4x) | 3.1 / 3.5 | 24.3 / 300 (156) | 27.0 | 435 / 726 |

## Share of the ln gap, each component alone at a realistic target (gap_table.py scenarios)

| component -> target | geomean | share of gap | where | mechanism blocking it (measured) | experiment |
|---|---|---|---|---|---|
| MoE -> 1.3x floor | 1.986x | 50% | v32 +49%, v16 +31%, d1/d32 +12% | T>=128: rho x per-pass cost. Production processes ~25 W values/clk/SM per pass at 61% issue, 0.085 inst/value (H89) = 3.4 TB/s per pass on either GPU; unique rate 3.4/rho, rho 1.68 (T256), 1.29 (T128). g17 (large-N wgmma, H92/H93) reaches rho ~1.1 at the same 0.084 inst/value (0.64x production's instructions at cal T256), correct end to end, but on the H100 every design is DRAM-capped at 2.4-2.6 TB/s on cold experts, so only hot sets win there (-34%). T<=32: latency-bound items (T1 issue 33%, 34% idle, G2 spins 23 us on G1; H79/H89); L2 prefetch of G2 W loses (L2 capacity, H91) | H94 (H200 check): g17 complete path vs production; T1: G2 W resident in smem (needs a persistent 1-CTA/SM layout) after H88's H200 timeline |
| attention -> 1.2x floor | 1.773x | 18% | T<=8: d1/v1 attention 7.8-22.8 us vs 1.5-6.6; verify full 1.9-2.0x floor | T<=8 is fixed cost (H95): 6-8.6 us even with 1 split and no keys, 7-14 us with production splits; the kernel is a chain of dependent DRAM round trips (seq -> qkv -> norm/rope -> cache write; page table -> K/V; partials -> counter -> merge -> gate). Verify full: compute-heavy (64 rows per KV head; 328 M exps at v32) not overlapped with loads | prefetch page table + K/V before `griddepcontrol.wait` (D15's PDL-attention penalty is the risk); verify full: FA3-style overlap |
| glue -> 5 us | 1.727x | 11% | T1/T8 (11-13 us of 94-150) | 5-7 launches of 1-4 us (norms, boundary, routing) | fold into neighbours (D14 step 3 untested) |
| router -> 1.2x | 1.694x | 6% | d1 8.5, v1 12.6 us vs 3.5 | router GEMV + routing + route kernels at T<=8 | fuse router GEMV + top-k |
| dense -> 1.1x | 1.692x | 5% | v16/v32 cuBLAS 1.5-1.9x floor | closed for our kernels (H72) | - |
| all five together | 2.389x | 100% | | | |
| everything at floor | 2.921x | | | | |

## What we do not understand yet

- Leaders at 2.38-2.48x need every component near these targets at once; no single lever closes it. The MoE share (50%) is the only one large enough to be decisive; without it the other four give at most ~1.95x.
- T<=8 layer (d1 94 us): all bytes stream in ~50 us at 3.94 TB/s; the other ~44 us is ~12 kernels x ~3.7 us of dependent-chain latency (H95 shows the same chain inside attention). PDL alone bought 1-2% (D15) because no kernel except the GEMV does useful work before `griddepcontrol.wait`. A leader at ~2.4x needs d1 ~66 us, i.e. most of that chain hidden: either kernels that preload weights/KV before the wait, or fewer kernels.
- The H200 runs the production MoE no faster than the H100 at T>=128 (H89): the instruction stream, not bandwidth, sets MoE time there. H94 tests whether g17 (0.64x instructions) converts that into time on the H200.
- Verify full attention at 2x floor is the second-largest unexplained piece (not yet diagnosed beyond its exp/MMA budget).
