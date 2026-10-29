"""H57 scoping probe (CPU-only, no GPU/triton/CUDA required): does ANY bf16_proj ("_bp_*") plan
candidate for the "pooler" or sliced "unpooler" dense projections ever give a single CTA ownership
of a complete output row at tokens=1?

Why this matters: H56 measured a stable 7-kernel boundary/routing/finalize subset
(_ffn_boundary_kernel, muse_spark_norm_residual_kernel, _rmsnorm_rows_kernel, routing_kernel, a fill
op, route_kernel, a device Memset) summing to ~22us/replay (~50-55% of the decode-1 floor). The two
candidates in this subset that are both (a) our own code (not the external sglang library ops, not
muse_moe_w4a16's owned route_kernel/CUDA MoE) and (b) sit immediately downstream of one of our own
dense-projection GEMMs are:
  - _rmsnorm_rows_kernel (_pre_expert_norm), fed by the "pooler" projection's output [T, D_EXPERT=4096]
  - _ffn_boundary_kernel, fed by the sliced "unpooler" projection's output [T, UNPOOL_SLICE=1024]
    (tokens <= SLICED_UNPOOL_MAX_TOKENS == 8, which includes both decode-1 shapes)
Both kernels reduce over the FULL output row (mean of squares) before writing their result, so
fusing either into the preceding GEMM's epilogue needs *some* CTA to hold (or coordinate across CTAs
to learn) the complete row before doing that reduction.

This script reproduces, as literal data (not by importing submission.py, which pulls in CUDA/sglang
at import time), the exact plan-candidate tables submission.py's `_bp_candidates()` generates for
layer in {"pooler", "unpooler" (n == UNPOOL_SLICE)} -- see submission.py:1612-1671, particularly the
"else" branch (pooler, full unpooler) at 1665-1670 and the "unpooler and n == 1024" branch at
1652-1657 -- and checks whether any candidate's BLOCK_N (`bn`) ever equals the full output width `n`
(the only way a single CTA's column-tile could cover the whole row). `triton.cdiv`/
`triton.next_power_of_2` are reimplemented locally (pure integer math) so this needs no GPU, no
triton import, and no CUDA driver -- it only re-derives numbers already committed in submission.py.
If this drifts from submission.py (someone edits the candidate tables), the embedded line numbers
above point back to the source of truth; this script is a scoping aid, not a frozen contract.
"""
from __future__ import annotations

D_EXPERT = 4096          # submission.py:135
HIDDEN = 8192            # submission.py:128
UNPOOL_SLICE = HIDDEN // 8  # submission.py:138 == 1024


def next_power_of_2(x: int) -> int:
    return 1 if x <= 1 else 1 << (x - 1).bit_length()


# Literal copies of submission.py:1652-1657 (unpooler, n == UNPOOL_SLICE) and 1665-1670
# (pooler / full unpooler "else" branch). Only (bn, sk) matter for this scoping question; bm/bk/nw/ns
# affect row-tiling and K-tiling, not whether one CTA spans the whole N=row width.
POOLER_CANDIDATES = (  # kind, bn, bk, sk, ns -- submission.py:1667 and :1669
    [("p", 32, 256, 1, 4), ("p", 64, 256, 1, 3), ("p", 64, 128, 1, 4), ("p", 64, 256, 2, 3), ("p", 64, 128, 2, 4),
     ("q", 32, 256, 1, 4), ("q", 64, 256, 1, 3), ("q", 64, 128, 1, 4), ("q", 64, 256, 2, 3), ("q", 64, 128, 2, 4)]
    + [("q", 128, 128, 1, 4), ("q", 128, 128, 2, 4), ("q", 16, 512, 1, 3), ("t", 64, 128, 2, 4)]
)
UNPOOLER_SLICED_CANDIDATES = (  # submission.py:1653 and :1656
    [("t", 32, 128, 4, 6), ("t", 32, 128, 8, 4), ("t", 64, 128, 8, 4), ("t", 64, 128, 4, 4), ("t", 64, 256, 4, 3),
     ("t", 128, 128, 8, 4), ("t", 128, 128, 16, 4), ("t", 32, 256, 4, 4), ("t", 64, 64, 16, 8)]
    + [("q", 64, 128, 8, 4), ("q", 32, 256, 4, 4), ("q", 64, 256, 4, 3), ("q", 16, 256, 4, 4)]
)


def worst_case_column_tiles(n: int, candidates) -> tuple[int, int]:
    """Returns (min n // bn seen, min sk seen) across all candidates -- the best case for single-CTA
    row ownership (fewest column tiles, no split-K)."""
    min_tiles = min(n // bn for _, bn, _, _, _ in candidates)
    min_sk = min(sk for _, _, _, sk, _ in candidates)
    return min_tiles, min_sk


def main() -> None:
    pooler_tiles, pooler_sk = worst_case_column_tiles(D_EXPERT, POOLER_CANDIDATES)
    unpooler_tiles, unpooler_sk = worst_case_column_tiles(UNPOOL_SLICE, UNPOOLER_SLICED_CANDIDATES)
    print(f"pooler (n={D_EXPERT}): best-case column tiles across all {len(POOLER_CANDIDATES)} candidates "
          f"= {pooler_tiles} (min sk = {pooler_sk})")
    print(f"unpooler-sliced (n={UNPOOL_SLICE}): best-case column tiles across all "
          f"{len(UNPOOLER_SLICED_CANDIDATES)} candidates = {unpooler_tiles} (min sk = {unpooler_sk})")
    # The structural claim: no candidate for either projection ever lets one CTA see the whole row,
    # even in the best case (fewest tiles, no split-K). A single-CTA-owns-the-row plan would need
    # pooler_tiles == 1 (bn == 4096) or unpooler_tiles == 1 (bn == 1024); neither exists.
    assert pooler_tiles > 1, "unexpected: a pooler candidate covers the full row in one CTA"
    assert unpooler_tiles > 1, "unexpected: an unpooler-sliced candidate covers the full row in one CTA"
    print("CONFIRMED: every candidate plan for both projections splits each output row across "
          "multiple CTAs (by column tile, often also by split-K) -- no committed plan gives any "
          "single CTA full-row ownership at the point _rmsnorm_rows_kernel / _ffn_boundary_kernel "
          "would need to reduce over it.")


if __name__ == "__main__":
    main()
