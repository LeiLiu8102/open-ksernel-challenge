"""H29: corrected H28 core-only smoke with expert-count broadcast.

H27/H28 incorrectly reused the lane-local prefix-scan count after selecting an
expert.  This fresh probe changes only valid-row derivation: every warp first
broadcasts the selected expert's count, then runs H28's frozen checks/timing.
"""

from __future__ import annotations

import h28_persistent_g1_smoke as h28
from probe import Probe


_H28_SOURCE = h28._core_only_source


def _corrected_source() -> str:
    source = _H28_SOURCE()
    old = """  const int valid_rows = min(16, count - row0);
  const int ntl = min(2, (valid_rows + 7) >> 3);"""
    new = """  const int expert_count = __shfl_sync(
      0xffffffffu, count, expert);
  const int valid_rows = min(16, expert_count - row0);
  const int ntl = min(2, (valid_rows + 7) >> 3);"""
    if source.count(old) != 1:
        raise RuntimeError("H28 valid-row anchor changed")
    return source.replace(old, new)


def main() -> None:
    h28._core_only_source = _corrected_source
    with Probe("H29", __file__) as probe:
        probe.result["correction"] = (
            "broadcast selected expert count before valid_rows/ntl/padding"
        )
        probe.save()
        h28._run(probe)


if __name__ == "__main__":
    main()
