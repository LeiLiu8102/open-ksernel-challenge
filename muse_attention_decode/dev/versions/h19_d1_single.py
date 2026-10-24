# okc: problem=muse_attention_decode
"""H19 candidate: exact H08 with only decode-1 sliding routed to one V3 program."""

from __future__ import annotations

import os
import sys


HERE = os.path.dirname(os.path.abspath(__file__))
DEV = os.path.dirname(HERE)
sys.path.insert(0, DEV)
import h08 as _h08  # noqa: E402


D1_SLIDING_KEY = (1, 1, 16, 2, True, 1)
D1_SLIDING_PLAN = ("v3", (2, 1, 64, 8, 4, False, 0))


def kernel_fn(data):
    if _h08._plan_key(data["config"]) == D1_SLIDING_KEY:
        return _h08._run(data, D1_SLIDING_PLAN)
    return _h08.kernel_fn(data)


def compiled_kernel():
    """The last Triton kernel compiled/launched through the shared exact H08 code."""
    return _h08._STATE["k"]
