"""H43: exact H42 retry after adding the missing tools/h100 module path."""
from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/h100"))
sys.path.insert(0, str(ROOT / "muse_decode_layer/dev"))

import probe as probe_module  # noqa: E402
import h42_sm90_w4a16_floor as h42  # noqa: E402


class H43Probe(probe_module.Probe):
    """Relabel the unchanged H42 body and hash this repaired entry point."""

    def __init__(self, _experiment, _script, **kwargs):
        super().__init__("H43", __file__, **kwargs)


def main():
    probe_module.Probe = H43Probe
    h42.main()


if __name__ == "__main__":
    main()
