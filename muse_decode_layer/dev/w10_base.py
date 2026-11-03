"""W10: regenerate a candidate base = an existing file (default h148_skinny_base.py, S07 + bench block) with its WGS bench block replaced by the current
`wgs_bench_h200.py --emit` output (new `_bench_wgs_skinny` columns, `_SkRun` with launch config).

    python3 muse_decode_layer/dev/w10_base.py OUT.py [--base muse_decode_layer/dev/h148_skinny_base.py]
"""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
BEG, END = "# >>> WGS bench block", "# <<< WGS bench block"

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--base", default=os.path.join(HERE, "h148_skinny_base.py"))
    a = ap.parse_args()
    import wgs_bench_h200 as B
    src = open(a.base).read()
    i, j = src.index(BEG), src.index(END) + len(END)
    block = B.emit()
    assert block.lstrip().startswith(BEG) and block.rstrip().endswith(END), (block[:80], block[-80:])
    open(a.out, "w").write(src[:i] + block.strip() + src[j:])
    print("wrote", a.out, len(src[:i]) + len(block) + len(src[j:]))
