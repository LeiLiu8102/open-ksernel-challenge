"""W07a: regenerate the H100 calibrated routing for all twelve scored shapes (wgs_common.setup writes ~/okc-cache/wgs_calib.pt when it
is missing), print per-shape routing facts and compare the (16,8)/(32,8) picks with the previous cache (~/okc-cache/wgs_calib_old.pt)."""
import os
import sys

sys.path.insert(0, "muse_decode_layer/dev")
import torch  # noqa: E402
import wgs_common as C  # noqa: E402

ctx = C.setup()
new = torch.load(C.CACHE)
old_path = os.path.expanduser("~/okc-cache/wgs_calib_old.pt")
old = torch.load(old_path) if os.path.exists(old_path) else {}
print("W07a shape        T  start routes active max  top3  | vs previous cache")
for key in sorted(new, key=lambda k: (k[0] * k[1], not k[2])):
    ids, start, st = new[key]
    T = key[0] * key[1]
    cmp = ""
    if key in old:
        o_ids, o_start, _ = old[key]
        cmp = f"ids identical {bool((o_ids == ids).all())}, start {o_start}->{start}"
    print(f"W07a B{key[0]}L{key[1]}{'s' if key[2] else 'f'} T{T:<4d} {start:4d} {st['routes']:6d} {st['active']:6d} {st['max']:4d} {st['top3']:.2f}  | {cmp}")
