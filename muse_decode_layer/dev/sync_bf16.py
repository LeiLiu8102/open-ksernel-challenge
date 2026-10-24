"""Copy muse_bf16_proj's projection kernels into the decode-layer submission.

The normal E09 region is prefixed ``_bp_``/``BP_``.  When the source is a flattened H16 snapshot,
its appended k-permuted/RW engine is also copied and prefixed ``_bp_b1_``; the layer-side dispatch
then selects only H14's validated B1 keys.

    python3 muse_decode_layer/dev/sync_bf16.py [path/to/bf16/submission.py] [destination.py]
"""
import re
import sys

src_path = sys.argv[1] if len(sys.argv) > 1 else "muse_bf16_proj/submission.py"
dst_path = sys.argv[2] if len(sys.argv) > 2 else "muse_decode_layer/submission.py"
src = open(src_path).read()
a = src.index("MAX_TRITON_M = ")
b = src.index("# ---------------------------------------------------------------- dev-time tuning (TUNE)")
region = src[a:b]
names = set(re.findall(r"^(?:def|class)\s+(\w+)", region, re.M)) | set(re.findall(r"^(\w+)\s*=", region, re.M))
names.discard("TUNE")
ren = {n: ("_bp" + n if n.startswith("_") else "BP_" + n) for n in names}
# keep the CUDA source string untouched
cs = region.index('_CUDA_SRC = r"""')
ce = region.index('"""', cs + len('_CUDA_SRC = r"""')) + 3
parts = [region[:cs], region[cs:ce], region[ce:]]
pat = re.compile(r"\b(" + "|".join(sorted(map(re.escape, names), key=len, reverse=True)) + r")\b")
fix = lambda t: pat.sub(lambda m: ren[m.group(1)], t)  # noqa: E731
parts[0], parts[2] = fix(parts[0]), fix(parts[2])
parts[1] = parts[1].replace("_CUDA_SRC", ren["_CUDA_SRC"], 1)

b1 = ""
b1_marker = '"""Marlin-style GEMV-MMA for small m'
if b1_marker in src:
    ba = src.index(b1_marker)
    bb = src.index("# ---------------------------------------------------------------- H15 B1 dispatch", ba)
    b1_region = src[ba:bb]
    b1_names = (set(re.findall(r"^(?:def|class)\s+(\w+)", b1_region, re.M)) |
                set(re.findall(r"^(\w+)\s*=", b1_region, re.M)))
    b1_ren = {n: "_bp_b1_" + n.lstrip("_") for n in b1_names}
    bcs = b1_region.index('SRC = r"""')
    bce = b1_region.index('"""', bcs + len('SRC = r"""')) + 3
    bparts = [b1_region[:bcs], b1_region[bcs:bce], b1_region[bce:]]
    bpat = re.compile(r"\b(" + "|".join(sorted(map(re.escape, b1_names), key=len, reverse=True)) + r")\b")
    bfix = lambda t: bpat.sub(lambda m: b1_ren[m.group(1)], t)  # noqa: E731
    bparts[0], bparts[2] = bfix(bparts[0]), bfix(bparts[2])
    bparts[1] = bparts[1].replace("SRC", b1_ren["SRC"], 1)
    b1 = "\n# H16 B1 k-permuted/RW engine (mechanically prefixed by sync_bf16.py).\n" + "".join(bparts)
    b1 += r'''

# Exact H14/H16 winners applicable inside the decode layer.  Router T<=8 remains exact FP32;
# bucket 16 is the only H16 router plan eligible here.
BP_B1_PLANS = {
    ("qkv_gate", 2304, 1): ((8, 1, 1, 8, 4, 1), False),
    ("unpooler", 1024, 1): ((8, 1, 1, 8, 4, 1), False),
    ("qkv_gate", 2304, 8): ((8, 1, 1, 8, 4, 1), False),
    ("pooler", 4096, 8): ((8, 1, 1, 8, 4, 1), False),
    ("unpooler", 1024, 8): ((8, 1, 1, 8, 4, 1), False),
    ("qkv_gate", 2304, 16): ((16, 1, 2, 4, 4, 4), True),
    ("pooler", 4096, 16): ((16, 1, 2, 4, 4, 2), True),
    ("unpooler", 8192, 16): ((16, 2, 1, 4, 4, 1), False),
    ("router", 256, 16): ((16, 1, 1, 8, 2, 8), True),
}
'''
block = ("# >>> muse_bf16_proj kernels (copied by dev/sync_bf16.py from " + src_path + "; top-level names\n"
         "# prefixed _bp_/BP_). Swap-AB split-K Triton projections with in-launch (atomic) reduction, tile-packed\n"
         "# and TMA variants, and a Marlin-style CUDA GEMV-MMA on losslessly 12-bit-compressed BF16 weights\n"
         "# (exact escape correction) for <= 8 tokens. Plans keyed by (layer, n, bucket of m).\n"
         "try:\n    import cupy as cp\nexcept ImportError:\n    cp = None\n"
         "from triton.tools.tensor_descriptor import TensorDescriptor  # noqa: E402\n\n"
         + "".join(parts) + b1 + "# <<< muse_bf16_proj kernels\n")
dst = open(dst_path).read()
i = dst.index("# >>> muse_bf16_proj kernels")
j = dst.index("# <<< muse_bf16_proj kernels\n") + len("# <<< muse_bf16_proj kernels\n")
open(dst_path, "w").write(dst[:i] + block + dst[j:])
print(f"synced {len(block)} chars, {len(names)} base names, H16 B1={bool(b1)}")
