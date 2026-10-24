"""Copy muse_bf16_proj's projection kernels (Triton + compressed CUDA) into submission.py between the
BEGIN/END markers, prefixing every top-level name (_x -> _bp_x, NAME -> BP_NAME) outside the CUDA source.
    python3 muse_decode_layer/dev/sync_bf16.py [path/to/bf16/submission.py]"""
import re
import sys

src_path = sys.argv[1] if len(sys.argv) > 1 else "muse_bf16_proj/submission.py"
dst_path = "muse_decode_layer/submission.py"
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
block = ("# >>> muse_bf16_proj kernels (copied by dev/sync_bf16.py from " + src_path + "; top-level names\n"
         "# prefixed _bp_/BP_). Swap-AB split-K Triton projections with in-launch (atomic) reduction, tile-packed\n"
         "# and TMA variants, and a Marlin-style CUDA GEMV-MMA on losslessly 12-bit-compressed BF16 weights\n"
         "# (exact escape correction) for <= 8 tokens. Plans keyed by (layer, n, bucket of m).\n"
         "try:\n    import cupy as cp\nexcept ImportError:\n    cp = None\n"
         "from triton.tools.tensor_descriptor import TensorDescriptor  # noqa: E402\n\n"
         + "".join(parts) + "# <<< muse_bf16_proj kernels\n")
dst = open(dst_path).read()
i = dst.index("# >>> muse_bf16_proj kernels")
j = dst.index("# <<< muse_bf16_proj kernels\n") + len("# <<< muse_bf16_proj kernels\n")
open(dst_path, "w").write(dst[:i] + block + dst[j:])
print(f"synced {len(block)} chars, {len(names)} names: {sorted(names)}")
