"""Copy muse_moe_w4a16's expert kernels and launch helpers into submission.py between the markers.
    python3 muse_decode_layer/dev/sync_moe.py [path/to/moe/submission.py]
Every CUDA kernel taking `int start` is patched to read it from device memory (`const int* startp`), and
the host launchers pass the local_start tensor's pointer instead of an int."""
import re
import sys

src_path = sys.argv[1] if len(sys.argv) > 1 else "muse_moe_w4a16/submission.py"
dst_path = "muse_decode_layer/submission.py"
src = open(src_path).read()


def between(a, b, include_b=False):
    i = src.index(a)
    j = src.index(b, i)
    return src[i:j + (len(b) if include_b else 0)]


cuda = between('CUDA_SRC = r"""', "# --------------------------------------------------------------------------- weight packing")
pack = between("# --- pack begin", "# --- pack end", include_b=True)
helpers = between("def _codes(packed):", "# --------------------------------------------------------------------------- kernel runner")
runner = between("BUCKETS = (", "def _run_mine(")

# CUDA: the extern kernels' `int start` -> device pointer. Plain kernels read it at entry; the DEF_M
# macro's kernels pass *startp to the device function (which keeps its int parameter).
n_patched = 0
out, pos = [], 0
for m in re.finditer(r'(extern "C" __global__ void[^{;#]*?\()([^)]*)\)\s*\{', cuda):
    params = m.group(2)
    if re.search(r"\bint start\b", params) and "\\" not in params:
        params2 = re.sub(r"\bint start\b", "const int* __restrict__ startp", params)
        out.append(cuda[pos:m.start()] + m.group(1) + params2 + ") {\n  const int start = *startp;")
        pos = m.end()
        n_patched += 1
out.append(cuda[pos:])
cuda = "".join(out)
if "#define DEF_M(" in cuda:
    i = cuda.index("#define DEF_M(")
    j = cuda.index("\n\n", i) if "\n\n" in cuda[i:] else len(cuda)
    j = cuda.index("DEF_M(gm", i + 10)
    macro = cuda[i:j]
    assert macro.count("int start,") == 1 and macro.count("start, pos, out); }") == 1, macro
    macro = macro.replace("int start,", "const int* __restrict__ startp,").replace("start, pos, out); }", "*startp, pos, out); }")
    cuda = cuda[:i] + macro + cuda[j:]
    n_patched += 1
n_macro = 0
left = [ln for ln in cuda.splitlines() if re.search(r"\bint start\b", ln)]
print("remaining `int start` (device functions keep it):", *left, sep="\n  ")
runner = runner.replace("_i(start)", "_p(start)")
block = ("# >>> muse_moe_w4a16 kernels (copied by dev/sync_moe.py from " + src_path + "; local_start patched\n"
         "# to come from device memory). Swap-AB mma.sync grouped GEMMs on repacked NVFP4 (BF16x2-FMA dequant),\n"
         "# SiLU*up fused in GEMM1, (1+w) scale and per-route sum of squares in GEMM2, a one-CTA route kernel and a\n"
         "# finalize kernel (RMSNorm + routing-weighted sum); families A/B/C and merged GEMM1+GEMM2 (M).\n"
         "import numpy as np  # noqa: E402\n\nH = 4096\nI = 4096\nN_LOCAL = 32\nSCALE_BIAS = 2.0 ** 22\n\n"
         + cuda + pack + "\n\n\n" + helpers + runner + "# <<< muse_moe_w4a16 kernels\n")
dst = open(dst_path).read()
a = dst.index("# >>> muse_moe_w4a16 kernels")
b = dst.index("# <<< muse_moe_w4a16 kernels\n") + len("# <<< muse_moe_w4a16 kernels\n")
open(dst_path, "w").write(dst[:a] + block + dst[b:])
print(f"synced {len(block)} chars; patched {n_patched} extern kernels, {n_macro} other `int start`")
