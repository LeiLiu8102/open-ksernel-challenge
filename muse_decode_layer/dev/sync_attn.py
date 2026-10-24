"""Copy muse_attention_decode's kernels and host code (v3 attention, sliding kernel, plans) into
submission.py between the BEGIN/END markers, prefixing top-level names (_x -> _at_x, NAME -> AT_NAME).
    python3 muse_decode_layer/dev/sync_attn.py [path/to/attention/submission.py]"""
import re
import sys

src_path = sys.argv[1] if len(sys.argv) > 1 else "muse_attention_decode/submission.py"
dst_path = "muse_decode_layer/submission.py"
src = open(src_path).read()
a = src.index("LOG2E = ")
b = src.index("def kernel_fn(")
region = src[a:b]
names = set(re.findall(r"^(?:def|class)\s+(\w+)", region, re.M)) | set(re.findall(r"^(\w+)\s*=", region, re.M))
ren = {n: ("_at" + n if n.startswith("_") else "AT_" + n) for n in names}
pat = re.compile(r"\b(" + "|".join(sorted(map(re.escape, names), key=len, reverse=True)) + r")\b")
region = pat.sub(lambda m: ren[m.group(1)], region)
block = ("# >>> muse_attention_decode kernels (copied by dev/sync_attn.py from " + src_path + "; top-level\n"
         "# names prefixed _at_/AT_). v3: split-KV attention with a block-diagonal query tile over both KV heads,\n"
         "# QK norm/RoPE/cache store fused, parallel merge + RMSNorm x sigmoid(gate); slide: straight-line\n"
         "# sliding-window decode kernel. Plans keyed by (batch, q_len, Hq, Hkv, sliding, page).\n"
         "import os  # noqa: E402\n\n" + region + "# <<< muse_attention_decode kernels\n")
dst = open(dst_path).read()
i = dst.index("# >>> muse_attention_decode kernels")
j = dst.index("# <<< muse_attention_decode kernels\n") + len("# <<< muse_attention_decode kernels\n")
open(dst_path, "w").write(dst[:i] + block + dst[j:])
print(f"synced {len(block)} chars, {len(names)} names")
