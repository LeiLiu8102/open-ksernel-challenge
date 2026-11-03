"""Writes a candidate = a base submission + dev/bnd_lib.py (the boundary-1 fold, T=1 by default) + the prepare hook.

    python3 muse_decode_layer/dev/bnd_wire.py muse_decode_layer/dev/versions/S07.py muse_decode_layer/dev/bnd_fold.py [--tokens 1]
"""
import sys

base, out = sys.argv[1], sys.argv[2]
tokens = sys.argv[sys.argv.index("--tokens") + 1] if "--tokens" in sys.argv else "1"
src = open(base).read()
lib = open("muse_decode_layer/dev/bnd_lib.py").read()
lib = lib[lib.index("_BND_DEFS = r"):]            # drop the module docstring; the header comment below replaces it
header = ("# >>> boundary-1 fold (H160-H163, dev/bnd_lib.py): the attention boundary as a linear rearrangement, no inter-CTA barrier.\n"
          "# o epilogue writes f, u = wn a s, v = wn b f and per-CTA sums; the pooler / router prologues add them in a fixed\n"
          "# order and fold x on load; only the token counts that passed prepare()'s gate take it.\n")
marker = "# ============================================================ prepare and the dev harness\n"
assert src.count(marker) == 1
src = src.replace(marker, header + lib + "\n_kernel_fn_base = kernel_fn\nkernel_fn = kernel_fn_bnd\n# <<< boundary-1 fold\n\n\n" + marker)
hook = "    _wgs_setup(state, weights, t0)\n    _log(f\"use qk="
hook_sk = "    _wgs_setup(state, weights, t0)\n    _sk_setup(state, weights, t0)\n    _log(f\"use qk="   # base with the T1 thin-unit MoE (H151)
if src.count(hook_sk) == 1:
    hook = hook_sk
assert src.count(hook) == 1
src = src.replace(hook, hook[:hook.rindex("    _log")] + "    _bnd_setup(state, weights, t0)\n    _log(f\"use qk=")
src = src.replace("BND_TOKENS = {1}", "BND_TOKENS = {" + tokens + "}")
open(out, "w").write(src)
print("wrote", out, len(src))
