"""Run submission.py's in-prepare() tuner on the H100: python muse_bf16_proj/dev/tune.py [small|large|all]"""
import sys
sys.path.insert(0, "muse_bf16_proj")
import importlib.util
spec = importlib.util.spec_from_file_location("submission", "muse_bf16_proj/submission.py")
sub = importlib.util.module_from_spec(spec); spec.loader.exec_module(sub)
import reference
groups = {"small": ((("router",), (1, 8, 32)), (("unpooler", "qkv_gate", "pooler", "o"), (1, 8, 16, 32))),
          "large": ((("router", "unpooler", "qkv_gate", "pooler", "o"), (128, 256)),)}
which = sys.argv[1] if len(sys.argv) > 1 else "all"
sub.TUNE = True
sub.TUNE_BUDGET_S = 1e9
sub.TUNE_GROUPS = groups["small"] + groups["large"] if which == "all" else groups[which]
sub.prepare(reference.generate_weights(reference.WEIGHTS_SEED))
