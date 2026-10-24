"""Interpreter check of individual muse_bf16_proj plans, inside the okc-interp image:
    docker run --rm -v "$PWD:/work" -w /work okc-interp python tools/interp/bf16_plans.py /work/muse_bf16_proj/submission.py
Edit `cases` to the (layer, m, plan) triples to verify."""
import os, sys
sys.path.insert(0, "/work/tools/interp"); sys.path.insert(0, "/work/muse_bf16_proj")
import run_check as rc
sys.meta_path.insert(0, rc._StubFinder()); rc._patch_cuda(); rc._patch_interpreter_bf16_dot()
reference = rc._load("/work/muse_bf16_proj/reference.py", "reference")
sub = rc._load(sys.argv[1], "submission")
sub.TUNE = False; sub.PLANS.clear()
weights = reference.generate_weights(reference.WEIGHTS_SEED, device="cpu")
state = sub.prepare(weights)
cases = [  # (layer, m, plan)
    ("router", 8, ("q", 64, 16, 128, 16, 4, 4, 1)), ("router", 1, ("q", 32, 16, 256, 8, 4, 4, 1)),
    ("unpooler", 8, ("q", 64, 16, 128, 8, 4, 4, 1)), ("unpooler", 5, ("t", 64, 16, 64, 16, 4, 8, 1)),
    ("qkv_gate", 8, ("q", 64, 16, 128, 4, 4, 4, 1)), ("qkv_gate", 32, ("t", 64, 32, 128, 8, 4, 4, 1)),
    ("pooler", 16, ("q", 32, 16, 256, 1, 4, 4, 0)), ("pooler", 32, ("q", 64, 32, 128, 2, 4, 4, 1)),
    ("o", 16, ("q", 128, 16, 128, 2, 4, 4, 1)), ("unpooler", 32, ("q", 16, 32, 512, 1, 4, 3, 0)),
    ("pooler", 128, ("u", 128, 128, 64, 4, 8, 4, 1)), ("pooler", 130, ("u", 256, 128, 64, 4, 8, 3, 1)),
    ("unpooler", 256, ("u", 128, 64, 64, 1, 4, 4, 0)), ("qkv_gate", 200, ("u", 128, 256, 64, 4, 8, 3, 1)),
    ("o", 256, ("t", 256, 128, 64, 2, 8, 3, 1)), ("router", 128, ("u", 128, 128, 64, 32, 8, 4, 1)),
    ("router", 256, ("u", 64, 128, 64, 16, 4, 4, 1)), ("router", 100, ("u", 128, 64, 64, 16, 4, 4, 1)),
]
bad = 0
for i, (layer, m, plan) in enumerate(cases):
    data = reference.generate_input(m, layer, seed=100 + i, device="cpu")
    n = data["config"]["n"]
    for _ in range(2):  # twice: counters and accumulators must be reset by the first call
        out = sub._project(data["x"], layer, n, state, plan)
    ok, msg = reference.check_implementation(data, out, weights)
    bad += not ok
    print(f"{'PASS' if ok else 'FAIL'} {layer} m={m} {plan}: {msg}", flush=True)
print("all ok" if not bad else f"{bad} FAILED")
