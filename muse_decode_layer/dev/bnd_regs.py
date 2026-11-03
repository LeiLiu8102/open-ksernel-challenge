import importlib.util, sys, os
sys.path.insert(0, "muse_decode_layer")
def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(spec); sys.modules[name] = m; spec.loader.exec_module(m); return m
sub = load("muse_decode_layer/submission.py", "submission")
exec(open("muse_decode_layer/dev/bnd_lib.py").read(), sub.__dict__)
for cfg in [(8, 1, 1, 8, 4, 1), (8, 2, 1, 8, 2, 1), (8, 1, 1, 8, 2, 1), (16, 2, 1, 4, 8, 1)]:
    ntok, R, RW, KW, U, S = cfg
    fp = sub._bp_b1_kernel(ntok, R, RW, KW, U, False, False, True, 0, 0, 1)
    for mode in ("x", "ss"):
        fx = sub._bnd_kernel(ntok, R, RW, KW, U, mode, 1)
        print(cfg, mode, "plain regs", fp.num_regs, "local", fp.local_size_bytes, "| fold regs", fx.num_regs, "local", fx.local_size_bytes, flush=True)
