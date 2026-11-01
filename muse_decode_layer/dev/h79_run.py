"""Run prepare() of dev/h79_wip.py (H79 timeline instrumentation) on the H100 with the reference weights.
    OKC_WS=decode-d19 tools/h100/run.sh --lock python muse_decode_layer/dev/h79_run.py"""
import importlib.util
import sys

sys.path.insert(0, "muse_decode_layer")


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


ref = load("muse_decode_layer/reference.py", "reference")
sub = load("muse_decode_layer/dev/h79_wip.py", "submission")
sub.prepare(ref.generate_weights(ref.WEIGHTS_SEED))
