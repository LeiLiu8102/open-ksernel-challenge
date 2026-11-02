"""Build a self-contained dev candidate: base file + the sk2 core text (dev/sk2_core.py up to its harness) and a
prepare() hook. Usage: python3 make_sk2_file.py BASE OUT [sweep]"""
import sys

base, out = sys.argv[1], sys.argv[2]
sweep = len(sys.argv) > 3 and sys.argv[3] == "sweep"
core = open("muse_decode_layer/dev/sk2_core.py").read()
core = core[core.index("import ctypes"):core.index("def bench():")]
s = open(base).read()
marker = "def _bench_layer_moe(state, weights, t0):"
assert marker in s
hook = '''
BENCH_SK2 = %s   # H134: sk2 dense GEMVs vs production, paired cold-L2 graph replay per (layer, T) on the judge GPU


def _bench_sk2(state, weights, t0):
    if not BENCH_SK2:
        return
    bench_table(lambda x, layer, n: _dense(x, layer, n, state), weights, log=_log)


''' % ("True" if sweep else "False")
s = s.replace(marker, "# ---- sk2 core (dev/sk2_core.py) ----\n" + core + hook + marker, 1)
s = s.replace('("layer-moe", _bench_layer_moe)', '("sk2", _bench_sk2), ("layer-moe", _bench_layer_moe)', 1)
open(out, "w").write(s)
