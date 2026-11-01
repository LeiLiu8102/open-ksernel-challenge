import sys
sys.path.insert(0, "muse_decode_layer")
import importlib.util

def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m

ref = load("muse_decode_layer/reference.py", "reference")
sub = load("muse_decode_layer/dev/h111_wip.py", "submission")
sub.BENCH_D19 = sub.CALIB_ROUTING = False
import cupy as cp
mod = cp.RawModule(code=sub.CUDA_SRC, options=("--std=c++17", "-DXLD_CG=0", "-DD19_ONLY", "-DD19_NT=1", "-DD19_R=1", "-DMOE_G1ONLY=1"))
f_g1, f_s2 = mod.get_function("gm_n1_r1"), mod.get_function("gs2_n1")
S2_SMEM = 131072 + 16384 + 2 * 8 * 1040 + 64
f_s2.max_dynamic_shared_size_bytes = S2_SMEM
G1_SMEM = sub._smem_bytes(("b", 1, 1, 1))
for name, fn, smem in (("gs2_n1", f_s2, S2_SMEM), ("gm_n1_r1", f_g1, G1_SMEM)):
    print(name, "num_regs", fn.num_regs, "local_size", fn.local_size_bytes, "shared_size(static)", fn.shared_size_bytes,
          "max_dyn_smem", getattr(fn, "max_dynamic_shared_size_bytes", "?"))
    total_regs = fn.num_regs * 128
    total_smem = fn.shared_size_bytes + smem
    print(f"  per-block: {total_regs} regs, {total_smem} B smem, 128 threads")
SM_SMEM = 233472
SM_REGS = 65536
s2_smem = f_s2.shared_size_bytes + S2_SMEM
g1_smem = f_g1.shared_size_bytes + G1_SMEM
s2_regs = f_s2.num_regs * 128
g1_regs = f_g1.num_regs * 128
for g1bps in (1, 2, 3):
    smem_ok = s2_smem + g1bps * g1_smem <= SM_SMEM
    regs_ok = s2_regs + g1bps * g1_regs <= SM_REGS
    print(f"1x gs2 + {g1bps}x gm_n1_r1 per SM: smem {s2_smem + g1bps*g1_smem}/{SM_SMEM} ok={smem_ok}; "
          f"regs {s2_regs + g1bps*g1_regs}/{SM_REGS} ok={regs_ok}")
