"""Compile the submission's CUDA source to a cubin with NVRTC (CPU only) and write it to h100_out/."""
import importlib.util, os, sys
sys.path.insert(0, "muse_moe_w4a16")
spec = importlib.util.spec_from_file_location("sub", "muse_moe_w4a16/submission.py")
sub = importlib.util.module_from_spec(spec); spec.loader.exec_module(sub)
from cuda.bindings import nvrtc
src = sub.CUDA_SRC.encode()
err, prog = nvrtc.nvrtcCreateProgram(src, b"k.cu", 0, [], [])
opts = [b"--std=c++17", b"--gpu-architecture=sm_90"]
err, = nvrtc.nvrtcCompileProgram(prog, len(opts), opts)
err, n = nvrtc.nvrtcGetProgramLogSize(prog); log = b" " * n; nvrtc.nvrtcGetProgramLog(prog, log); print(log.decode()[:2000])
err, n = nvrtc.nvrtcGetCUBINSize(prog); cubin = b" " * n; nvrtc.nvrtcGetCUBIN(prog, cubin)
os.makedirs("h100_out", exist_ok=True)
open("h100_out/moe.cubin", "wb").write(cubin)
print("cubin", n)
