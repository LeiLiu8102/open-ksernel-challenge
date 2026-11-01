"""H115: minimal feasibility test for CUDA Green Contexts (static SM partitioning) as a lower-risk
alternative to H111's two co-resident persistent grids (which hit a CUDA block-scheduler fairness gap).
Gate: can we actually split SMs, load a module and launch a kernel into each green-context partition,
confirm (via %smid) that each partition's blocks land only on its assigned physical SMs, and that two
partitions run two long kernels concurrently (not serialized)?
    OKC_WS=decode-h115 tools/h100/run.sh --lock python muse_decode_layer/dev/h115_green_ctx.py"""
import time

import numpy as np
import torch
from cuda.bindings import driver as cu
from cuda.bindings import nvrtc

SRC = r"""
extern "C" __global__ void smid_probe(int* out, int n, long long spin_cycles) {
  unsigned int smid;
  asm("mov.u32 %0, %%smid;" : "=r"(smid));
  if (threadIdx.x == 0 && blockIdx.x < n) out[blockIdx.x] = (int)smid;
  long long start = clock64();
  while (clock64() - start < spin_cycles) {}
}
"""


def check(err, msg=""):
    if isinstance(err, tuple):
        code = err[0]
    else:
        code = err
    if int(code) != 0:
        raise RuntimeError(f"{msg}: {code}")


def nvrtc_compile(src):
    err, prog = nvrtc.nvrtcCreateProgram(src.encode(), b"smid_probe.cu", 0, [], [])
    check(err, "create program")
    (err,) = nvrtc.nvrtcCompileProgram(prog, 1, [b"--gpu-architecture=sm_90a"])
    if int(err) != 0:
        err2, log_size = nvrtc.nvrtcGetProgramLogSize(prog)
        log = bytearray(log_size)
        nvrtc.nvrtcGetProgramLog(prog, log)
        raise RuntimeError(log.decode())
    err, ptx_size = nvrtc.nvrtcGetPTXSize(prog)
    check(err, "ptx size")
    ptx = bytearray(ptx_size)
    (err,) = nvrtc.nvrtcGetPTX(prog, ptx)
    check(err, "get ptx")
    return bytes(ptx)


def main():
    torch.cuda.init()
    ptx = nvrtc_compile(SRC)
    print(f"PTX compiled, {len(ptx)} bytes", flush=True)

    err, dev = cu.cuDeviceGet(0)
    check(err, "cuDeviceGet")
    err, total_sm = cu.cuDeviceGetDevResource(dev, cu.CUdevResourceType.CU_DEV_RESOURCE_TYPE_SM)
    check(err, "cuDeviceGetDevResource")
    print("total SMs:", total_sm.sm.smCount, flush=True)

    # Split into 2 groups of 64 SMs each (minCount=64 so we get an even, sizeable split, not the
    # default-granularity 8+8+116 seen in the scoping probe).
    err, groups, nbgroups, rem = cu.cuDevSmResourceSplitByCount(2, total_sm, 0, 64)
    check(err, "cuDevSmResourceSplitByCount")
    print(f"nbgroups={nbgroups} remainder smCount={rem.sm.smCount}", flush=True)
    for i in range(nbgroups):
        print(f"  group {i} smCount={groups[i].sm.smCount}", flush=True)
    assert nbgroups >= 2, "need at least 2 partitions"

    out = torch.full((512,), -1, dtype=torch.int32, device="cuda")

    results = []
    for gi in range(2):
        out_ptr = out.data_ptr() + gi * 256 * 4   # private 256-int region per partition, no race
        err, desc = cu.cuDevResourceGenerateDesc([groups[gi]], 1)
        check(err, "cuDevResourceGenerateDesc")
        err, green_ctx = cu.cuGreenCtxCreate(desc, dev, cu.CUgreenCtxCreate_flags.CU_GREEN_CTX_DEFAULT_STREAM)
        check(err, "cuGreenCtxCreate")
        err, gctx_as_ctx = cu.cuCtxFromGreenCtx(green_ctx)
        check(err, "cuCtxFromGreenCtx")
        (err,) = cu.cuCtxPushCurrent(gctx_as_ctx)
        check(err, "cuCtxPushCurrent")
        try:
            err, mod = cu.cuModuleLoadData(ptx)
            check(err, "cuModuleLoadData")
            err, fn = cu.cuModuleGetFunction(mod, b"smid_probe")
            check(err, "cuModuleGetFunction")
            err, stream = cu.cuGreenCtxStreamCreate(green_ctx, cu.CUstream_flags.CU_STREAM_NON_BLOCKING, 0)
            check(err, "cuGreenCtxStreamCreate")
            n = 256
            spin_cycles = np.int64(2_000_000_000)   # ~1 s of spin on H100 (~1.98 GHz), to test overlap
            args = (np.array([out_ptr], dtype=np.uint64), np.array([n], dtype=np.int32),
                    np.array([spin_cycles], dtype=np.int64))
            arg_ptrs = np.array([a.ctypes.data for a in args], dtype=np.uint64)
            t0 = time.time()
            (err,) = cu.cuLaunchKernel(fn, n, 1, 1, 128, 1, 1, 0, stream, arg_ptrs.ctypes.data, 0)
            check(err, "cuLaunchKernel")
            results.append((green_ctx, stream, t0))
        finally:
            cu.cuCtxPopCurrent()

    # Wait for both streams (both should be ~1s if truly concurrent; ~2s if serialized).
    for green_ctx, stream, t0 in results:
        (err,) = cu.cuStreamSynchronize(stream)
        check(err, "cuStreamSynchronize")
        print(f"partition finished after {time.time() - t0:.2f}s (wall, since its own launch)", flush=True)

    smids = out.cpu().numpy()
    seen0 = sorted(set(int(v) for v in smids[:256] if v >= 0))
    print(f"partition 0 SM ids touched ({len(seen0)}): {seen0}", flush=True)
    seen1 = sorted(set(int(v) for v in smids[256:512] if v >= 0))
    print(f"partition 1 SM ids touched ({len(seen1)}): {seen1}", flush=True)
    overlap = set(seen0) & set(seen1)
    print(f"overlap between partitions: {sorted(overlap)} (expect empty if partitioning works)", flush=True)


main()
