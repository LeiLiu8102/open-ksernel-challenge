"""H117 isolation: does torch.cuda.graph() capture a raw cu.cuGraphLaunch() at all, even for a
single-context (no green context) pre-built CUgraph? Narrows whether H117's garbage-replay bug is
cross-context-specific or a general cuda.bindings/torch interop issue, then tries the documented
fix: cuStreamGetCaptureInfo + cuGraphAddChildGraphNode to splice a pre-built graph into the ACTIVE
capture (cuGraphLaunch of an instantiated exec is explicitly unsupported during capture -- confirmed
via CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED once the stale-stream-handle bug was fixed).
    OKC_WS=decode-h117b tools/h100/run.sh --lock python muse_decode_layer/dev/h117b_isolate.py"""
import numpy as np
import torch
from cuda.bindings import driver as cu
from cuda.bindings import nvrtc

torch.cuda.init()
torch.zeros(1, device="cuda")   # force a real allocation so the primary context is actually live


def check(err, msg=""):
    code = err[0] if isinstance(err, tuple) else err
    if int(code) != 0:
        raise RuntimeError(f"{msg}: {code}")


SRC = r"""
extern "C" __global__ void inc(int* p, int n) {
  if (threadIdx.x == 0 && blockIdx.x == 0) p[0] += n;
}
"""
err, prog = nvrtc.nvrtcCreateProgram(SRC.encode(), b"t.cu", 0, [], [])
check(err, "create")
(err,) = nvrtc.nvrtcCompileProgram(prog, 1, [b"--gpu-architecture=sm_90a"])
check(err, "compile")
err, sz = nvrtc.nvrtcGetPTXSize(prog)
ptx = bytearray(sz)
(err,) = nvrtc.nvrtcGetPTX(prog, ptx)
ptx = bytes(ptx)

err, dev0 = cu.cuDeviceGet(0)
check(err, "device get")
err, prim_ctx = cu.cuDevicePrimaryCtxRetain(dev0)
check(err, "retain primary ctx")
(err,) = cu.cuCtxPushCurrent(prim_ctx)
check(err, "push primary ctx")
err, mod = cu.cuModuleLoadData(ptx)
check(err, "load in main ctx")
err, fn = cu.cuModuleGetFunction(mod, b"inc")
check(err, "get fn")

buf = torch.zeros(1, dtype=torch.int32, device="cuda")
ptr_arg = np.array([buf.data_ptr()], dtype=np.uint64)
n_arg = np.array([1], dtype=np.int32)
ptrs = np.array([ptr_arg.ctypes.data, n_arg.ctypes.data], dtype=np.uint64)

params = cu.CUDA_KERNEL_NODE_PARAMS()
params.func = fn
params.gridDimX, params.gridDimY, params.gridDimZ = 1, 1, 1
params.blockDimX, params.blockDimY, params.blockDimZ = 32, 1, 1
params.sharedMemBytes = 0
params.kernelParams = ptrs.ctypes.data
params.extra = 0

err, child_graph = cu.cuGraphCreate(0)
check(err, "child graph create")
err, node = cu.cuGraphAddKernelNode(child_graph, [], 0, params)
check(err, "add node")
err, gexec = cu.cuGraphInstantiate(child_graph, 0)
check(err, "instantiate")

main_stream = cu.CUstream(torch.cuda.current_stream().cuda_stream)
(err,) = cu.cuGraphLaunch(gexec, main_stream)
check(err, "eager launch")
torch.cuda.synchronize()
print("eager (uncaptured) graph launch: buf =", buf.item(), "(expect 1)", flush=True)


def splice_child_into_capture():
    """While the current stream is being captured, insert child_graph as a child-graph node of the
    capturing graph at the current dependency frontier, then advance the frontier past it."""
    s = cu.CUstream(torch.cuda.current_stream().cuda_stream)
    err, status, cap_id, cap_graph, deps, edge_data, ndeps = cu.cuStreamGetCaptureInfo(s)
    check(err, "get capture info")
    assert int(status) == int(cu.CUstreamCaptureStatus.CU_STREAM_CAPTURE_STATUS_ACTIVE), status
    err, child_node = cu.cuGraphAddChildGraphNode(cap_graph, deps, ndeps, child_graph)
    check(err, "add child graph node")
    (err,) = cu.cuStreamUpdateCaptureDependencies(
        s, [child_node], None, 1,
        cu.CUstreamUpdateCaptureDependencies_flags.CU_STREAM_SET_CAPTURE_DEPENDENCIES)
    check(err, "update deps")


buf.zero_()
torch.cuda.synchronize()
g = torch.cuda.CUDAGraph()
with torch.cuda.graph(g):
    splice_child_into_capture()
g.replay()
torch.cuda.synchronize()
print("after capture+replay: buf =", buf.item(), "(expect 1 if captured correctly)", flush=True)
g.replay()
torch.cuda.synchronize()
print("after a SECOND replay: buf =", buf.item(), "(expect 2 if the node truly reran)", flush=True)
