"""H117: fix H116's CUDA-graph-capture blocker. Instead of raw cuLaunchKernel calls on green-context
streams inside a region torch.cuda.graph() auto-captures (which silently drops them), manually build
ONE CUgraph with explicit kernel nodes for gm_n1_r1 (G1 green ctx) and gs2_n1 (G2 green ctx), explicit
dependency edges, instantiate it once, and call cuGraphLaunch() -- a single op that an outer capture
(the judge's torch.cuda.graph()) should record as a child-graph node instead of running eagerly.
    OKC_WS=decode-h117 tools/h100/run.sh --lock python muse_decode_layer/dev/h117_green_graph.py"""
import importlib.util
import statistics
import sys

import numpy as np
import torch
from cuda.bindings import driver as cu
from cuda.bindings import nvrtc

sys.path.insert(0, "muse_decode_layer")


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


ref = load("muse_decode_layer/reference.py", "reference")
sub = load("muse_decode_layer/dev/h111_wip.py", "submission")
sub.BENCH_D19 = sub.CALIB_ROUTING = False
state = sub.prepare(ref.generate_weights(ref.WEIGHTS_SEED))
mw = state["mw"]
dev = "cuda"
torch.cuda.init()


def check(err, msg=""):
    code = err[0] if isinstance(err, tuple) else err
    if int(code) != 0:
        raise RuntimeError(f"{msg}: {code}")


def nvrtc_compile(src, opts):
    err, prog = nvrtc.nvrtcCreateProgram(src.encode(), b"moe.cu", 0, [], [])
    check(err, "create program")
    (err,) = nvrtc.nvrtcCompileProgram(prog, len(opts), [o.encode() for o in opts])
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


print("compiling PTX via nvrtc...", flush=True)
ptx = nvrtc_compile(sub.CUDA_SRC, ["--std=c++17", "-DXLD_CG=0", "-DD19_ONLY", "-DD19_NT=1", "-DD19_R=1",
                                   "-DMOE_G1ONLY=1", "--gpu-architecture=sm_90a"])
print(f"PTX ok, {len(ptx)} bytes", flush=True)

err, dev0 = cu.cuDeviceGet(0)
check(err, "cuDeviceGet")
err, total_sm = cu.cuDeviceGetDevResource(dev0, cu.CUdevResourceType.CU_DEV_RESOURCE_TYPE_SM)
check(err, "cuDeviceGetDevResource")

G1_TARGET = int(sys.argv[1]) if len(sys.argv) > 1 else 78
err, g1_only, nb1, rem1 = cu.cuDevSmResourceSplitByCount(1, total_sm, 0, G1_TARGET)
check(err, "split off G1")
groups = [g1_only[0], rem1]
sms0, sms1 = groups[0].sm.smCount, groups[1].sm.smCount
print(f"G1 {sms0} SMs, G2 {sms1} SMs", flush=True)


def make_green_ctx(group):
    err, desc = cu.cuDevResourceGenerateDesc([group], 1)
    check(err, "desc")
    err, gctx = cu.cuGreenCtxCreate(desc, dev0, cu.CUgreenCtxCreate_flags.CU_GREEN_CTX_DEFAULT_STREAM)
    check(err, "green ctx create")
    err, cctx = cu.cuCtxFromGreenCtx(gctx)
    check(err, "ctx from green")
    (err,) = cu.cuCtxPushCurrent(cctx)
    check(err, "push")
    err, mod = cu.cuModuleLoadData(ptx)
    check(err, "load module")
    cu.cuCtxPopCurrent()
    return gctx, cctx, mod


g1_gctx, g1_cctx, g1_mod = make_green_ctx(groups[0])
g2_gctx, g2_cctx, g2_mod = make_green_ctx(groups[1])
err, f_g1 = cu.cuModuleGetFunction(g1_mod, b"gm_n1_r1")
check(err, "get gm_n1_r1")
err, f_s2 = cu.cuModuleGetFunction(g2_mod, b"gs2_n1")
check(err, "get gs2_n1")
S2_SMEM = 131072 + 16384 + 2 * 8 * 1040 + 64
(err,) = cu.cuFuncSetAttribute(f_s2, cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                                S2_SMEM)
check(err, "set smem")
G1_SMEM = sub._smem_bytes(("b", 1, 1, 1))


def make_kernel_node_params(fn, grid, block, smem, arg_bufs):
    ptrs = np.array([a.ctypes.data for a in arg_bufs], dtype=np.uint64)
    params = cu.CUDA_KERNEL_NODE_PARAMS()
    params.func = fn
    params.gridDimX, params.gridDimY, params.gridDimZ = grid, 1, 1
    params.blockDimX, params.blockDimY, params.blockDimZ = block, 1, 1
    params.sharedMemBytes = smem
    params.kernelParams = ptrs.ctypes.data
    params.extra = 0
    return params, ptrs   # keep ptrs (and arg_bufs) alive as long as the node may be used/updated


def calib(batch, q_len, seed):
    gen = torch.Generator(device=dev).manual_seed(7800 + seed)
    data = sub._gen_layer_data(batch, q_len, True, gen, dev)
    stream = sub._calib_stream(batch, q_len, gen, dev)
    data["stream"] = stream
    data["attn_input"] = (stream * torch.rsqrt(stream.pow(2).mean(-1, keepdim=True) + sub.RMS_EPS)).to(torch.bfloat16)
    ids = sub.kernel_fn(data, state)[2].to(torch.int32).contiguous()
    pairs = torch.bincount((ids.long() // 32).flatten(), minlength=8)
    start = 32 * int(pairs.argmax())
    return ids, torch.tensor([start], dtype=torch.int32, device=dev), sub._route_stats(ids, start)


p = lambda t: int(t.data_ptr())  # noqa: E731

SEED = int(sys.argv[2]) if len(sys.argv) > 2 else 0
for T, (batch, q_len) in ((1, (1, 1)), (8, (1, 8))):
    ids, start, st = calib(batch, q_len, SEED)
    m = ids.shape[0]
    x = torch.randn((m, 4096), device=dev)
    x = (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-5)).to(torch.bfloat16)
    w = torch.rand((m, 8), device=dev) + 0.1
    w = (w / w.sum(-1, keepdim=True)).float().contiguous()
    inp = (x, ids, w, start)
    maxch = (m + 7) // 8
    b = sub._alloc(m, dev, 2 * 32 * maxch)
    prod = dict(sub.HARD["mw_plans"][T], pdl=False)

    def run_prod():
        bp = sub._cuda_moe_route(x, ids, w, start, prod, state)
        return sub._cuda_moe(x, w, ids, start, bp, prod, state)
    out_p = run_prod().clone()
    torch.cuda.synchronize()

    s2_args = [np.array([a], dtype=np.uint64) for a in
               (p(mw["w2q"]), p(mw["w2s"]), p(mw["g2"]), p(b["inter"]), p(b["cnt"]), p(b["lst"]))]
    s2_args += [np.array([m], dtype=np.int32)]
    s2_args += [np.array([a], dtype=np.uint64) for a in (p(b["y"]), p(b["ss"]), p(mw["nw1"]), p(b["done"]))]
    s2_args += [np.array([maxch], dtype=np.int32), np.array([128], dtype=np.int32)]

    g1_args = [np.array([a], dtype=np.uint64) for a in
               (p(mw["w13q"]), p(mw["w13s"]), p(mw["g13"]), p(mw["w2q"]), p(mw["w2s"]), p(mw["g2"]), p(x),
                p(b["cnt"]), p(b["lst"]))]
    g1_args += [np.array([m], dtype=np.int32)]
    g1_args += [np.array([a], dtype=np.uint64) for a in (p(b["inter"]), p(b["y"]), p(b["ss"]), p(mw["nw1"]),
                                                          p(b["done"]))]
    g1_args += [np.array([maxch], dtype=np.int32)]
    g1_args += [np.array([a], dtype=np.uint64) for a in (p(ids), p(w), p(start), p(b["pos"]), p(b["out"]))]

    # Build ONE graph with an empty start node, two kernel nodes (G1, G2) depending on it, done.
    err, graph = cu.cuGraphCreate(0)
    check(err, "graph create")
    err, start_node = cu.cuGraphAddEmptyNode(graph, [], 0)
    check(err, "empty node")
    g1_params, g1_ptrs = make_kernel_node_params(f_g1, sms0 * 2, 128, G1_SMEM, g1_args)
    err, g1_node = cu.cuGraphAddKernelNode(graph, [start_node], 1, g1_params)
    check(err, "add g1 node")
    s2_params, s2_ptrs = make_kernel_node_params(f_s2, sms1, 128, S2_SMEM, s2_args)
    err, s2_node = cu.cuGraphAddKernelNode(graph, [start_node], 1, s2_params)
    check(err, "add s2 node")
    err, gexec = cu.cuGraphInstantiate(graph, 0)
    check(err, "instantiate")
    print(f"T{T}: graph built & instantiated OK ({sms0}/{sms1} SMs)", flush=True)

    def launch_moe_subgraph():
        """Eager: cuGraphLaunch the instantiated exec (fast path, works outside capture). Capturing:
        splice the un-instantiated `graph` in as a child-graph node of the active capture (the only
        supported way to embed a pre-built, possibly cross-context graph into an outer capture)."""
        s = cu.CUstream(torch.cuda.current_stream().cuda_stream)
        err, status, cap_id, cap_graph, deps, edge_data, ndeps = cu.cuStreamGetCaptureInfo(s)
        check(err, "get capture info")
        if int(status) == int(cu.CUstreamCaptureStatus.CU_STREAM_CAPTURE_STATUS_ACTIVE):
            err, child_node = cu.cuGraphAddChildGraphNode(cap_graph, deps, ndeps, graph)
            check(err, "add child graph node")
            (err,) = cu.cuStreamUpdateCaptureDependencies(
                s, [child_node], None, 1,
                cu.CUstreamUpdateCaptureDependencies_flags.CU_STREAM_SET_CAPTURE_DEPENDENCIES)
            check(err, "update deps")
        else:
            (err,) = cu.cuGraphLaunch(gexec, s)
            check(err, "graph launch")

    def run_graphexec():
        sub._launch_route(mw, inp, b)
        launch_moe_subgraph()
        sub._launch_fin(mw, inp, b)
        return b["out"]

    out_g = run_graphexec().clone()
    torch.cuda.synchronize()
    err_val = sub._rel(out_g, out_p)
    print(f"  eager correctness err={err_val:.2e}", flush=True)

    # The real gate: wrap it in torch.cuda.graph() the way the judge would, and check replay.
    # Both sides graph-captured (symmetric: no eager-vs-replay bias) and cold-L2 flushed before
    # every timed call (matching tools/h100/bench.py's methodology -- H117's original version did
    # neither, which inflated the apparent win; see H119's follow-up).
    try:
        flush = torch.empty(512 << 20, dtype=torch.uint8, device=dev)

        def graph_of(fn):
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                fn(); fn()
            torch.cuda.current_stream().wait_stream(s)
            gr = torch.cuda.CUDAGraph()
            with torch.cuda.graph(gr):
                out = fn()
            return gr, out

        g, out_cap = graph_of(run_graphexec)
        g_prod, out_cap_prod = graph_of(run_prod)
        g.replay()
        torch.cuda.synchronize()
        cap_err = sub._rel(out_cap, out_p)
        print(f"  OUTER torch.cuda.graph() capture OK, replay err={cap_err:.2e}", flush=True)

        def t(gr, n=20):
            gr.replay()
            torch.cuda.synchronize()
            ts = []
            for _ in range(n):
                flush.zero_()
                a, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                a.record(); gr.replay(); e.record()
                torch.cuda.synchronize()
                ts.append(1000 * a.elapsed_time(e))
            return statistics.median(ts)

        us_p = t(g_prod)
        us_cap = t(g)
        print(f"  timing (cold-L2, both graph-captured): prod {us_p:.1f} us | green-graph {us_cap:.1f} us "
              f"({100 * (us_cap / us_p - 1):+.1f}%)", flush=True)
    except Exception as exc:  # noqa: BLE001
        print(f"  OUTER CAPTURE FAILED: {type(exc).__name__}: {exc}", flush=True)
