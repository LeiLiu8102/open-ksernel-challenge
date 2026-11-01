"""H116: port H111's G1-only + gs2 (G2-from-smem) kernels to run on disjoint Green Context SM
partitions (H115 validated the mechanism) instead of co-resident grids on the full SM count (which
hit a scheduler fairness gap in H111). Raw driver API throughout (cuModuleLoadData/cuLaunchKernel per
green context) since cupy's RawModule context handling is not verified to respect a pushed green
context. First correctness, then timing vs production at T1/T8.
    OKC_WS=decode-h116 tools/h100/run.sh --lock python muse_decode_layer/dev/h116_green_moe.py"""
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
print("total SMs:", total_sm.sm.smCount, flush=True)

G1_TARGET = int(sys.argv[1]) if len(sys.argv) > 1 else 88   # 2:1 split: G1 (gate+up) ~2x G2's (down) width
err, g1_only, nb1, rem1 = cu.cuDevSmResourceSplitByCount(1, total_sm, 0, G1_TARGET)
check(err, "split off G1")
groups = [g1_only[0], rem1]
print(f"G1 group sms={groups[0].sm.smCount} G2 group (remainder) sms={groups[1].sm.smCount}", flush=True)
nbgroups = 2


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
    err, stream = cu.cuGreenCtxStreamCreate(gctx, cu.CUstream_flags.CU_STREAM_NON_BLOCKING, 0)
    check(err, "stream create")
    cu.cuCtxPopCurrent()
    return gctx, cctx, mod, stream


g1_gctx, g1_cctx, g1_mod, g1_stream = make_green_ctx(groups[0])
g2_gctx, g2_cctx, g2_mod, g2_stream = make_green_ctx(groups[1])
sms0 = groups[0].sm.smCount
sms1 = groups[1].sm.smCount
print(f"G1 partition {sms0} SMs, G2 partition {sms1} SMs", flush=True)

err, f_g1 = cu.cuModuleGetFunction(g1_mod, b"gm_n1_r1")
check(err, "get gm_n1_r1")
err, f_s2 = cu.cuModuleGetFunction(g2_mod, b"gs2_n1")
check(err, "get gs2_n1")
S2_SMEM = 131072 + 16384 + 2 * 8 * 1040 + 64
(err,) = cu.cuFuncSetAttribute(f_s2, cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                                S2_SMEM)
check(err, "set smem")
G1_SMEM = sub._smem_bytes(("b", 1, 1, 1))


def launch_raw(fn, stream, grid, block, smem, *args):
    buf = [np.array([a], dtype=np.uint64) if isinstance(a, (int, np.uint64)) and a > 2**31
           else np.array([a], dtype=np.int32) if isinstance(a, int)
           else np.array([a], dtype=np.uint64) for a in args]
    ptrs = np.array([b.ctypes.data for b in buf], dtype=np.uint64)
    (err,) = cu.cuLaunchKernel(fn, grid, 1, 1, block, 1, 1, smem, stream, ptrs.ctypes.data, 0)
    check(err, f"launch {fn}")
    return buf   # keep alive until launch is consumed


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

for T, (batch, q_len) in ((1, (1, 1)), (8, (1, 8))):
    ids, start, st = calib(batch, q_len, 0)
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

    # Pre-build arg buffers once per shape (kept alive for the whole loop); only data changes, not
    # pointers/sizes, across repeats of the same shape -- avoids rebuilding 34 numpy arrays/iteration.
    s2_args = [np.array([a], dtype=np.uint64) for a in
               (p(mw["w2q"]), p(mw["w2s"]), p(mw["g2"]), p(b["inter"]), p(b["cnt"]), p(b["lst"]))]
    s2_args += [np.array([m], dtype=np.int32)]
    s2_args += [np.array([a], dtype=np.uint64) for a in (p(b["y"]), p(b["ss"]), p(mw["nw1"]), p(b["done"]))]
    s2_args += [np.array([maxch], dtype=np.int32), np.array([128], dtype=np.int32)]
    s2_ptrs = np.array([a.ctypes.data for a in s2_args], dtype=np.uint64)

    g1_args = [np.array([a], dtype=np.uint64) for a in
               (p(mw["w13q"]), p(mw["w13s"]), p(mw["g13"]), p(mw["w2q"]), p(mw["w2s"]), p(mw["g2"]), p(x),
                p(b["cnt"]), p(b["lst"]))]
    g1_args += [np.array([m], dtype=np.int32)]
    g1_args += [np.array([a], dtype=np.uint64) for a in (p(b["inter"]), p(b["y"]), p(b["ss"]), p(mw["nw1"]),
                                                          p(b["done"]))]
    g1_args += [np.array([maxch], dtype=np.int32)]
    g1_args += [np.array([a], dtype=np.uint64) for a in (p(ids), p(w), p(start), p(b["pos"]), p(b["out"]))]
    g1_ptrs = np.array([a.ctypes.data for a in g1_args], dtype=np.uint64)

    main_stream = cu.CUstream(torch.cuda.current_stream().cuda_stream)
    err, ev_route = cu.cuEventCreate(0)
    check(err, "event create route")
    err, ev_g1 = cu.cuEventCreate(0)
    check(err, "event create g1")
    err, ev_g2 = cu.cuEventCreate(0)
    check(err, "event create g2")

    def run_green():
        sub._launch_route(mw, inp, b)
        (err,) = cu.cuEventRecord(ev_route, main_stream)
        check(err, "record route")
        (err,) = cu.cuStreamWaitEvent(g1_stream, ev_route, 0)
        check(err, "g1 wait route")
        (err,) = cu.cuStreamWaitEvent(g2_stream, ev_route, 0)
        check(err, "g2 wait route")
        (err,) = cu.cuLaunchKernel(f_s2, sms1, 1, 1, 128, 1, 1, S2_SMEM, g2_stream, s2_ptrs.ctypes.data, 0)
        check(err, "launch s2")
        (err,) = cu.cuLaunchKernel(f_g1, sms0 * 2, 1, 1, 128, 1, 1, G1_SMEM, g1_stream, g1_ptrs.ctypes.data, 0)
        check(err, "launch g1")
        (err,) = cu.cuEventRecord(ev_g1, g1_stream)
        check(err, "record g1")
        (err,) = cu.cuEventRecord(ev_g2, g2_stream)
        check(err, "record g2")
        (err,) = cu.cuStreamWaitEvent(main_stream, ev_g1, 0)
        check(err, "main wait g1")
        (err,) = cu.cuStreamWaitEvent(main_stream, ev_g2, 0)
        check(err, "main wait g2")
        sub._launch_fin(mw, inp, b)
        return b["out"]

    out_g = run_green().clone()
    torch.cuda.synchronize()
    err_val = sub._rel(out_g, out_p)

    # CRITICAL GATE: the judge scores via torch.cuda.graph() capture+replay (tools/h100/bench.py).
    # Can a sequence mixing green-context (cross-CUcontext) raw-driver launches even be captured?
    try:
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            run_green(); run_green()
        torch.cuda.current_stream().wait_stream(s)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            out_cap = run_green()
        g.replay()
        torch.cuda.synchronize()
        cap_err = sub._rel(out_cap, out_p)
        print(f"  GRAPH CAPTURE OK, replay correctness err={cap_err:.2e}", flush=True)
    except Exception as exc:  # noqa: BLE001
        print(f"  GRAPH CAPTURE FAILED: {type(exc).__name__}: {exc}", flush=True)

    def t(fn, n=20):
        fn()
        torch.cuda.synchronize()
        ts = []
        for _ in range(n):
            a, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record(); fn(); e.record()
            torch.cuda.synchronize()
            ts.append(1000 * a.elapsed_time(e))
        return statistics.median(ts)

    us_p = t(run_prod)
    us_g = t(run_green)
    print(f"T{T} m={m} active={st['active']} routes={st['routes']}: correctness err={err_val:.2e} "
          f"(G1 {sms0}SM x2CTA, G2 {sms1}SM x1CTA) | prod {us_p:.1f} us | green {us_g:.1f} us "
          f"({100 * (us_g / us_p - 1):+.1f}%)", flush=True)
