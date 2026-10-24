"""H100 dev probe: read-bandwidth floor and per-GEMM variant timing on judge-generated inputs.

Run: tools/h100/run.sh "PYTHONPATH=~/lei_pylib flock /tmp/okc_gpu.lock python muse_moe_w4a16/dev/h04.py [what]"
Timing follows bench.py: CUDA-graph replay, L2 flushed by reading a 4x-L2 buffer before each replay,
replay overhead (2*one - two tiny-kernel graphs) subtracted, median of reps.
"""
import importlib.util
import os
import statistics
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import reference  # noqa: E402

spec = importlib.util.spec_from_file_location("sub", os.environ.get("SUB", os.path.join(os.path.dirname(HERE), "submission.py")))
sub = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sub)
sub.TUNE = False

WHAT = sys.argv[1] if len(sys.argv) > 1 else "all"
SEEDS = [int(s) for s in os.environ.get("SEEDS", "101,202,303").split(",")]


class Timer:
    def __init__(self, reps=30):
        self.reps = reps
        self.flush = torch.ones((200 << 20) // 4, dtype=torch.int32, device="cuda")
        self.flush_out = torch.empty((), dtype=torch.int64, device="cuda")
        tiny = torch.zeros(1, device="cuda")
        one = self.graph(lambda: tiny.add_(1))
        two = self.graph(lambda: (tiny.add_(1), tiny.add_(1)))
        self.overhead = 2 * statistics.median(self.replays(one, 50)) - statistics.median(self.replays(two, 50))

    def graph(self, fn):
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            fn()
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            fn()
        torch.cuda.synchronize()
        return g

    def replays(self, g, reps):
        ev = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(reps)]
        for a, b in ev:
            torch.sum(self.flush, 0, out=self.flush_out)
            a.record()
            g.replay()
            b.record()
        torch.cuda.synchronize()
        return [1000 * a.elapsed_time(b) for a, b in ev]

    def time(self, fn):
        g = self.graph(fn)
        t = statistics.median(self.replays(g, self.reps)) - self.overhead
        del g
        return t


READ_SRC = r"""
struct alignas(16) U4 { unsigned x, y, z, w; };
extern "C" __global__ void readbw(const U4* __restrict__ p, long long n16, unsigned* out) {
  unsigned acc = 0;
  long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  const long long stride = (long long)gridDim.x * blockDim.x;
  for (; i + 3 * stride < n16; i += 4 * stride) {
    U4 v[4];
#pragma unroll
    for (int u = 0; u < 4; ++u)
      asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
                   : "=r"(v[u].x), "=r"(v[u].y), "=r"(v[u].z), "=r"(v[u].w) : "l"(p + i + u * stride));
#pragma unroll
    for (int u = 0; u < 4; ++u) acc ^= v[u].x ^ v[u].y ^ v[u].z ^ v[u].w;
  }
  for (; i < n16; i += stride) { U4 v = p[i]; acc ^= v.x ^ v.y ^ v.z ^ v.w; }
  if (acc == 0x9e3779b9u) out[0] = acc;
}
"""


def floor_probe(state, timer):
    import cupy as cp
    fn = cp.RawModule(code=READ_SRC, options=("--std=c++17",)).get_function("readbw")
    out = torch.zeros(1, dtype=torch.int32, device="cuda")
    w = state["w13q"]
    per_expert = w[0].numel() * 4
    print("floor: contiguous read of packed GEMM1 codes (16 MB per expert), best over grids", flush=True)
    for n_exp in (1, 2, 3, 6, 9, 12, 18, 24):
        nbytes = n_exp * per_expert
        best = None
        for bps in (4, 8, 16):
            grid = state["sms"] * bps

            def run():
                with cp.cuda.ExternalStream(torch.cuda.current_stream().cuda_stream):
                    fn((grid,), (256,), (np.uint64(w.data_ptr()), np.int64(nbytes // 16), np.uint64(out.data_ptr())))
            t = timer.time(run)
            best = t if best is None else min(best, t)
        print(f"  {nbytes / 1e6:7.1f} MB: {best:7.2f} us  {nbytes / best / 1e6:5.2f} TB/s", flush=True)


def gemm_sweep(state, timer, bss, cands_by_bs):
    dev = "cuda"
    for bs in bss:
        runs = []
        for seed in SEEDS:
            data = reference.generate_input(bs, "ep8", seed=seed)
            inp = sub._prep_inputs(data)
            bufs = sub._alloc(bs, dev)
            sub._launch_route(state, inp, bufs)
            sub._launch_gemm(state, 1, ("b", 1, 1, 4), inp, bufs)
            ids = data["topk_ids"].long()
            loc = ids[(ids >= 0) & (ids < 32)]
            cntv = torch.bincount(loc, minlength=32)
            runs.append((inp, bufs, int((cntv > 0).sum()), int(cntv.max()), int(loc.numel())))
        torch.cuda.synchronize()
        act = sum(r[2] for r in runs) / len(runs)
        print(f"bs{bs}: active experts {[r[2] for r in runs]} max/expert {[r[3] for r in runs]} routes {[r[4] for r in runs]}",
              flush=True)
        for mode, mb in ((1, 18.87), (2, 9.44)):
            res = []
            for spec in cands_by_bs[bs]:
                occ = state["k"].occupancy(sub._kname(mode, spec), sub._smem_bytes(spec))
                if 0 < occ < spec[-1]:
                    continue
                ts = [timer.time(lambda: sub._launch_gemm(state, mode, spec, inp, bufs)) for inp, bufs, *_ in runs]
                t = sum(ts) / len(ts)
                res.append((t, spec))
            res.sort()
            print(f"  g{mode}: " + "  ".join(f"{''.join(str(v) for v in sp)}={t:.1f}({act * mb / t:.2f})" for t, sp in res[:10]),
                  flush=True)
        r = sum(timer.time(lambda: sub._launch_route(state, inp, bufs)) for inp, bufs, *_ in runs) / len(runs)
        f = sum(timer.time(lambda: sub._launch_fin(state, inp, bufs)) for inp, bufs, *_ in runs) / len(runs)
        print(f"  route {r:.2f} us  finalize {f:.2f} us", flush=True)


def check_specs(state, specs, bss=(1, 4, 16, 33, 257)):
    weights = state["weights"]
    for spec in specs:
        plan = {"g1": spec, "g2": spec}
        errs = []
        ok_all = True
        for bs in bss:
            data = reference.generate_input(bs, "ep8", seed=77 + bs)
            out = sub._run_mine(data, state, plan)
            out = sub._run_mine(data, state, plan)
            ok, msg = reference.check_implementation(data, out, weights)
            ok_all &= ok
            errs.append(msg.split()[3] if ok else "FAIL:" + msg)
        print(f"check {spec}: {'ok' if ok_all else 'FAIL'} {errs}", flush=True)


def merged_probe(state, timer):
    weights = state["weights"]
    mspecs = [("mf", 1, 1, bps, pf) for bps in (3, 4) for pf in (2, 3, 4, 6)] + [("mf", 2, 1, 4, pf) for pf in (2, 4)]
    # correctness (eager), including the test shapes
    for spec in [("mf", 1, 1, 3, 6), ("mf", 2, 1, 4, 4)]:
        res = []
        for bs, dist in ((1, "normal"), (4, "normal"), (16, "normal"), (33, "normal"), (128, "skewed"), (257, "normal")):
            data = reference.generate_input(bs, "ep8", seed=55 + bs, dist=dist)
            sub._run_mine(data, state, {"m": spec})
            out = sub._run_mine(data, state, {"m": spec})
            ok, msg = reference.check_implementation(data, out, weights)
            res.append("ok" if ok else "FAIL " + msg)
        print(f"check {spec}: {res}", flush=True)
    sep = {bs: {"g1": p["g1"], "g2": p["g2"]} for bs, p in sub.DEFAULT_PLANS.items()}
    for bs in [int(v) for v in os.environ.get("BSS", "1,8,16,32,128,256").split(",")]:
        datas = [reference.generate_input(bs, "ep8", seed=s) for s in SEEDS]
        base = sum(timer.time(lambda: sub._run_mine(d, state, sep[bs])) for d in datas) / len(datas)
        res = []
        for spec in mspecs:
            try:
                t = sum(timer.time(lambda: sub._run_mine(d, state, {"m": spec})) for d in datas) / len(datas)
            except Exception as exc:  # noqa: BLE001
                print(f"  {spec}: {exc}", flush=True)
                continue
            res.append((t, spec))
        res.sort()
        print(f"bs{bs}: separate {base:.1f} us | merged " + "  ".join(f"{''.join(str(v) for v in sp)}={t:.1f}" for t, sp in res[:8]),
              flush=True)


def main():
    t0 = time.time()
    weights = reference.generate_weights(reference.WEIGHTS_SEED)
    state = sub.prepare(weights)
    state["pdl"] = False
    timer = Timer()
    print(f"setup {time.time() - t0:.1f}s, replay overhead {timer.overhead:.2f} us", flush=True)
    if WHAT in ("all", "regs"):
        for name, f in state["k"].fn.items():
            if name.startswith("g"):
                print(f"{name}: regs {f.num_regs} local {f.local_size_bytes}", flush=True)
    if WHAT in ("all", "floor"):
        floor_probe(state, timer)
    c_specs = [("c", nt, ks, bps) for nt in (1, 2) for ks in (1, 2, 4) for bps in (2, 3, 4)]
    if WHAT in ("all", "check"):
        check_specs(state, [("c", nt, ks, 4) for nt in (1, 2) for ks in (1, 2, 4)])
    if WHAT in ("all", "small"):
        cands = {bs: c_specs + [("b", 1, 1, 4), ("b", 1, 1, 2), ("b", 2, 1, 4), ("a", 1, 1, 0, 4)] for bs in (1, 8, 16, 32)}
        gemm_sweep(state, timer, (1, 8, 16, 32), cands)
    if WHAT in ("all", "large"):
        big = [("b", nt, r, bps) for nt, r in sub.B_SPECS for bps in (2, 3, 4)] + \
              [("c", nt, ks, bps) for nt in (1, 2) for ks in (1, 2) for bps in (2, 4)]
        gemm_sweep(state, timer, (128, 256), {128: big, 256: big})
    if WHAT == "diag":
        for bs in (1, 16):
            data = reference.generate_input(bs, "ep8", seed=101)
            plan = sub.DEFAULT_PLANS[bs]
            inp = sub._prep_inputs(data)
            b = sub._alloc(bs, "cuda")
            sub._launch_route(state, inp, b); sub._launch_gemm(state, 1, plan["g1"], inp, b); torch.cuda.synchronize()
            t_r = timer.time(lambda: sub._launch_route(state, inp, b))
            t_1 = timer.time(lambda: sub._launch_gemm(state, 1, plan["g1"], inp, b))
            t_2 = timer.time(lambda: sub._launch_gemm(state, 2, plan["g2"], inp, b))
            t_f = timer.time(lambda: sub._launch_fin(state, inp, b))
            def four():
                sub._launch_route(state, inp, b); sub._launch_gemm(state, 1, plan["g1"], inp, b)
                sub._launch_gemm(state, 2, plan["g2"], inp, b); sub._launch_fin(state, inp, b)
            t_4 = timer.time(four)
            t_run = timer.time(lambda: sub._run_mine(data, state, plan))
            t_kfn = timer.time(lambda: sub.kernel_fn(data, state))
            print(f"bs{bs}: route {t_r:.1f} g1 {t_1:.1f} g2 {t_2:.1f} fin {t_f:.1f} sum {t_r+t_1+t_2+t_f:.1f} | four {t_4:.1f} run_mine {t_run:.1f} kernel_fn {t_kfn:.1f}", flush=True)
    if WHAT in ("all", "merged"):
        merged_probe(state, timer)
    print(f"done {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
