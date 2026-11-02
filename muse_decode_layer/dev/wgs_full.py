"""W04: the WGS structure for both GEMMs and the complete MoE path (route -> G1 -> G2 -> finalize) against production.

G1 and G2 are two launches of the same kernel source (dev/wgs_g1s.py, MODE 1 / MODE 2, stk0 scheduling, optional SC6
scales): the x rows are gathered and K-permuted inside each kernel (G1 from the token rows, G2 from G1's intermediate by route
slot), G2's epilogue writes z = y * gs * (1 + w) and the per-route sum of squares exactly like production's GEMM2, and the
production route and finalize kernels bracket them. Compared with production's own plan for the bucket (T=256: split G1/G2
kernels with PDL; T=128: merged GEMM1+GEMM2 kernel), cold L2, graph replay, paired alternating order.

    OKC_WS=decode-wgs-w04 tools/h100/run.sh --lock python muse_decode_layer/dev/wgs_full.py [--cases cal256,cal128] [--nosc6]
"""
import statistics
import sys

try:
    import numpy as np
    import torch
except ImportError:
    np = torch = None

sys.path.insert(0, "muse_decode_layer/dev")
import wgs_common as C  # noqa: E402
import wgs_g1s as S  # noqa: E402

SMEM = S.SMEM


class Stage:
    """One launch of the kernel for one GEMM (mode 1 or 2) with its own workspaces."""

    def __init__(self, cp, mod, mode, grid, wl, gsc, dev):
        self.cp, self.mode, self.grid, self.wl, self.gsc = cp, mode, grid, wl, gsc
        self.k = mod.get_function("wgs_g1s")
        self.k.max_dynamic_shared_size_bytes = SMEM
        self.ws = torch.zeros(1024, dtype=torch.int32, device=dev)
        self.fix = torch.zeros((S.GMAX + 2) * 4 * 4096, dtype=torch.float32, device=dev)

    def bind(self, x, b, m, nw1):
        p = lambda t: np.uint64(t.data_ptr())  # noqa: E731
        dev = x.device
        self.xa = torch.zeros((m * 8 + 8 * 64 + 64, 4096), dtype=torch.bfloat16, device=dev)
        src = x if self.mode == 1 else b["inter"]
        self.args = (p(self.wl), p(self.gsc), p(self.xa), p(b["cnt"]), p(b["lst"]), p(src), np.int32(m), p(b["inter"]),
                     p(self.ws), p(self.ws[64:]), p(self.ws[256:]), p(self.fix), np.uint64(0), p(b["y"]), p(b["ss"]), p(nw1))

    def __call__(self):
        with self.cp.cuda.ExternalStream(torch.cuda.current_stream().cuda_stream):
            self.k((self.grid,), (640,), self.args, shared_mem=SMEM)


def units_split(jobs_units, G, smax=4):
    """per-CTA unit counts of the stk0 schedule: whole units W each, plus the tail shares (analytic)."""
    W, R = divmod(jobs_units, G)
    S_ = min(smax, G // R) if R else 1
    return W, R, S_


def main():
    import cupy as cp
    ctx = C.setup()
    sub, mw, dev, sms, state = ctx["sub"], ctx["mw"], ctx["dev"], ctx["sms"], ctx["state"]
    use_sc6 = (not "--nosc6" in sys.argv) and C.sc6_ok(mw["w13s"]) and C.sc6_ok(mw["w2s"])
    print(f"SC6 range check w13s/w2s: {use_sc6}", flush=True)
    base = ["--std=c++17", "-arch=sm_90a", "-DSNAKE=0", f"-DSC6={int(use_sc6)}"]
    src = S.source(4)
    g2split = int(sys.argv[sys.argv.index("--g2split") + 1]) if "--g2split" in sys.argv else 2     # tail experiment: 0 = static units
    g2smax = int(sys.argv[sys.argv.index("--g2smax") + 1]) if "--g2smax" in sys.argv else 4
    mods = {1: cp.RawModule(code=src, options=tuple(base + ["-DSPLIT=2", "-DMODE=1"])),
            2: cp.RawModule(code=src, options=tuple(base + [f"-DSPLIT={g2split}", f"-DSMAXS={g2smax}", "-DMODE=2"]))}
    wl1 = C.repack_wgs(mw["w13q"], mw["w13s"], sc6=use_sc6)
    wl2 = C.repack_wgs(mw["w2q"], mw["w2s"], sc6=use_sc6)
    torch.cuda.synchronize()
    g1 = Stage(cp, mods[1], 1, sms, wl1, mw["g13"], dev)
    g2 = Stage(cp, mods[2], 2, sms, wl2, mw["g2"], dev)
    timer = C.Timer(dev)
    cases = [(f"cal{T}", T, *ctx["calib"][T]) for T in (256, 128) if T in ctx["calib"]]
    syn = C.synthetic(dev)
    cases += [("hot", 256, *syn["hot"]), ("cold", 256, *syn["cold"])]
    for key in ("256f", "128f"):
        if key in ctx["calib"]:
            cases.append((f"cal{key}", int(key[:-1]), *ctx["calib"][key]))
    sel = sys.argv[sys.argv.index("--cases") + 1].split(",") if "--cases" in sys.argv else None
    for name, T, ids, start in cases:
        if sel and name not in sel:
            continue
        m = ids.shape[0]
        x = C.make_x(m, dev)
        gen = torch.Generator(device=dev).manual_seed(5)
        w = torch.rand((m, 8), generator=gen, device=dev)
        w = (w / w.sum(-1, keepdim=True)).float().contiguous()
        bucket = 256 if T >= 256 else 128
        plan = sub.HARD["mw_plans"][bucket]
        spec1 = plan["g1"] if "g1" in plan else ("b",) + tuple(plan["m"][1:])
        spec2 = plan["g2"] if "g2" in plan else ("b",) + tuple(plan["m"][1:])
        inp = (x, ids, w, start)
        # production complete path: its own route, plan and finalize
        pb = {}

        def prod_full():
            bufs = sub._cuda_moe_route(x, ids, w, start, plan, state)
            pb["out"] = sub._cuda_moe(x, w, ids, start, bufs, plan, state)
            pb["bufs"] = bufs

        # ours: production route/finalize around two WGS launches
        b = sub._alloc(m, dev, 0)
        g1.bind(x, b, m, mw["nw1"])
        g2.bind(x, b, m, mw["nw1"])

        def mine_full():
            mw["pdl"] = False
            sub._launch_route(mw, inp, b)
            g1()
            g2()
            sub._launch_fin(mw, inp, b)

        # G1/G2 alone (production split kernels for the same bucket)
        def prod_g1():
            mw["pdl"] = False
            sub._launch_gemm(mw, 1, spec1, inp, b)

        def prod_g2():
            mw["pdl"] = False
            sub._launch_gemm(mw, 2, spec2, inp, b)

        mw["pdl"] = False
        prod_full()
        torch.cuda.synchronize()
        out_p = pb["out"].clone()
        mine_full()
        torch.cuda.synchronize()
        out_m = b["out"].clone()
        err = float((out_p.float() - out_m.float()).norm() / out_p.float().norm().clamp(min=1e-12))
        mism = int((out_p.view(torch.int16) != out_m.view(torch.int16)).sum())
        # standalone G1 / G2 checks and timing, with the intermediate filled by production
        sub._launch_route(mw, inp, b)
        prod_g1()
        torch.cuda.synchronize()
        inter_p = b["inter"].clone()
        e1 = C.compare_inter(inter_p, b["inter"], b["cnt"], b["lst"], m)
        g1()
        torch.cuda.synchronize()
        e1 = C.compare_inter(b["inter"], inter_p, b["cnt"], b["lst"], m)
        b["inter"].copy_(inter_p)
        prod_g2()
        torch.cuda.synchronize()
        y_p = b["y"].clone()
        b["y"].zero_()
        g2()
        torch.cuda.synchronize()
        rows = []
        cn = b["cnt"].cpu().tolist()
        ls = b["lst"].view(32, m).cpu()
        for e in range(32):
            rows += ls[e, :cn[e]].tolist()
        idx = torch.tensor(rows, device=dev, dtype=torch.long)
        e2 = float((b["y"][idx] - y_p[idx]).norm() / y_p[idx].norm().clamp(min=1e-12))

        def route_only():
            sub._launch_route(mw, inp, b)

        res = timer.paired({"prod_full": prod_full, "mine_full": mine_full, "prod_g1": prod_g1, "g1": g1, "prod_g2": prod_g2,
                            "g2": g2}, reps=21)
        med = {k: statistics.median(v) for k, v in res.items()}
        r_full = statistics.median(a / c for a, c in zip(res["mine_full"], res["prod_full"]))
        r1 = statistics.median(a / c for a, c in zip(res["g1"], res["prod_g1"]))
        r2 = statistics.median(a / c for a, c in zip(res["g2"], res["prod_g2"]))
        J = sum((c + 63) // 64 for c in cn)
        w1_, r1_, s1_ = units_split(J * 32, sms)
        w2_, r2_, s2_ = units_split(J * 16, sms)
        print(f"{name} T{T} routes {sum(cn)} active {sum(1 for c in cn if c)} jobs {J} | FULL prod {med['prod_full']:.1f} mine {med['mine_full']:.1f} "
              f"x{r_full:.3f} (err {err:.1e}, {mism} of {out_p.numel()} bf16 differ) | G1 prod {med['prod_g1']:.1f} mine {med['g1']:.1f} x{r1:.3f} "
              f"(err {e1[0]:.1e}) | G2 prod {med['prod_g2']:.1f} mine {med['g2']:.1f} x{r2:.3f} (err {e2:.1e}) | units/CTA G1 {w1_}+tail {r1_}x{s1_} "
              f"G2 {w2_}+tail {r2_}x{s2_}", flush=True)


if __name__ == "__main__":
    main()
