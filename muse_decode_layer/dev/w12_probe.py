"""W12/W13: in-layer paired A/B and per-kernel timeline of thin-unit MoE variants (H100), one process, one state.

    OKC_WS=decode-a-t8 tools/h100/run.sh --lock python muse_decode_layer/dev/w12_probe.py FILE SHAPES VARIANTS [--timeline] [--seeds 7,11] [--n 24]

FILE      candidate with `_sk_setup` wired for the buckets of interest (e.g. dev/w12_t8.py: T1/T8/T16 static)
SHAPES    comma list of d1s d1f d16s d16f v1s v1f ...
VARIANTS  comma list of NAME[=SPEC]; NAME `prod` = production plan of the shape's bucket (no thin-unit kernel). SPEC (default = the file's
          static build) is ':'-separated tokens: a compile flag (-DX=1, no spaces), `plain` (launch the thin-unit kernel without the PDL attribute;
          the successors keep PDL), `src` (compile dev/wgs_skinny.py's current source instead of the file's embedded `_SK_SRC`).
          Example: prod,sk,nold=-DSTATIC=1:-DNOLD=1,plain=-DSTATIC=1:plain
--timeline  one profiled replay per variant (5 sessions, medians): per kernel start/end/gap relative to the first kernel of the replay
"""
import importlib.util
import json
import os
import statistics
import sys
import tempfile

import torch

sys.path.insert(0, "muse_decode_layer")
sys.path.insert(0, "muse_decode_layer/dev")


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


def graph(fn):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        fn(); fn()
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    torch.cuda.synchronize()
    return g


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    opt = {a.split("=")[0]: (a.split("=")[1] if "=" in a else "1") for a in sys.argv[1:] if a.startswith("--")}
    file, shapes, variants = args[0], args[1].split(","), args[2].split(",")
    seeds = [int(s) for s in opt.get("--seeds", "7,11").split(",")]
    nrep = int(opt.get("--n", "24"))
    ref = load("muse_decode_layer/reference.py", "reference")
    sub = load(file, "submission")
    weights = ref.generate_weights(ref.WEIGHTS_SEED)
    state = sub.prepare(weights)
    import cupy as cp
    import numpy as np
    dev = weights["qkv_gate"].device
    flush = torch.ones(64 << 20, dtype=torch.int32, device="cuda")
    fo = torch.empty((), dtype=torch.int64, device="cuda")

    def replay(g):
        torch.sum(flush, 0, out=fo)
        a, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record(); g.replay(); e.record()
        torch.cuda.synchronize()
        return 1000 * a.elapsed_time(e)

    g0 = graph(lambda: flush[:1].add_(0))
    empty = statistics.median(replay(g0) for _ in range(30))
    sk_any = next(iter(state["sk"].values()))

    class Plain(sub._SkRun):         # launch without the programmatic-serialization attribute
        def __call__(self):
            with cp.cuda.ExternalStream(torch.cuda.current_stream().cuda_stream):
                self.fn((self.grid,), (self.threads,), self.args, shared_mem=self.smem)

    srcmod = None
    n_var = [0]

    def make(bucket, spec):
        """-> apply(state) for a variant of `bucket`"""
        if spec == "prod":
            return lambda st: st["cuda_plans"].__setitem__(bucket, {k: v for k, v in st["cuda_plans"][bucket].items() if k != "sk"})
        toks = [t for t in spec.split(":") if t]
        flags = tuple(t for t in toks if t.startswith("-D")) or ("-DSTATIC=1",)
        plain = "plain" in toks
        src = sub._SK_SRC
        if "src" in toks:
            import wgs_skinny
            src = wgs_skinny.source()
        n_var[0] += 1
        key = f"v{n_var[0]}"
        mod = cp.RawModule(code=src, options=("--std=c++17", "-arch=sm_90a") + flags + tuple(sub.SK_FLAGS))
        fn = mod.get_function("wgs_skinny")
        cfg = sub._sk_cfg(flags)
        cls = Plain if plain else sub._SkRun
        runner = cls(fn, cfg, state["sms"], sk_any.wl1, sk_any.wl2, sk_any.g1, sk_any.g2, dev)
        runner.fin_fn = mod.get_function("sk_finalize") if any(f.startswith("-DFLD=") for f in flags) else None
        state["sk"][key] = runner

        def apply(st):
            base = {k: v for k, v in st["cuda_plans"][bucket].items() if k != "sk"}
            st["cuda_plans"][bucket] = dict(base, sk=key)
        return apply

    vs = {}
    for v in variants:
        name, _, spec = v.partition("=")
        vs[name] = spec or ("prod" if name == "prod" else "-DSTATIC=1")
    for shape in shapes:
        b = {"1": 1, "16": 16, "32": 32}[shape[1:-1]]
        tokens = b * (8 if shape[0] == "v" else 1)
        bucket = sub._moe_bucket(tokens)
        applies = {n: make(bucket, s) for n, s in vs.items()}
        res_all = {n: [] for n in vs}
        iso_fn = None
        if "--iso" in opt:      # isolated MoE: route + MoE (+ finalize) on the calibrated routing of the shape, PDL state as in the layer
            ckey = (b, 8 if shape[0] == "v" else 1, shape[-1] == "s")
            calib = state["calib"][ckey]
            ids, start = calib["ids"], calib["start"]
            m = ids.shape[0]
            gen = torch.Generator(device=dev).manual_seed(11)
            xi = torch.randn((m, 4096), device=dev, generator=gen)
            xi = (xi * torch.rsqrt(xi.pow(2).mean(-1, keepdim=True) + 1e-5)).to(torch.bfloat16)
            wi = torch.rand((m, 8), generator=gen, device=dev)
            wi = (wi / wi.sum(-1, keepdim=True)).float().contiguous()

            def iso_fn(xi=xi, wi=wi, ids=ids, start=start):
                sub._PDL_TOKENS_OK = ids.shape[0] <= sub.PDL_MAX_TOKENS
                plan = state["cuda_plans"][bucket]
                return sub._cuda_moe(xi, wi, ids, start, sub._cuda_moe_route(xi, ids, wi, start, plan, state), plan, state)
        for seed in seeds:
            case = dict(batch=b, ctx=80000, layer="sliding" if shape[-1] == "s" else "full", page=1, dist="soft",
                        q_len=8 if shape[0] == "v" else 1, spread="agentic" if b > 1 else "fixed")
            case.update(ref.case_fields({**case, "seed": seed}, weights))
            data = ref.generate_input(**case, seed=seed)
            if "--cal" in opt:     # routing fixed to the H78 calibrated pick of the shape (the judge-like expert set), data seed only varies the activations
                c = state["calib"][(b, 8 if shape[0] == "v" else 1, shape[-1] == "s")]
                gen = torch.Generator(device=dev).manual_seed(11)
                wc = torch.rand((c["ids"].shape[0], 8), generator=gen, device=dev)
                wc = (wc / wc.sum(-1, keepdim=True)).float().contiguous()
                ic = c["ids"]
                if "--perm" in opt:    # same count profile, local expert identities permuted by the seed (the layer's time depends on which experts are hot)
                    pg = torch.Generator().manual_seed(1000 + seed)
                    pv = torch.randperm(32, generator=pg).to(dev, torch.int32)
                    loc_ = ic - c["start"]
                    ok_ = (loc_ >= 0) & (loc_ < 32)
                    ic = torch.where(ok_, c["start"] + pv[loc_.clamp(0, 31).long()], ic).to(ic.dtype).contiguous()
                state["routing"] = lambda *a, wc=wc, ic=ic: (wc, ic)
                data["local_start"] = c["start"]
            _, _, tid = sub.kernel_fn(data, state)
            loc = tid.long() - int(data["local_start"])
            cnts = torch.bincount(loc[(loc >= 0) & (loc < 32)], minlength=32)
            print(f"  routing seed {seed}: local routes {int(cnts.sum())} active {int((cnts > 0).sum())} per-expert {sorted(cnts[cnts > 0].tolist(), reverse=True)}", flush=True)
            graphs = {}
            for n, ap in applies.items():
                saved = {k: dict(v) if isinstance(v, dict) else v for k, v in state.items() if k in ("cuda_plans", "attn_mode", "prefetch")}
                ap(state)
                graphs[n] = graph(iso_fn if iso_fn else (lambda: sub.kernel_fn(data, state)))
                state.update(saved)
            times = {n: [] for n in graphs}
            for i in range(nrep):
                for n in (list(graphs) if i % 2 == 0 else list(graphs)[::-1]):
                    times[n].append(replay(graphs[n]) - empty)
            med = {n: statistics.median(t) for n, t in times.items()}
            first = next(iter(med))
            print(f"{shape} seed {seed} local_start {case['local_start']}: " + " ".join(
                f"{n}={m:.1f}" + ("" if n == first else f"({m - med[first]:+.1f})") for n, m in med.items()), flush=True)
            for n in med:
                res_all[n].append(med[n])
            if "--timeline" in opt and seed == seeds[0]:
                for n, g in graphs.items():
                    timeline(g, flush, fo, f"{shape} {n} ({vs[n]})")
            del graphs, data
            torch.cuda.empty_cache()
        first = next(iter(res_all))
        if len(seeds) > 2:
            for n, v in res_all.items():
                if n != first:
                    dl = [a - b for a, b in zip(v, res_all[first])]
                    print(f"  {shape} {n} - {first}: mean {statistics.mean(dl):+.2f} sd {statistics.pstdev(dl):.2f} min {min(dl):+.1f} max {max(dl):+.1f} us over {len(dl)} routings", flush=True)
        print(f"{shape} mean over seeds: " + " ".join(
            f"{n}={statistics.mean(v):.1f}" + ("" if n == first else f"({statistics.mean(v) - statistics.mean(res_all[first]):+.1f})") for n, v in res_all.items()), flush=True)


def timeline(g, flush, fo, label, sessions=5):
    rows = []
    for _ in range(sessions):
        torch.sum(flush, 0, out=fo)
        torch.cuda.synchronize()
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
            g.replay()
            torch.cuda.synchronize()
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
            path = f.name
        prof.export_chrome_trace(path)
        ev = [e for e in json.load(open(path))["traceEvents"] if e.get("cat") == "kernel"]
        os.unlink(path)
        ev.sort(key=lambda e: (e["ts"], e["ts"] + e["dur"]))
        t0 = ev[0]["ts"]
        rows.append([(e["name"], e["ts"] - t0, e["ts"] + e["dur"] - t0, e["args"].get("stream")) for e in ev])
    n = min(len(r) for r in rows)
    if len({len(r) for r in rows}) > 1:
        print("  (kernel counts differ over sessions:", sorted({len(r) for r in rows}), ")")
    print(f"== timeline {label}: {n} kernels (medians over {sessions} replays; start/end us from the first kernel; gap = start - latest end of earlier kernels)")
    prev_end = 0.0
    for i in range(n):
        name = rows[0][i][0]
        st = statistics.median(r[i][1] for r in rows)
        en = statistics.median(r[i][2] for r in rows)
        print(f"  {i:2d} {st:8.2f} {en:8.2f} dur {en - st:7.2f} gap {st - prev_end:+7.2f} s{rows[0][i][3]} {name[:90]}")
        prev_end = max(prev_end, en)


if __name__ == "__main__":
    main()
