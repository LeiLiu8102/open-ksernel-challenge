"""W07 gate 3: wire the thin-unit MoE kernel (`_SK_SRC`, from wgs_skinny.py) into a candidate file (default: dev/h148_skinny_base.py = S07 + block).

    python3 muse_decode_layer/dev/w07_wire.py OUT.py --buckets 1:static,8:pf [--flags "-DNSLOT=4"] [--bench]

A bucket may name its build: static (W07 schedule), dyn (dynamic unit queue, x loaded at job changes), pf (dynamic queue + staged x prefetch, W10 default; also the
default when no name is given), dynfin / pffin / staticfin (the same with the finalize folded into the kernel, W11). Extra --flags apply to every build.

Per bucket (T = 1/8/16/32; calibrated shape key (T, 1, True) except T=8 -> (1, 8, True)): compile once, repack the banks (lossless, +0.9 GB),
gate rel err < 2e-3 vs the production plan on the bucket's calibrated routing, then `plan["sk"] = bucket`; any failure keeps production.
The route kernel of the default build is used (the thin-unit kernel only needs cnt/lst), `mw["pdl"] = False`, finalize = production's.
"""
import argparse
import os

HERE = os.path.dirname(os.path.abspath(__file__))

SETUP = '''

SK_ON = True
SK_PDL = @PDL@      # programmatic stream serialization for the thin-unit kernel and its finalize (the production chain at T <= 8)
SK_BUCKETS = (@BUCKETS@)   # (bucket, calibrated shape key, build flags) that ship on the thin-unit kernel
SK_FLAGS = (@FLAGS@)


def _sk_setup(state, weights, t0):
    """Compile the thin-unit persistent kernel (W07), repack the expert banks (lossless), and switch a bucket to it only after it
    matches the production plan on that bucket's calibrated routing (rel err < 2e-3). Any failure leaves production untouched."""
    if not SK_ON or "mw" not in state or cp is None:
        return
    try:
        mw = state["mw"]
        dev = weights["qkv_gate"].device
        fns = {}
        wl1 = _sk_repack(mw["w13q"], mw["w13s"])
        wl2 = _sk_repack(mw["w2q"], mw["w2s"])
        torch.cuda.synchronize()
        state["sk"] = {}
        for bucket, ckey, bflags in SK_BUCKETS:
            if bflags not in fns:
                fl = tuple(bflags) + tuple(SK_FLAGS)
                mod = cp.RawModule(code=_SK_SRC, options=("--std=c++17", "-arch=sm_90a") + fl)
                fns[bflags] = (mod.get_function("wgs_skinny"), _sk_cfg(fl), mod.get_function("sk_finalize") if any(f.startswith("-DFLD=") for f in fl) else None)
            fn, cfg, fin_fn = fns[bflags]
            plan = state.get("cuda_plans", {}).get(bucket)
            calib = (state.get("calib") or {}).get(ckey)
            if plan is None or calib is None:
                continue
            runner = _SkRun(fn, cfg, state["sms"], wl1, wl2, mw["g13"], mw["g2"], dev)
            runner.fin_fn = fin_fn
            ids, start = calib["ids"], calib["start"]
            m = ids.shape[0]
            gen = torch.Generator(device=dev).manual_seed(11)
            x = torch.randn((m, D_EXPERT), device=dev, generator=gen)
            x = (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-5)).to(torch.bfloat16)
            w = torch.rand((m, TOP_K), generator=gen, device=dev)
            w = (w / w.sum(-1, keepdim=True)).float().contiguous()
            ref = _cuda_moe(x, w, ids, start, _cuda_moe_route(x, ids, w, start, plan, state), plan, state).float().clone()
            plan_w = dict(plan, sk=bucket)
            state["sk"][bucket] = runner
            out = _cuda_moe(x, w, ids, start, _cuda_moe_route(x, ids, w, start, plan_w, state), plan_w, state).float()
            torch.cuda.synchronize()
            err = float((out - ref).norm() / ref.norm().clamp(min=1e-12))
            _log(f"SK thin-unit bucket {bucket}: setup {time.time() - t0:.0f}s total, rel err vs production {err:.2e}")
            if err < 2e-3:
                for b, p in list(state["cuda_plans"].items()):
                    if p is plan:
                        state["cuda_plans"][b] = plan_w
            else:
                state["sk"].pop(bucket, None)
    except Exception as exc:  # noqa: BLE001
        state.pop("sk", None)
        for b, p in list(state.get("cuda_plans", {}).items()):
            if isinstance(p, dict) and p.get("sk"):
                state["cuda_plans"][b] = {k: v for k, v in p.items() if k != "sk"}
        _log(f"SK thin-unit MoE disabled: {type(exc).__name__}: {str(exc)[:200]}")


'''

CHAIN = '''SK_CHAIN = @CHAIN@     # H200/H100 table of the in-layer MoE tail (W13), printed from prepare
SK_CHAIN_BUILDS = {"A": ("-DSTATIC=1",), "E": ("-DSTATIC=1", "-DFIN=1"), "B": ("-DXPF=0",), "F": ("-DXPF=0", "-DFIN=1"), "C": ()}
SK_CHAIN_CASES = (("c1", 1, (1, 1, True)), ("c1f", 1, (1, 1, False)), ("c8", 8, (1, 8, True)), ("c8f", 8, (1, 8, False)),
                  ("c16", 16, (16, 1, True)), ("c16f", 16, (16, 1, False)))


def _sk_chain_bench(state, weights, t0):
    """In-layer proxy of the MoE tail on the calibrated routing: pooler GEMV -> pre-expert norm -> route -> MoE (production plan vs thin-unit builds, finalize
    included or folded) -> unpooler GEMV + ffn boundary, PDL as in the layer, cold L2 (read flush), paired median of 21, net of an empty graph."""
    global _PDL_TOKENS_OK
    if not SK_CHAIN or "sk" not in state or cp is None:
        return
    import statistics
    dev = weights["qkv_gate"].device
    mw = state["mw"]
    sk_any = next(iter(state["sk"].values()))
    runners = {}
    for name, fl in SK_CHAIN_BUILDS.items():
        fl = tuple(fl) + tuple(SK_FLAGS)
        mod = cp.RawModule(code=_SK_SRC, options=("--std=c++17", "-arch=sm_90a") + fl)
        r = _SkRun(mod.get_function("wgs_skinny"), _sk_cfg(fl), state["sms"], sk_any.wl1, sk_any.wl2, sk_any.g1, sk_any.g2, dev)
        r.fin_fn = mod.get_function("sk_finalize") if any(f.startswith("-DFLD=") for f in fl) else None
        state["sk"]["chain_" + name] = r
        runners[name] = "chain_" + name
    _log(f"SK chain compiled {time.time() - t0:.0f}s")
    flush = torch.empty(128 << 20, dtype=torch.int32, device=dev)
    fo = torch.empty((), dtype=torch.int64, device=dev)

    def once(g):
        torch.sum(flush, 0, out=fo)
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        g.replay()
        b.record()
        torch.cuda.synchronize()
        return 1000 * a.elapsed_time(b)

    empty = statistics.median(once(_wgs_graph(lambda: torch.cuda._sleep(0))) for _ in range(15))
    calib = state.get("calib") or {}
    names = ["prod"] + list(runners)
    lines = ["SK-CHAIN us (pooler GEMV -> norm -> route -> MoE -> unpooler -> ffn boundary; cold L2 paired med21; delta vs production in us; A static, E static+fold, B dyn, F dyn+fold, C dyn+xpf)",
             "SK-CHAIN case  T rts act|   prod |" + "|".join(f"   {n}  delta" for n in names[1:]) + "| err A/E/B/F/C"]
    for label, T, key in SK_CHAIN_CASES:
        c = calib.get(key)
        bucket = _moe_bucket(T)
        base = state["cuda_plans"].get(bucket)
        if c is None or base is None:
            continue
        ids, start = c["ids"], c["start"]
        gen = torch.Generator(device=dev).manual_seed(5)
        ffn_in = torch.randn((T, 8192), device=dev, generator=gen)
        ffn_in = (ffn_in * torch.rsqrt(ffn_in.pow(2).mean(-1, keepdim=True) + 1e-5)).to(torch.bfloat16)
        stream = torch.randn((T, 8192), device=dev, generator=gen)
        w = torch.rand((T, TOP_K), generator=gen, device=dev)
        w = (w / w.sum(-1, keepdim=True)).float().contiguous()
        plan0 = {k: v for k, v in base.items() if k != "sk"}
        n_un = UNPOOL_SLICE if T <= SLICED_UNPOOL_MAX_TOKENS else HIDDEN
        outs = {}

        def chain(plan, tag):
            def f():
                global _PDL_TOKENS_OK
                _PDL_TOKENS_OK = T <= PDL_MAX_TOKENS
                ei = _dense(ffn_in, "pooler", D_EXPERT, state)
                al = _cuda_moe_route(ei, ids, w, start, plan, state)
                outs["cnt"] = al["cnt"]
                xn = _pre_expert_norm(ei, state)
                eo = _cuda_moe(xn, w, ids, start, al, plan, state)
                outs[tag] = eo
                fplan = _fuse_plan(state, "unpooler", n_un, T)
                if fplan is not None:
                    _bp_b1_boundary(eo, "unpooler", n_un, state, fplan, stream, 2, False)
                else:
                    _ffn_boundary(stream, _dense(eo, "unpooler", n_un, state), T, state)
            return f

        fns = {"prod": chain(plan0, "prod")}
        for n, key_ in runners.items():
            fns[n] = chain(dict(plan0, sk=key_), n)
        saved = _PDL_TOKENS_OK
        graphs = {n: _wgs_graph(f) for n, f in fns.items()}
        _PDL_TOKENS_OK = saved
        res = {n: [] for n in graphs}
        for rep in range(21):
            for n in (list(graphs) if rep % 2 == 0 else list(graphs)[::-1]):
                res[n].append(once(graphs[n]) - empty)
        med = {n: statistics.median(v) for n, v in res.items()}
        errs = "/".join(f"{_rel(outs[n], outs['prod']):.0e}" for n in names[1:])
        cn = outs["cnt"].cpu().tolist()
        lines.append(f"SK-CHAIN {label:5s} {T:3d} {sum(cn):3d} {sum(1 for x in cn if x):2d}| {med['prod']:6.1f} |"
                     + "|".join(f" {med[n]:6.1f} {med[n] - med['prod']:+5.1f}" for n in names[1:]) + f"| {errs}")
    for ln in lines:
        _log(ln)


'''

SETUP += CHAIN
SETUP += '''def _sk_finalize(runner, mw, inp, b):
    """finalize of the thin-unit kernel: the kernel module's `sk_finalize` (W13, selectable launch_dependents point) or production's finalize_kernel"""
    fin = getattr(runner, "fin_fn", None)
    if fin is None:
        _launch_fin(mw, inp, b)
        return
    x, ids, tw, start = inp
    args = (_p(ids), _p(tw), _p(start), _p(b["y"]), _p(b["ss"]), _p(b["out"]))
    stream = torch.cuda.current_stream().cuda_stream
    if mw["pdl"] and mw["k"].pdl is not None:
        mw["k"].pdl.launch(_fptr(fin), x.shape[0], 256, 0, stream, args)
    else:
        with cp.cuda.ExternalStream(stream):
            fin((x.shape[0],), (256,), args)


'''

KEYS = {1: "(1, 1, True)", 8: "(1, 8, True)", 16: "(16, 1, True)", 32: "(32, 1, True)"}


BUILDS = {"static": ("-DSTATIC=1",), "dyn": ("-DXPF=0",), "pf": (), "dynfin": ("-DXPF=0", "-DFIN=1"), "pffin": ("-DFIN=1",), "staticfin": ("-DSTATIC=1", "-DFIN=1")}


def wire(src, buckets, flags, bench, pdl=True, chain=False):
    """buckets: list of (bucket, build name)."""
    setup = (SETUP.replace("@CHAIN@", str(chain)).replace("@BUCKETS@", "".join(f"({b}, {KEYS[b]}, {BUILDS[n]!r}), " for b, n in buckets))
             .replace("@FLAGS@", "".join(f'"{f}", ' for f in flags)).replace("@PDL@", str(pdl)))
    i = src.index("def _d17_moe_cands(bucket):")
    src = src[:i] + setup.lstrip("\n") + "\n" + src[i:]
    # route: the thin-unit buckets use the default build's route kernel
    old = '''    tokens = x.shape[0]
    if "m" in plan:
        tm = 8 * plan["m"][1]'''
    new = '''    tokens = x.shape[0]
    if plan.get("sk") and plan["sk"] in state.get("sk", {}):
        bufs = _alloc(tokens, x.device)
        _launch_route(state["mw"], (x, topk_ids, topk_weights, local_start), bufs)
        return bufs
    if "m" in plan:
        tm = 8 * plan["m"][1]'''
    assert src.count(old) == 1
    src = src.replace(old, new)
    old = '''    mw = _moe_mw(state, plan)
    mw["pdl"] = ((_pdl_on() and PDL_MOE) or bool(plan.get("pdl"))) and mw["k"].pdl is not None
    inp = (x, topk_ids, topk_weights, local_start)
'''
    new = '''    if plan.get("sk") and plan["sk"] in state.get("sk", {}):
        mw = state["mw"]
        mw["pdl"] = False
        runner = state["sk"][plan["sk"]]
        pdl = ((_pdl_on() and PDL_MOE) or bool(plan.get("pdl"))) and mw["k"].pdl is not None and SK_PDL
        runner.pdl = mw["k"].pdl if pdl else None
        mw["pdl"] = pdl
        runner.bind(x, bufs, x.shape[0], mw["nw1"], topk_weights)
        runner()
        if not runner.fin:
            _sk_finalize(runner, mw, (x, topk_ids, topk_weights, local_start), bufs)
        return bufs["out"]
    mw = _moe_mw(state, plan)
    mw["pdl"] = ((_pdl_on() and PDL_MOE) or bool(plan.get("pdl"))) and mw["k"].pdl is not None
    inp = (x, topk_ids, topk_weights, local_start)
'''
    assert src.count(old) == 1
    src = src.replace(old, new)
    old = "    _wgs_setup(state, weights, t0)\n    _log(f\"use qk="
    assert src.count(old) == 1
    src = src.replace(old, "    _wgs_setup(state, weights, t0)\n    _sk_setup(state, weights, t0)\n    _log(f\"use qk=")
    if not bench:
        src = src.replace("BENCH_SK = True ", "BENCH_SK = False", 1)
        assert "BENCH_SK = False" in src
    if chain:
        old = "    _sk_setup(state, weights, t0)\n    _log(f\"use qk="
        assert src.count(old) == 1
        src = src.replace(old, "    _sk_setup(state, weights, t0)\n    _sk_chain_bench(state, weights, t0)\n    _log(f\"use qk=")
    return src


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--base", default=os.path.join(HERE, "h148_skinny_base.py"))
    ap.add_argument("--buckets", default="1,8")
    ap.add_argument("--flags", default="")
    ap.add_argument("--bench", action="store_true")
    ap.add_argument("--nopdl", action="store_true")
    ap.add_argument("--chain", action="store_true", help="print the in-layer MoE tail table (SK-CHAIN) from prepare")
    a = ap.parse_args()
    bl = [(int(b.split(":")[0]), b.split(":")[1] if ":" in b else "pf") for b in a.buckets.split(",") if b]
    out = wire(open(a.base).read(), bl, a.flags.split(), a.bench, not a.nopdl, a.chain)
    open(a.out, "w").write(out)
    print("wrote", a.out, len(out))
