"""H53: family W (wgmma grouped GEMM, dev/wg_kernel.py) versus production on the bs256/seed777 and
bs128/seed777 cohorts. For every compiled variant: G1 bit-exactness vs production G1, then paired
cold-L2 timing of G1 and G2 against the production launches; for the best variant a class-mask time
breakdown and the full path (route, permute, gw1, gw2, finalize) through the official checker."""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROBLEM = HERE.parent
ROOT = PROBLEM.parent
sys.path.insert(0, str(PROBLEM))
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "tools" / "h100"))
BASE = HERE / "versions/submission_h40_static.py"
CONTROL_G1 = ("b", 2, 1, 4)
CONTROL_G2 = ("b", 2, 1, 4)
REPS = 16


def main() -> None:
    import torch
    import reference
    from h31_conditional_fused_finalize import _load
    from h34_item_n_specialization import production_counts
    from probe import Probe
    import wg_kernel

    sub = _load(BASE, "h53_prod")
    with Probe("H53", __file__) as probe:
        weights = reference.generate_weights(reference.WEIGHTS_SEED)
        state = sub.prepare(weights)
        probe.check("production_fast_path", bool(state.get("mine") and state.get("merged")))
        with probe.phase("compiling"):
            wg = wg_kernel.WgKernels(sub)
        variants = list(wg.variants)
        for v in variants:
            nwg, nmax, xs, ws = wg.variants[v][:4]
            for m in (1, 2):
                name = f"gw{m}_{v}"
                res = probe.resources(name, wg.fn[name], threads=128 * nwg, dynamic_shared=wg_kernel.smem_bytes(nmax, nwg, xs, ws))
                print(f"OKC| {name}: regs {res['registers']} local {res['local_bytes']} occ {wg.occ[name]}", flush=True)
                probe.check(f"{name}_launchable", wg.occ[name] > 0, observed=res)
        pos = torch.as_tensor(wg_kernel.perm_pos(), device="cuda")

        def unpermute(t):
            return t.view(*t.shape[:-1], 64, 64)[..., pos].reshape(t.shape)

        summary = {}
        for bs in (256, 128):
            data = reference.generate_input(bs, "ep8", seed=777)
            ce = production_counts(data)["expert_counts"]
            inp = sub._prep_inputs(data)
            cb = sub._alloc(bs, "cuda")
            wb = sub._alloc(bs, "cuda")
            xp = torch.empty_like(inp[0])
            ids = data["topk_ids"].flatten()
            local = ids - data["config"]["local_start"]
            valid = ((local >= 0) & (local < 32)).nonzero(as_tuple=True)[0]
            sub._launch_route(state, inp, cb)
            sub._launch_gemm(state, 1, CONTROL_G1, inp, cb)
            sub._launch_gemm(state, 2, CONTROL_G2, inp, cb)
            torch.cuda.synchronize()
            ref1 = cb["inter"][valid].float()
            print(f"OKC| bs{bs} routes {int(valid.numel())} ce {ce}", flush=True)

            def ctrl_g1():
                sub._launch_route(state, inp, cb)
                sub._launch_gemm(state, 1, CONTROL_G1, inp, cb)

            def ctrl_g2():
                sub._launch_gemm(state, 2, CONTROL_G2, inp, cb)

            for v in variants:
                def cand_g1(v=v):
                    sub._launch_route(state, inp, wb)
                    wg.permute(inp[0], xp)
                    wg.gemm(1, state, xp, wb, bs, variant=v)

                def cand_g2(v=v):
                    wg.gemm(2, state, wb["inter"], wb, bs, variant=v)

                with probe.phase("checking"):
                    cand_g1()
                    torch.cuda.synchronize()
                    got1 = unpermute(wb["inter"])[valid].float()
                    rel = ((got1 - ref1).norm() / ref1.norm()).item()
                    probe.check(f"g1_exact_{v}_bs{bs}", rel < 2e-3, observed=rel)
                t1 = probe.paired(f"g1_{v}_bs{bs}", cand_g1, ctrl_g1, reps=REPS)
                t2 = probe.paired(f"g2_{v}_bs{bs}", cand_g2, ctrl_g2, reps=REPS)
                summary[(v, bs)] = (t1["candidate_us"], t2["candidate_us"], t1["control_us"], t2["control_us"])
                print(f"OKC| bs{bs} {v:14s} G1 {t1['candidate_us']:7.1f} (prod {t1['control_us']:6.1f})  "
                      f"G2 {t2['candidate_us']:7.1f} (prod {t2['control_us']:6.1f})  rel {rel:.1e}", flush=True)

            best = min(variants, key=lambda v: summary[(v, bs)][0] + summary[(v, bs)][1])
            # class breakdown for the best variant (G1 only; each mask runs just that token class)
            def cls_of(c):
                return 0 if c <= 16 else 1 if c <= 32 else 2 if c <= 64 else 3
            for mask, label in ((1, "N16"), (2, "N32"), (4, "N64"), (8, "N128")):
                def cand_mask(mask=mask, v=best):
                    wg.gemm(1, state, xp, wb, bs, variant=v, clsmask=mask)
                tm = probe.paired(f"g1_{best}_bs{bs}_mask{mask}", cand_mask, ctrl_g1, reps=8)
                nexp = sum(1 for c in ce if c > 0 and (1 << cls_of(c)) == mask)
                print(f"OKC| bs{bs} {best} class {label}: {tm['candidate_us']:7.1f} us for {nexp} experts", flush=True)
            # full path through the checker with the best variant
            def cand_full(v=best):
                sub._launch_route(state, inp, wb)
                wg.permute(inp[0], xp)
                wg.gemm(1, state, xp, wb, bs, variant=v)
                wg.gemm(2, state, wb["inter"], wb, bs, variant=v)
                sub._launch_fin(state, inp, wb)

            def ctrl_full():
                sub._run_mine(data, state)

            with probe.phase("checking"):
                cand_full()
                torch.cuda.synchronize()
                ok, msg = reference.check_implementation(data, wb["out"], weights)
                probe.check(f"full_w_path_bs{bs}", ok, observed=msg)
            tf = probe.paired(f"full_{best}_bs{bs}", cand_full, ctrl_full, reps=REPS)
            print(f"OKC| bs{bs} full path {best}: W {tf['candidate_us']:.1f} us vs production merged {tf['control_us']:.1f} us "
                  f"speedup {tf['speedup']:.3f}  checker {ok} {msg}", flush=True)
            summary[("full", bs)] = (best, tf["candidate_us"], tf["control_us"])
        probe.result["work"] = {f"{k[0]}_bs{k[1]}": v for k, v in summary.items()}
        probe.save()
        probe.conclude("diagnostic_complete", "family W variants vs production; see OKC| lines")


if __name__ == "__main__":
    main()
