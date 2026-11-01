"""H54: family WT (TMA/mbarrier wgmma grouped GEMM, dev/wg_tma.py) versus production on bs256/bs128 seed 777:
G1 bit-exactness vs production, paired cold-L2 timing of G1/G2/full path, class-mask breakdown, checker on all shapes."""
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
    import wg_tma

    sub = _load(BASE, "h54_prod")
    with Probe("H54", __file__) as probe:
        weights = reference.generate_weights(reference.WEIGHTS_SEED)
        state = sub.prepare(weights)
        probe.check("production_fast_path", bool(state.get("mine") and state.get("merged")))
        with probe.phase("compiling"):
            wt = wg_tma.WtKernels(sub, state)
        variants = list(wt.variants)
        for v in variants:
            for m in (1, 2):
                name = f"gt{m}_{v}"
                res = probe.resources(name, wt.fn[name], threads=256, dynamic_shared=wg_tma.smem_bytes(wt.variants[v][0], wt.variants[v][4]))
                print(f"OKC| {name}: regs {res['registers']} local {res['local_bytes']} occ {wt.occ[name]}", flush=True)
                probe.check(f"{name}_launchable", wt.occ[name] > 0, observed=res)
        pos = torch.as_tensor(wg_tma.perm_pos(), device="cuda")

        def unpermute(t):
            return t.view(*t.shape[:-1], 64, 64)[..., pos].reshape(t.shape)

        summary = {}
        shapes = [int(a) for a in sys.argv[1:]] or [256, 128, 16]
        for bs in shapes:
            data = reference.generate_input(bs, "ep8", seed=777)
            ce = production_counts(data)["expert_counts"]
            inp = sub._prep_inputs(data)
            cb = sub._alloc(bs, "cuda")
            wb = sub._alloc(bs, "cuda")
            sub._launch_route(state, inp, cb)
            sub._launch_gemm(state, 1, CONTROL_G1, inp, cb)
            sub._launch_gemm(state, 2, CONTROL_G2, inp, cb)
            torch.cuda.synchronize()
            print(f"OKC| bs{bs} routes {sum(ce)} ce {ce}", flush=True)

            def ctrl_g1():
                sub._launch_route(state, inp, cb)
                sub._launch_gemm(state, 1, CONTROL_G1, inp, cb)

            def ctrl_g2():
                sub._launch_gemm(state, 2, CONTROL_G2, inp, cb)

            def ctrl_full():
                sub._run_mine(data, state)

            for v in variants:
                def cand_g1(v=v):
                    sub._launch_route(state, inp, wb)
                    wt.gather(inp[0], wb, bs)
                    wt.gemm(1, state, wb, bs, v)

                def cand_g2(v=v):
                    wt.gemm(2, state, wb, bs, v)

                def cand_full(v=v):
                    wt.run_full(state, inp, wb, v)

                timing_only = wt.variants[v][3] != 0
                rel, ok, msg = float("nan"), None, "timing-only ablation"
                with probe.phase("checking"):
                  if not timing_only:
                      cand_g1()
                      torch.cuda.synchronize()
                      # my sorted rows (xoff[e]+k) <-> production rows (route slot lst[e][k])
                      xoff = wt.xoff.cpu().tolist()
                      cnt = wb["cnt"].cpu().tolist()
                      lst = wb["lst"].view(32, bs).cpu()
                      rows_me, rows_pr = [], []
                      for e in range(32):
                          for k in range(cnt[e]):
                              rows_me.append(xoff[e] + k)
                              rows_pr.append(int(lst[e, k]))
                      got = unpermute(wt.hs[torch.as_tensor(rows_me, device="cuda")]).float()
                      ref = cb["inter"][torch.as_tensor(rows_pr, device="cuda")].float()
                      rel = ((got - ref).norm() / ref.norm()).item()
                      probe.check(f"g1_exact_{v}_bs{bs}", rel < 2e-3, observed=rel)
                      out = cand_full()
                      torch.cuda.synchronize()
                      ok, msg = reference.check_implementation(data, wb["out"], weights)
                      probe.check(f"full_{v}_bs{bs}", ok, observed=msg)
                t1 = probe.paired(f"g1_{v}_bs{bs}", cand_g1, ctrl_g1, reps=REPS)
                t2 = probe.paired(f"g2_{v}_bs{bs}", cand_g2, ctrl_g2, reps=REPS)
                tf = probe.paired(f"full_{v}_bs{bs}", cand_full, ctrl_full, reps=REPS)
                summary[(v, bs)] = (t1["candidate_us"], t2["candidate_us"], tf["candidate_us"], tf["control_us"])
                print(f"OKC| bs{bs} {v:10s} G1 {t1['candidate_us']:7.1f} (prod {t1['control_us']:6.1f})  "
                      f"G2 {t2['candidate_us']:7.1f} (prod {t2['control_us']:6.1f})  full {tf['candidate_us']:7.1f} "
                      f"(prod {tf['control_us']:6.1f}) speedup {tf['speedup']:.3f}  rel {rel:.1e}  checker {ok}", flush=True)

            # merged persistent G1+G2 (n32, 3 CTA/SM)
            mb = sub._alloc(bs, "cuda", 32 * (bs // 2 + 2))

            def cand_merged():
                wt.run_merged(state, inp, mb)

            with probe.phase("checking"):
                cand_merged()
                torch.cuda.synchronize()
                okm, msgm = reference.check_implementation(data, mb["out"], weights)
                probe.check(f"merged_bs{bs}", okm, observed=msgm)
                ref_out = wb["out"].float()
                relm = ((mb["out"].float() - ref_out).norm() / ref_out.norm()).item()
            tmg = probe.paired(f"merged_bs{bs}", cand_merged, ctrl_full, reps=REPS)
            print(f"OKC| bs{bs} merged    full {tmg['candidate_us']:7.1f} (prod {tmg['control_us']:6.1f}) speedup {tmg['speedup']:.3f}  "
                  f"vs two-launch rel {relm:.1e}  checker {okm}", flush=True)
            best = min([v for v in variants if wt.variants[v][3] == 0], key=lambda v: summary[(v, bs)][2])

            def cls_of(c):
                return 0 if c <= 16 else 1 if c <= 32 else 2 if c <= 64 else 3
            for mask, label in ((1, "N16"), (2, "N32"), (4, "N64"), (8, "N128")):
                def cand_mask(mask=mask, v=best):
                    wt.gemm(1, state, wb, bs, v, clsmask=mask)
                tm = probe.paired(f"g1_{best}_bs{bs}_mask{mask}", cand_mask, ctrl_g1, reps=8)
                nexp = sum(1 for c in ce if c > 0 and (1 << cls_of(c)) == mask)
                print(f"OKC| bs{bs} {best} class {label}: {tm['candidate_us']:7.1f} us for {nexp} experts", flush=True)

        for bs, seed, dist in [(1, 9001, "normal"), (4, 9004, "normal"), (16, 9003, "normal"), (33, 9005, "normal"),
                               (257, 9006, "normal"), (128, 9007, "skewed")]:
            d2 = reference.generate_input(bs, "ep8", seed=seed, dist=dist)
            inp2 = sub._prep_inputs(d2)
            b2 = sub._alloc(bs, "cuda")
            for v in [v for v in variants if wt.variants[v][3] == 0]:
                wt.run_full(state, inp2, b2, v)
                torch.cuda.synchronize()
                ok2, msg2 = reference.check_implementation(d2, b2["out"], weights)
                probe.check(f"wt_{v}_bs{bs}_{dist}", ok2, observed=msg2)
            mb2 = sub._alloc(bs, "cuda", 32 * (bs // 2 + 2))
            wt.run_merged(state, inp2, mb2)
            torch.cuda.synchronize()
            okm2, msgm2 = reference.check_implementation(d2, mb2["out"], weights)
            probe.check(f"merged_bs{bs}_{dist}", okm2, observed=msgm2)
            print(f"OKC| bs{bs} {dist} merged checker: {okm2} {msgm2}", flush=True)
            print(f"OKC| bs{bs} {dist} WT checker: {ok2} {msg2}", flush=True)
        probe.result["work"] = {f"{k[0]}_bs{k[1]}": v for k, v in summary.items()}
        probe.save()
        probe.conclude("diagnostic_complete", "family WT variants vs production; see OKC| lines")


if __name__ == "__main__":
    main()
