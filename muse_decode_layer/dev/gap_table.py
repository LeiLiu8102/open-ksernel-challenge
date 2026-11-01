"""Gap table from a judge profile: per scored shape, H200 kernel time by component vs its H200 real floor
(1.41 us + MB / 3.94 TB/s per streaming kernel, H71), and the load-weighted speedup if each component reached a
given ratio to its floor. Usage: python3 muse_decode_layer/dev/gap_table.py [profile.txt]"""
import math
import re
import sys

PROF = sys.argv[1] if len(sys.argv) > 1 else "muse_decode_layer/judge/b69c2e6b68814fcb.profile.txt"
CUTOFF = 2.407   # top-10 cutoff, updated 2026-11-01 (was 2.380 at session start)


def comp(name):
    if name.startswith(("gemv_mma", "nvjet", "_bp_proj", "void cublasLt")):
        return "dense"
    if name.startswith(("gm", "gb", "finalize_kernel")):
        return "moe"
    if name.startswith(("_router", "void sglang::muse_spark::routing", "route_kernel")):
        return "router"
    if name.startswith(("_at_", "_attn_bd", "_gated_attn", "void cutlass::device_kernel<flash", "_qk_prep",
                        "void cutlass::device_kernel<flash::FlashAttnFwdCombine")):
        return "attn"
    return "glue"   # norm_residual, rmsnorm, ffn boundary, elementwise, "... more"


def floors(load, layer, sol):
    """H200 real floor per component (us). Dense 130.0/188.7 MB over 4 GEMMs, router 8.4 MB (H78);
    MoE floor from H78's TASK inversion; KV bytes from the TASK floors (full - sliding) at 4.8 TB/s."""
    b, q = int(load.split()[1]), 8 if load.startswith("verify") else 1
    t = b * q
    dense = 4 * 1.41 + (130.0 if t <= 8 else 188.7) / 3.94
    moe = {"decode 1": 14.9, "verify 1": 41.8, "decode 16": 42.3, "decode 32": 49.3, "verify 16": 100.0,
           "verify 32": 116.0}[load]
    return {"dense": dense, "moe": moe, "router": 1.41 + 8.4 / 3.94, "glue": 0.0}


def main():
    text = open(PROF).read()
    scored = re.findall(r"layer=(\w+) load=(\w+ \d+)[^\n]*?\s+([\d.]+)\s+([\d.]+)\s+[\d.]+x\s+([\d.]+)", text)
    sol = {(ld, ly): (float(sg), float(ys), float(s)) for ly, ld, sg, ys, s in scored}
    blocks = re.split(r"\nprofile \d+: ", text)[1:]
    rows = {}
    for blk in blocks:
        head = blk.splitlines()[0]
        ly = re.search(r"layer=(\w+)", head).group(1)
        ld = re.search(r"load=(\w+ \d+)", head).group(1)
        c = {"dense": 0.0, "moe": 0.0, "router": 0.0, "attn": 0.0, "glue": 0.0}
        tot = None
        for ln in blk.splitlines()[2:]:
            m = re.match(r"(.+?)\s+([\d.]+) µs\s+[\d.]+%\s+\d+", ln)
            if ln.startswith("total"):
                tot = float(re.search(r"([\d.]+) µs", ln).group(1))
            elif ln.startswith("GPU busy"):
                tot_busy = float(re.search(r"([\d.]+) µs", ln).group(1))
            elif m:
                c[comp(m.group(1).strip())] += float(m.group(2))
        listed = sum(c.values())
        c["glue"] += tot - listed   # "... N more" rows
        rows[(ld, ly)] = (c, tot)
    loads = sorted({ld for ld, _ in rows}, key=lambda s: (s.split()[0], int(s.split()[1])))
    print(f"{'shape':16s} {'judge':>7s} {'prof':>7s} | " + " ".join(f"{k:>14s}" for k in ("dense", "moe", "router",
                                                                                            "attn", "glue")))
    tgt = {}
    for ld in loads:
        for ly in ("sliding", "full"):
            c, tot = rows[(ld, ly)]
            sg, ys, s = sol[(ld, ly)]
            f = floors(ld, ly, s)
            kv = (sol[(ld, "full")][2] - sol[(ld, "sliding")][2]) * 4.8 / (80000 - 2048) * (2048 if ly == "sliding" else 80000)
            f["attn"] = 1.41 + kv / 3.94
            cells = []
            for k in ("dense", "moe", "router", "attn", "glue"):
                cells.append(f"{c[k]:6.1f}/{f[k]:5.1f}" if f[k] else f"{c[k]:6.1f}/  -  ")
            print(f"{ld[0]}{ld.split()[1]:>2s} {ly:8s}   {ys:7.1f} {tot:7.1f} | " + " ".join(f"{x:>14s}" for x in cells))
            rows[(ld, ly)] = (c, tot, f, sg, ys)
    # load-weighted speedup under scenarios: each component at ratio r_k of its floor (or unchanged if worse)
    def speed(scn):
        lg = []
        for ld in loads:
            base = ours = 0.0
            for ly, wt in (("sliding", 46), ("full", 16)):
                c, tot, f, sg, ys = rows[(ld, ly)]
                scale = ys / tot
                t = 0.0
                for k, v in c.items():
                    r = scn.get(k)
                    t += v * scale if r is None else min(v * scale, r * f[k] if f[k] else r)
                base += wt * sg
                ours += wt * t
            lg.append(math.log(base / ours))
        return math.exp(sum(lg) / len(lg)), [round(math.exp(x), 3) for x in lg]
    print("\nscenario -> geomean speedup (per load: " + ", ".join(loads) + ")")
    for name, scn in (("now", {}), ("moe 1.3x floor", {"moe": 1.3}), ("moe 1.0x", {"moe": 1.0}),
                      ("dense 1.1x", {"dense": 1.1}), ("attn 1.2x", {"attn": 1.2}), ("glue 5us", {"glue": 5.0}),
                      ("router 1.2x", {"router": 1.2}),
                      ("moe1.3 dense1.1 attn1.2 glue5 rt1.2", {"moe": 1.3, "dense": 1.1, "attn": 1.2, "glue": 5.0,
                                                             "router": 1.2}),
                      ("all at floor, glue 0", {"moe": 1.0, "dense": 1.0, "attn": 1.0, "glue": 0.0, "router": 1.0})):
        g, per = speed(scn)
        print(f"  {name:40s} {g:.3f}x  {per}")


if __name__ == "__main__":
    main()
