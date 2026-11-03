"""H160 gate 0: numerics and routing of the boundary-1 fold (no barrier).

pooled = W_p h, h = rs * wn * s2, s2 = a*s + b*rf*(wpf*f)  (attention boundary: wpf = 1), rs/rf per-token scalars.
Linearity: pooled = rs * (W_p x_pre), x_pre = u + rf*v, u = (wn*a)*s, v = (wn*b*wpf)*f.
Variants (all on the production f = bf16 o GEMV output and stream s of the same case):
  prod : vendor boundary (branch normed, bf16-rounded; h bf16) + production pooler (B1)
  ref  : fp32 formula, h not rounded, double matmul (the reference's arithmetic on the same f)
  v1   : fold in fp32 (x_pre unrounded)             -> double matmul
  v2   : x_pre rounded to bf16 (mma operand)        -> double matmul on the rounded operand
  v3   : u fp32, v = bf16(wn*b*f) stored, x_pre = bf16(u + rf*v)   (what an o-epilogue storing u, v would give)
  v4   : u and v both bf16-stored, x_pre = bf16(u + rf*v)
  v3x  : v3 with the exact fp32 (1 + w) / reference coefficients instead of the vendor's bf16 wn
rs from the three per-token sums A = sum(u'^2), B, C (s2 = a s + rf b f expands to A + 2 rf B + rf^2 C).
Routing: top-8 of the biased scores for 5 router weight sets x 8 data seeds: prod's router input (fp32 router_input at
T<=8, bf16 ffn_input above) vs each variant's (rs * x_pre unrounded at T<=8, bf16(rs * x_pre) above).

    OKC_WS=decode-b-bnd tools/h100/run.sh --lock python muse_decode_layer/dev/h160_bnd_numerics.py
"""
import importlib.util
import sys

import torch

sys.path.insert(0, "muse_decode_layer")


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


ref = load("muse_decode_layer/reference.py", "reference")
sub = load("muse_decode_layer/submission.py", "submission")
sub.TUNE_DENSE = sub.TUNE_MOE_PLANS = sub.TUNE_ATTN_PLANS = False
weights = ref.generate_weights(ref.WEIGHTS_SEED)
state = sub.prepare(weights)
dev = torch.device("cuda")
ab = state["attn_boundary"]
ab._ensure_cached_weights(torch.bfloat16)
alpha_v = ab._cc_alpha.reshape(-1).float()
beta_v = ab._cc_beta.reshape(-1).float()
wn_v = ab._cc_pre_weight.float()
alpha_x, beta_x = ref.residual_coefficients(weights["attn_residual_gate"])
wn_x = 1.0 + weights["pre_ffn_norm"].float()
Wp = weights["pooler"].double()
print(f"vendor wn vs 1+w: max rel {float(((wn_v - wn_x).abs() / wn_x.abs()).max()):.2e}; "
      f"alpha {float((alpha_v - alpha_x).abs().max()):.2e} beta {float((beta_v - beta_x).abs().max()):.2e}", flush=True)
router_sets = [weights] + [dict(weights, **ref._router(torch.Generator(device=dev).manual_seed(rs_), dev, weights["pre_ffn_norm"]))
                           for rs_ in (1, 2, 3, 4)]


def bf(x):
    return x.to(torch.bfloat16).float()


def rl2(a, b):
    a, b = a.double(), b.double()
    return float((a - b).norm() / b.norm())


def rowmax(a, b):
    a, b = a.double(), b.double()
    d = (a - b).norm(dim=-1)
    n = b.norm(dim=-1)
    return float((d / torch.maximum(n, 0.1 * n.mean())).max())


def fold(s, f, alpha, beta, wn, round_u=False, round_v=True, eps_f=1e-8, eps_s=1e-5):
    """-> x_pre fp32 (unrounded), rs, rf, s2 (fp32 formula), per-token sums."""
    rf = torch.rsqrt(f.pow(2).mean(-1, keepdim=True) + eps_f)       # attention boundary: wpf = 1
    u = wn * alpha * s
    v = wn * beta * f
    if round_u:
        u = bf(u)
    if round_v:
        v = bf(v)
    x_pre = u + rf * v
    # rs from the expanded sums of the unscaled stream a*s and branch b*f (what an epilogue partial-sum slot holds)
    a_s, b_f = alpha * s, beta * f
    A, B, C = a_s.pow(2).sum(-1, keepdim=True), (a_s * b_f).sum(-1, keepdim=True), b_f.pow(2).sum(-1, keepdim=True)
    rs = torch.rsqrt((A + 2 * rf * B + rf * rf * C) / 8192 + eps_s)
    return x_pre, rs, rf, a_s + rf * b_f


def route_ids(h, w):
    return ref.route(h.float(), w)[1].topk(8, dim=-1).indices.sort(-1).values


def judge_gap(h_var, h_ref, w):
    """Judge-style margins of the routing from h_var against the reference biased scores from h_ref:
    (largest amount a chosen expert's reference score lies below the reference's 8th best,
     largest amount a reference top-8 expert missing from the choice beats the reference's 9th best)."""
    bs = ref.route(h_ref.float(), w)[1]
    ids = ref.route(h_var.float(), w)[1].topk(8, dim=-1).indices
    top = bs.topk(9, dim=-1)
    eighth, ninth = top.values[:, 7:8], top.values[:, 8]
    chosen = bs.gather(1, ids)
    below = float((eighth - chosen).clamp(min=0).max())
    kept = torch.zeros_like(bs, dtype=torch.bool).scatter_(1, ids, True)
    ref_top = torch.zeros_like(bs, dtype=torch.bool).scatter_(1, top.indices[:, :8], True)
    lost = float(((top.values[:, :8] - ninth[:, None]) * (~kept.gather(1, top.indices[:, :8]))).max())
    return below, lost


rows = []
route_bad = {}
judge = {}
route_tot = {}
shapes = [("d1s", 1, 1, "sliding"), ("d1f", 1, 1, "full"), ("v1s", 1, 8, "sliding"), ("v1f", 1, 8, "full"),
          ("d16s", 16, 1, "sliding"), ("d32s", 32, 1, "sliding"), ("d32f", 32, 1, "full")]
agg = {}
for name, b, q, layer in shapes:
    T = b * q
    for seed in range(1, 9):
        case = dict(batch=b, ctx=80000, layer=layer, page=1, dist="soft", q_len=q, spread="agentic" if b > 1 else "fixed")
        case.update(ref.case_fields({**case, "seed": seed}, weights))
        data = ref.generate_input(**case, seed=seed)
        sub._PDL_TOKENS_OK = T <= sub.PDL_MAX_TOKENS
        qkv = sub._dense(data["attn_input"], "qkv_gate", 2304, state)
        o = sub._attention(qkv, data, state)
        f = sub._dense(o, "o", 8192, state)
        s = data["stream"].float()
        split_router = T > sub.ROUTER_FP32_MAX_TOKENS
        ffn_input, stream, router_input = ab(data["stream"], f, branch_dtype=torch.bfloat16,
                                             router_dtype=None if split_router else torch.float32)
        pooled_prod = sub._dense(ffn_input, "pooler", 4096, state).float()
        torch.cuda.synchronize()
        ff = f.float()
        # reference arithmetic on the same f (fp32, double matmul)
        s1 = alpha_x * s + beta_x * ref._rms(ff, 1e-8)
        h_ref = ref._rms(s1) * wn_x
        pooled_ref = h_ref.double() @ Wp.T
        out = {"prod": pooled_prod}
        r_in = {"prod": ffn_input.float() if split_router else router_input.float(), "ref": h_ref}
        sv = {"prod": stream}
        for vname, kw in (("v1", None), ("v2", "r2"), ("v3", dict(round_u=False, round_v=True)),
                          ("v4", dict(round_u=True, round_v=True)), ("v3x", "x")):
            if vname == "v1":
                xp, rs, rf, s2 = fold(s, ff, alpha_v, beta_v, wn_v, False, False)
                xr = xp
            elif vname == "v2":
                xp, rs, rf, s2 = fold(s, ff, alpha_v, beta_v, wn_v, False, False)
                xr = bf(xp)
            elif vname == "v3x":
                xp, rs, rf, s2 = fold(s, ff, alpha_x, beta_x, wn_x, False, True)
                xr = bf(xp)
            else:
                xp, rs, rf, s2 = fold(s, ff, alpha_v, beta_v, wn_v, **kw)
                xr = bf(xp)
            out[vname] = (xr.double() @ Wp.T) * rs.double()
            r_in[vname] = (rs * xp) if not split_router else bf(rs * xp)
            sv[vname] = s2
        for vname in ("prod", "v1", "v2", "v3", "v4", "v3x"):
            e = agg.setdefault((name, vname), [0.0, 0.0, 0.0, 0.0, 0])
            a, bb = rl2(out[vname], pooled_ref), rowmax(out[vname], pooled_ref)
            c = rl2(out[vname], pooled_prod) if vname != "prod" else 0.0
            sd = rl2(sv[vname], sv["prod"]) if vname != "prod" else 0.0
            e[0] = max(e[0], a); e[1] = max(e[1], bb); e[2] = max(e[2], c); e[3] = max(e[3], sd); e[4] += 1
        for ri, w in enumerate(router_sets):
            ids_p = route_ids(r_in["prod"], w)
            for vname in ("prod", "ref", "v1", "v2", "v3", "v4", "v3x"):
                if vname == "prod":
                    bl, ls = judge_gap(r_in["prod"], r_in["ref"], w)
                    g = judge.setdefault((name, "prod"), [0.0, 0.0])
                    g[0], g[1] = max(g[0], bl), max(g[1], ls)
                    continue
                ids_v = route_ids(r_in[vname], w)
                bad = int((ids_v != ids_p).any(-1).sum())
                route_bad[(name, vname)] = route_bad.get((name, vname), 0) + bad
                bl, ls = judge_gap(r_in[vname], r_in["ref"], w)
                g = judge.setdefault((name, vname), [0.0, 0.0])
                g[0], g[1] = max(g[0], bl), max(g[1], ls)
                route_tot[(name, vname)] = route_tot.get((name, vname), 0) + T
    print(f"-- {name} (T={T}) done", flush=True)
    del data
    torch.cuda.empty_cache()

print("\nmax over 8 seeds: relL2(pooled vs ref) / worst row err vs ref / relL2(var vs prod) / relL2(stream s2 vs prod)")
for name, *_ in shapes:
    for vname in ("prod", "v1", "v2", "v3", "v4", "v3x"):
        e = agg[(name, vname)]
        print(f"{name:5s} {vname:5s} pooled-vs-ref {e[0]:.2e} row {e[1]:.2e} | vs-prod {e[2]:.2e} | s2 vs prod {e[3]:.2e}")
print("\nrouting: tokens whose top-8 id set differs from prod's router input (8 seeds x 5 router sets):")
for name, *_ in shapes:
    print(name, " ".join(f"{v}={route_bad[(name, v)]}/{route_tot[(name, v)]}" for v in ("ref", "v1", "v2", "v3", "v4", "v3x")))
print("\njudge-style margins vs the reference biased scores (tol 0.05 below 8th; keep tol 0.03/0.04): max below-8th / max lost-beyond-9th")
for name, *_ in shapes:
    print(name, " ".join(f"{v}={judge[(name, v)][0]:.1e}/{judge[(name, v)][1]:.1e}" for v in ("prod", "ref", "v1", "v2", "v3", "v4", "v3x")))
