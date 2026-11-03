"""Boundary-1 fold without a barrier (H160-H163): code that runs inside the submission module's namespace.

The attention boundary (post-norm of the o GEMV output f, gated residual with the fp32 stream s, pre-FFN norm) is
linear in each consumer's GEMV once the two per-token scalars are known:
    s2 = a*s + rf*(b*f),  h = rs*wn*s2,  rf = rsqrt(mean(f^2) + 1e-8),  rs = rsqrt(mean(s2^2) + 1e-5)
    W h = rs * (W x_pre),  x_pre = u + rf*v,  u = (wn*a)*s,  v = (wn*b)*f
rs from three per-token sums: sum(s2^2) = A + 2 rf B + rf^2 C (A = sum (a s)^2, B = sum (a s)(b f), C = sum (b f)^2).
  * SS_OUT (o GEMV epilogue): for its own rows writes f (bf16, as before), u (fp32), v (bf16 = bf16(wn*b*f)) and, per
    (CTA, token), the four sums (sum f^2, A, B, C) to a slot (no atomics, no waiting).
  * X_FOLD (pooler / router consumers): the prologue adds the slots of one token in a fixed order -> rf, rs; x is
    folded on load, x_pre = bf16(u + rf*v); the epilogue multiplies the GEMV sum by rs; CTA b also writes columns
    [b*cw, (b+1)*cw) of the new stream s2 = a*s + rf*(b*f) in fp32.
Exec'd into the submission namespace (uses cp, np, torch, _bp_b1_SRC, _pdl_launcher, _fptr, _pdl_on, PDL_GEMV, HIDDEN).
"""

_BND_DEFS = r"""
#define NT (NTOK / 8)
#if SS_OUT || X_FOLD
#define BND_PARAMS , const float* __restrict__ b_s, const float* __restrict__ b_a, const float* __restrict__ b_b, \
    const float* __restrict__ b_c1, const float* __restrict__ b_c2, float* b_u, bf16_t* b_v, float4* b_slots, \
    const bf16_t* __restrict__ b_f, float* b_s2, int b_ns
#else
#define BND_PARAMS
#endif
#if X_FOLD
#define XP_DECL , const float* __restrict__ bu, const bf16_t* __restrict__ bv, const float* rft
#define XP_USE , bu, bv, rft
#define XVAL(x, tok, k, K) bfr(fmaf(rft[tok], bf2f(__ldcg((const unsigned short*)bv + (long)(tok) * (K) + (k))), \
                                    __ldcg(bu + (long)(tok) * (K) + (k))))
#else
#define XP_DECL
#define XP_USE
#define XVAL(x, tok, k, K) bf2f(x[(long)(tok) * (K) + (k)])
#endif
__device__ __forceinline__ unsigned short f2bf(float v) {
    unsigned short h;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(h) : "f"(v));
    return h;
}
__device__ __forceinline__ u32 pack_bf2(float lo, float hi) {
    u32 d;
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(d) : "f"(hi), "f"(lo));
    return d;
}
__device__ __forceinline__ uint4 ldcg128(const void* p) {
    uint4 r;
    asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
    return r;
}
struct RawX { uint4 u0, u1, v; };
__device__ __forceinline__ RawX raw_load(const float* up, const bf16_t* vp) {
    RawX r;
    r.u0 = ldcg128(up);
    r.u1 = ldcg128(up + 4);
    r.v = ldcg128(vp);
    return r;
}
#if X_FOLD
#define XINIT(u_, j_) { if (tv[j_]) xr[u_][j_] = raw_load(b_u + (xq[j_] - x) + 32 * (u_), xq[j_] + 32 * (u_)); \
                        else { xr[u_][j_].u0 = xr[u_][j_].u1 = xr[u_][j_].v = make_uint4(0u, 0u, 0u, 0u); } }
#define XGET(u_, j_) raw_fold(xr[u_][j_], rfj[j_])
#define XPREF(u_, j_, nx_) { if (tv[j_]) xr[u_][j_] = raw_load(b_u + (xq[j_] - x) + 32 * (nx_), xq[j_] + 32 * (nx_)); }
#else
#define XINIT(u_, j_) { if (tv[j_]) xb[u_][j_] = ldg_x128(xq[j_] + 32 * (u_)); \
                        else { xb[u_][j_].x = xb[u_][j_].y = xb[u_][j_].z = xb[u_][j_].w = 0u; } }
#define XGET(u_, j_) xb[u_][j_]
#define XPREF(u_, j_, nx_) { if (tv[j_]) xb[u_][j_] = ldg_x128(xq[j_] + 32 * (nx_)); }
#endif
__device__ __forceinline__ uint4 raw_fold(const RawX& r, float rf) {
    uint4 q;
    q.x = pack_bf2(fmaf(rf, bf2f(r.v.x & 0xFFFFu), __uint_as_float(r.u0.x)), fmaf(rf, bf2f(r.v.x >> 16), __uint_as_float(r.u0.y)));
    q.y = pack_bf2(fmaf(rf, bf2f(r.v.y & 0xFFFFu), __uint_as_float(r.u0.z)), fmaf(rf, bf2f(r.v.y >> 16), __uint_as_float(r.u0.w)));
    q.z = pack_bf2(fmaf(rf, bf2f(r.v.z & 0xFFFFu), __uint_as_float(r.u1.x)), fmaf(rf, bf2f(r.v.z >> 16), __uint_as_float(r.u1.y)));
    q.w = pack_bf2(fmaf(rf, bf2f(r.v.w & 0xFFFFu), __uint_as_float(r.u1.z)), fmaf(rf, bf2f(r.v.w >> 16), __uint_as_float(r.u1.w)));
    return q;
}
"""

_X_PROLOGUE = r"""
#if X_FOLD
    // rf / rs of every token from the o kernel's slots, summed in a fixed order (thread strides, warp_sum, warp order).
    {
        __shared__ float4 sred[32][NTOK];
        const int nthr = blockDim.x, nw = nthr >> 5;
        float4 acc4[NTOK];
#pragma unroll
        for (int tok = 0; tok < NTOK; ++tok) {
            float4 a4 = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
            for (int q = 0; q < 2; ++q) {
                const int i = threadIdx.x + q * nthr;
                if (tok < m && i < b_ns) {
                    const float4 s4 = __ldcg(b_slots + (long)tok * b_ns + i);
                    a4.x += s4.x; a4.y += s4.y; a4.z += s4.z; a4.w += s4.w;
                }
            }
            acc4[tok] = a4;
        }
#pragma unroll
        for (int tok = 0; tok < NTOK; ++tok) {
            acc4[tok].x = warp_sum(acc4[tok].x); acc4[tok].y = warp_sum(acc4[tok].y);
            acc4[tok].z = warp_sum(acc4[tok].z); acc4[tok].w = warp_sum(acc4[tok].w);
            if (lane == 0) sred[warp][tok] = acc4[tok];
        }
        __syncthreads();
        if (threadIdx.x < m) {
            float4 sm = make_float4(0.f, 0.f, 0.f, 0.f);
            for (int w = 0; w < nw; ++w) { sm.x += sred[w][threadIdx.x].x; sm.y += sred[w][threadIdx.x].y;
                                           sm.z += sred[w][threadIdx.x].z; sm.w += sred[w][threadIdx.x].w; }
            const float rf = rsqrtf(sm.x / 8192.f + 1e-8f);
            rf_tab[threadIdx.x] = rf;
            rs_tab[threadIdx.x] = rsqrtf(fmaf(2.f * rf, sm.z, fmaf(rf * rf, sm.w, sm.y)) / 8192.f + 1e-5f);
        }
        __syncthreads();
    }
    float rfj[NT];
#pragma unroll
    for (int j = 0; j < NT; ++j) rfj[j] = tv[j] ? rf_tab[j * 8 + g] : 0.f;
    // the s2 slab of this CTA: prefetch its inputs now, finish after the main loop
    const int cw = 8192 / (int)gridDim.x;
    float sl_s[4], sl_f[4], sl_a[4], sl_b[4];
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const int e = threadIdx.x + q * blockDim.x;
        sl_s[q] = sl_f[q] = sl_a[q] = sl_b[q] = 0.f;
        if (e < m * cw) {
            const int tok = e / cw, col = blockIdx.x * cw + (e - tok * cw);
            sl_s[q] = __ldcg(b_s + (long)tok * 8192 + col);
            sl_f[q] = bf2f(__ldcg((const unsigned short*)b_f + (long)tok * 8192 + col));
            sl_a[q] = b_a[col];
            sl_b[q] = b_b[col];
        }
    }
#endif
"""

_SLAB_STORE = r"""
#if X_FOLD
    {
        const int cw_ = 8192 / (int)gridDim.x;
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int e = threadIdx.x + q * blockDim.x;
            if (e < m * cw_) {
                const int tok = e / cw_, col = blockIdx.x * cw_ + (e - tok * cw_);
                b_s2[(long)tok * 8192 + col] = fmaf(rf_tab[tok] * sl_b[q], sl_f[q], sl_a[q] * sl_s[q]);
            }
        }
    }
#endif
"""

_SS_EPILOGUE = r"""
#if SS_OUT
    {
        const int nwarps_ = (32 * R * KW) >> 5;
        for (int tok = warp; tok < m; tok += nwarps_) {
            float p0 = 0.f, sa = 0.f, sb = 0.f, sc = 0.f;
            for (int row = lane; row < rows; row += 32) {
                float v = 0.f;
#pragma unroll
                for (int q = 0; q < KW; ++q) v += red[q * total + row * NTOK + tok];
                const unsigned short fb = f2bf(v);
                const float f = bf2f(fb);
                const long col = n0 + row, idx = (long)tok * 8192 + col;
                ((unsigned short*)out)[(long)tok * n + col] = fb;
                const float s = b_s[idx];
                const float as_ = b_a[col] * s, bf_ = b_b[col] * f;
                b_u[idx] = b_c1[col] * s;
                ((unsigned short*)b_v)[idx] = f2bf(b_c2[col] * f);
                p0 = fmaf(f, f, p0); sa = fmaf(as_, as_, sa); sb = fmaf(as_, bf_, sb); sc = fmaf(bf_, bf_, sc);
            }
            p0 = warp_sum(p0); sa = warp_sum(sa); sb = warp_sum(sb); sc = warp_sum(sc);
            if (lane == 0) b_slots[(long)tok * gridDim.x + blockIdx.x] = make_float4(p0, sa, sb, sc);
        }
    }
#else
"""


def _patch_src(src):
    def sub1(old, new, count=1):
        nonlocal src
        assert src.count(old) == count, (src.count(old), old[:70])
        src = src.replace(old, new)

    sub1("#define NT (NTOK / 8)\n", _BND_DEFS)
    sub1("__device__ __forceinline__ void apply_one(float (*acc)[4], int p, u32 v, const bf16_t* x, int K, int m, int g, int t) {",
         "__device__ __forceinline__ void apply_one(float (*acc)[4], int p, u32 v, const bf16_t* x, int K, int m, int g, int t XP_DECL) {")
    sub1("const float xv = bf2f(x[(long)tok * K + k]);", "const float xv = XVAL(x, tok, k, K);")
    sub1("                                          const bf16_t* x, int K, int m, int g, int t) {\n    const int first",
         "                                          const bf16_t* x, int K, int m, int g, int t XP_DECL) {\n    const int first")
    sub1("(u32)__shfl_sync(0xffffffffu, (int)e.val, i), x, K, m, g, t);", "(u32)__shfl_sync(0xffffffffu, (int)e.val, i), x, K, m, g, t XP_USE);")
    sub1("apply_one(acc, kp[i], val[i], x, K, m, g, t);", "apply_one(acc, kp[i], val[i], x, K, m, g, t XP_USE);")
    sub1("esc_apply(acc[rr], esc_hi[rr], esc_kp, esc_val, x, K, m, g, t);", "esc_apply(acc[rr], esc_hi[rr], esc_kp, esc_val, x, K, m, g, t XP_USE);")
    sub1("esc_apply(acc[rr], esc_lo[rr], esc_kp_lo, esc_val_lo, x, K, m, g, t);", "esc_apply(acc[rr], esc_lo[rr], esc_kp_lo, esc_val_lo, x, K, m, g, t XP_USE);")
    sub1("int* __restrict__ sync, int has_router)\n{", "int* __restrict__ sync, int has_router BND_PARAMS)\n{")
    sub1("    __shared__ int is_last;\n",
         "    __shared__ int is_last;\n#if X_FOLD\n    __shared__ float rf_tab[NTOK], rs_tab[NTOK];\n"
         "    const float* bu = b_u; const bf16_t* bv = b_v; const float* rft = rf_tab;\n#endif\n")
    sub1("    uint4 xb[U][NT];\n", "    uint4 xb[U][NT];\n#if X_FOLD\n    RawX xr[U][NT];\n#endif\n")
    sub1("            if (tv[j]) xb[u][j] = ldg_x128(xq[j] + 32 * u);\n"
         "            else { xb[u][j].x = xb[u][j].y = xb[u][j].z = xb[u][j].w = 0u; }\n", "            XINIT(u, j)\n")
    sub1("    for (int i = 0; i < npair; i += U) {\n", _X_PROLOGUE + "    for (int i = 0; i < npair; i += U) {\n")
    sub1("for (int j = 0; j < NT; ++j) q[j] = xb[u][j];", "for (int j = 0; j < NT; ++j) q[j] = XGET(u, j);")
    sub1("                    if (tv[j]) xb[u][j] = ldg_x128(xq[j] + 32 * nx);", "                    XPREF(u, j, nx)")
    sub1("#if COMP\n#pragma unroll\n    for (int rr = 0; rr < RW; ++rr) {\n        esc_apply(acc[rr], esc_hi",
         _SLAB_STORE + "#if COMP\n#pragma unroll\n    for (int rr = 0; rr < RW; ++rr) {\n        esc_apply(acc[rr], esc_hi")
    sub1("#else\n    for (int e = threadIdx.x; e < total; e += blockDim.x) {\n"
         "        const int row = e % rows, tok = e / rows;   // row-fastest: coalesced output stores\n",
         "#else\n" + _SS_EPILOGUE + "    for (int e = threadIdx.x; e < total; e += blockDim.x) {\n"
         "        const int row = e % rows, tok = e / rows;   // row-fastest: coalesced output stores\n")
    sub1("        if (tok < m) {\n            if (S == 1) store_out(out, (long)tok * n + n0 + row, v);\n",
         "        if (tok < m) {\n#if X_FOLD\n            v *= rs_tab[tok];\n#endif\n            if (S == 1) store_out(out, (long)tok * n + n0 + row, v);\n")
    sub1("    }\n    if (S == 1) {\n#if FUSE\n", "    }\n#endif\n    if (S == 1) {\n#if FUSE\n")
    return src


_bnd_modules = {}


def _bnd_kernel(ntok, R, RW, KW, U, mode, xcg):
    key = (ntok, R, RW, KW, U, mode, xcg)
    if key not in _bnd_modules:
        opts = ("--std=c++17", "-arch=sm_90", f"-DNTOK={ntok}", f"-DR={R}", f"-DRW={RW}", f"-DKW={KW}", f"-DU={U}",
                "-DHILO=0", "-DOUTF32=0", "-DCOMP=1", "-DCLUSTER=0", "-DFUSE=0", "-DFUSE_MODE=0", f"-DXLD_CG={int(xcg)}",
                f"-DSS_OUT={int(mode == 'ss')}", f"-DX_FOLD={int(mode == 'x')}")
        _bnd_modules[key] = cp.RawModule(code=_patch_src(_bp_b1_SRC), options=opts).get_function("gemv_mma")
    return _bnd_modules[key]


def _bnd_launch(mode, cfg, hi, x, out, ws, cnt, bnd, pdl):
    """One gemv_mma launch of the SS_OUT ('ss', the o projection) or X_FOLD ('x', the pooler) build. bnd: dict of
    tensors s, a, b, c1, c2, u, v, slots, f, s2 (None -> null) and ns (slots per token)."""
    ntok, R, RW, KW, U, S = cfg
    assert S == 1 and hi.comp and hi.kperm
    m, K = x.shape
    n = out.shape[1]
    use_pdl = bool(pdl and _pdl_on() and PDL_GEMV and _pdl_launcher() is not None)
    fn = _bnd_kernel(ntok, R, RW, KW, U, mode, int(use_pdl))
    smem = KW * R * RW * 16 * ntok * 4
    if smem > 48 * 1024:
        fn.max_dynamic_shared_size_bytes = smem
    p = lambda t: np.uint64(t.data_ptr()) if t is not None else np.uint64(0)
    z = np.uint64(0)
    extra = tuple([z] * 11) + (np.int32(0),)
    bargs = (p(bnd.get("s")), p(bnd.get("a")), p(bnd.get("b")), p(bnd.get("c1")), p(bnd.get("c2")), p(bnd.get("u")),
             p(bnd.get("v")), p(bnd.get("slots")), p(bnd.get("f")), p(bnd.get("s2")), np.int32(bnd.get("ns", 0)))
    args = (p(hi.a), p(hi.b), np.int32(hi.base), p(hi.esc_off), p(hi.esc_kp), p(hi.esc_val),
            p(hi.a), p(hi.b), np.int32(hi.base), p(hi.esc_off), p(hi.esc_kp), p(hi.esc_val),
            p(x), p(out), p(ws), p(cnt), np.int32(m), np.int32(n), np.int32(K), np.int32(K)) + extra + bargs
    grid = (n // 16 // (R * RW), 1)
    if use_pdl:
        _pdl_launcher().launch(_fptr(fn), grid, 32 * R * KW, smem, torch.cuda.current_stream().cuda_stream, args)
        return out
    stream = cp.cuda.ExternalStream(torch.cuda.current_stream().cuda_stream)
    fn(grid, (32 * R * KW,), args, shared_mem=smem, stream=stream)
    return out


def bnd_consts(weights):
    """a, b = the residual coefficients, c1 = wn*a, c2 = wn*b (wn = 1 + pre_ffn_norm), all fp32 [8192]."""
    a, b = _residual_coefficients(weights["attn_residual_gate"])
    wn = 1.0 + weights["pre_ffn_norm"].float()
    return {"a": a.contiguous(), "b": b.contiguous(), "c1": (wn * a).contiguous(), "c2": (wn * b).contiguous()}


def bnd_o(o, stream, state, cfg):
    """o projection with the SS_OUT epilogue -> dict(f bf16, u fp32, v bf16, slots fp32 [T, ns, 4], ns)."""
    c = state["bnd"]
    T = o.shape[0]
    R, RW = cfg[1], cfg[2]
    ns = HIDDEN // 16 // (R * RW)
    dev = o.device
    r = {"f": torch.empty((T, HIDDEN), dtype=torch.bfloat16, device=dev),
         "u": torch.empty((T, HIDDEN), dtype=torch.float32, device=dev),
         "v": torch.empty((T, HIDDEN), dtype=torch.bfloat16, device=dev),
         "slots": torch.empty((T, ns, 4), dtype=torch.float32, device=dev), "ns": ns, "s": stream.contiguous()}
    bnd = dict(c, **r)
    bp = state["bp"]
    _bnd_launch("ss", cfg, bp["b1_packed"][("o", HIDDEN)], o.contiguous(), r["f"], bp["cuda_ws"], bp["cuda_cnt"], bnd, False)
    return r


def bnd_pooler(r, state, cfg):
    """pooler with the X_FOLD prologue -> (pooled bf16 [T, 4096], s2 fp32 [T, 8192])."""
    c = state["bnd"]
    T = r["f"].shape[0]
    dev = r["f"].device
    pooled = torch.empty((T, D_EXPERT), dtype=torch.bfloat16, device=dev)
    s2 = torch.empty((T, HIDDEN), dtype=torch.float32, device=dev)
    bnd = dict(c, **r, s2=s2)
    bp = state["bp"]
    _bnd_launch("x", cfg, bp["b1_packed"][("pooler", D_EXPERT)], r["v"], pooled, bp["cuda_ws"], bp["cuda_cnt"], bnd, True)
    return pooled, s2
