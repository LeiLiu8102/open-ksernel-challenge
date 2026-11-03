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
#if U16
#define BU_T unsigned short
#define UVAL(p_) bf2f(__ldcg(p_))
#else
#define BU_T float
#define UVAL(p_) __ldcg(p_)
#endif
#if X_FOLD
#define XP_DECL , const BU_T* __restrict__ bu, const bf16_t* __restrict__ bv, const float* rft
#define XP_USE , bu, bv, rft
#define XVAL(x, tok, k, K) bfr(fmaf(rft[tok], bf2f(__ldcg((const unsigned short*)bv + (long)(tok) * (K) + (k))), \
                                    UVAL(bu + (long)(tok) * (K) + (k))))
#else
#define XP_DECL
#define XP_USE
#define XVAL(x, tok, k, K) bf2f(x[(long)(tok) * (K) + (k)])
#endif
#if X_FOLD
#define XINIT(u_, j_) { if (tv[j_]) xr[u_][j_] = raw_load(((const BU_T*)b_u) + (xq[j_] - x) + 32 * (u_), xq[j_] + 32 * (u_)); \
                        else { xr[u_][j_].u0 = xr[u_][j_].u1 = xr[u_][j_].v = make_uint4(0u, 0u, 0u, 0u); } }
#define XGET(u_, j_) raw_fold(xr[u_][j_], rfj[j_])
#define XPREF(u_, j_, nx_) { if (tv[j_]) xr[u_][j_] = raw_load(((const BU_T*)b_u) + (xq[j_] - x) + 32 * (nx_), xq[j_] + 32 * (nx_)); }
#else
#define XINIT(u_, j_) { if (tv[j_]) xb[u_][j_] = ldg_x128(xq[j_] + 32 * (u_)); \
                        else { xb[u_][j_].x = xb[u_][j_].y = xb[u_][j_].z = xb[u_][j_].w = 0u; } }
#define XGET(u_, j_) xb[u_][j_]
#define XPREF(u_, j_, nx_) { if (tv[j_]) xb[u_][j_] = ldg_x128(xq[j_] + 32 * (nx_)); }
#endif
"""

_BND_FUNCS = r"""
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
__device__ __forceinline__ RawX raw_load(const BU_T* up, const bf16_t* vp) {
    RawX r;
    r.u0 = ldcg128(up);
#if U16
    r.u1 = make_uint4(0u, 0u, 0u, 0u);
#else
    r.u1 = ldcg128(up + 4);
#endif
    r.v = ldcg128(vp);
    return r;
}
__device__ __forceinline__ uint4 raw_fold(const RawX& r, float rf) {
    uint4 q;
#if U16
    q.x = pack_bf2(fmaf(rf, bf2f(r.v.x & 0xFFFFu), bf2f(r.u0.x & 0xFFFFu)), fmaf(rf, bf2f(r.v.x >> 16), bf2f(r.u0.x >> 16)));
    q.y = pack_bf2(fmaf(rf, bf2f(r.v.y & 0xFFFFu), bf2f(r.u0.y & 0xFFFFu)), fmaf(rf, bf2f(r.v.y >> 16), bf2f(r.u0.y >> 16)));
    q.z = pack_bf2(fmaf(rf, bf2f(r.v.z & 0xFFFFu), bf2f(r.u0.z & 0xFFFFu)), fmaf(rf, bf2f(r.v.z >> 16), bf2f(r.u0.z >> 16)));
    q.w = pack_bf2(fmaf(rf, bf2f(r.v.w & 0xFFFFu), bf2f(r.u0.w & 0xFFFFu)), fmaf(rf, bf2f(r.v.w >> 16), bf2f(r.u0.w >> 16)));
#else
    q.x = pack_bf2(fmaf(rf, bf2f(r.v.x & 0xFFFFu), __uint_as_float(r.u0.x)), fmaf(rf, bf2f(r.v.x >> 16), __uint_as_float(r.u0.y)));
    q.y = pack_bf2(fmaf(rf, bf2f(r.v.y & 0xFFFFu), __uint_as_float(r.u0.z)), fmaf(rf, bf2f(r.v.y >> 16), __uint_as_float(r.u0.w)));
    q.z = pack_bf2(fmaf(rf, bf2f(r.v.z & 0xFFFFu), __uint_as_float(r.u1.x)), fmaf(rf, bf2f(r.v.z >> 16), __uint_as_float(r.u1.y)));
    q.w = pack_bf2(fmaf(rf, bf2f(r.v.w & 0xFFFFu), __uint_as_float(r.u1.z)), fmaf(rf, bf2f(r.v.w >> 16), __uint_as_float(r.u1.w)));
#endif
    return q;
}
"""

_X_SLOTS = r"""
#if X_FOLD
    // slots first (they gate the fold): warp w owns tokens w, w + nwarps, ... and sums that token's b_ns slots with
    // its 32 lanes (lane stride), then warp_sum (fixed order); no block-level reduction.
    float4 acc4[((NTOK + 3) / 4)];
    const int nw_ = blockDim.x >> 5;
#pragma unroll
    for (int a_ = 0; a_ < ((NTOK + 3) / 4); ++a_) {
        float4 a4 = make_float4(0.f, 0.f, 0.f, 0.f);
        const int tok = warp + a_ * nw_;
        if (tok < m) {
#if DBG & 1
            a4 = make_float4(1.f, 1.f, 0.f, 0.f);
#else
#pragma unroll 8
            for (int i = lane; i < b_ns; i += 32) {
                const float4 s4 = __ldcg(b_slots + (long)tok * b_ns + i);
                a4.x += s4.x; a4.y += s4.y; a4.z += s4.z; a4.w += s4.w;
            }
#endif
        }
        acc4[a_] = a4;
    }
#endif
"""

_X_PROLOGUE = r"""
#if X_FOLD
    // rf / rs of every token (fixed-order sums above)
#pragma unroll
    for (int a_ = 0; a_ < ((NTOK + 3) / 4); ++a_) {
        const int tok = warp + a_ * nw_;
        if (tok < m) {
            const float sx = warp_sum(acc4[a_].x), sy = warp_sum(acc4[a_].y), sz = warp_sum(acc4[a_].z), sw = warp_sum(acc4[a_].w);
            if (lane == 0) {
                const float rf = rsqrtf(sx / 8192.f + 1e-8f);
                rf_tab[tok] = rf;
                rs_tab[tok] = rsqrtf(fmaf(2.f * rf, sz, fmaf(rf * rf, sw, sy)) / 8192.f + 1e-5f);
            }
        }
    }
    __syncthreads();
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
#if DBG & 2
        if (false) {
#else
        if (e < m * cw) {
#endif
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
#if DBG & 2
            if (false) {
#else
            if (e < m * cw_) {
#endif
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
#if U16
                ((unsigned short*)b_u)[idx] = f2bf(b_c1[col] * s);
#else
                b_u[idx] = b_c1[col] * s;
#endif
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
    sub1("// One weight stream (hi, or the router's lo)", _BND_FUNCS + "// One weight stream (hi, or the router's lo)")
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
         "    const BU_T* bu = (const BU_T*)b_u; const bf16_t* bv = b_v; const float* rft = rf_tab;\n#endif\n")
    sub1("    uint4 xb[U][NT];\n", "    uint4 xb[U][NT];\n#if X_FOLD\n    RawX xr[U][NT];\n#endif\n")
    sub1("            if (tv[j]) xb[u][j] = ldg_x128(xq[j] + 32 * u);\n"
         "            else { xb[u][j].x = xb[u][j].y = xb[u][j].z = xb[u][j].w = 0u; }\n", "            XINIT(u, j)\n")
    sub1("    asm volatile(\"griddepcontrol.wait;\" ::: \"memory\");\n", "    asm volatile(\"griddepcontrol.wait;\" ::: \"memory\");\n" + _X_SLOTS)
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
BND_DBG = 0
BND_U16 = 1   # u stored bf16 (v4 of H160) instead of fp32 (v3)


def _bnd_kernel(ntok, R, RW, KW, U, mode, xcg, u16=1):
    key = (ntok, R, RW, KW, U, mode, xcg, u16, BND_DBG)
    if key not in _bnd_modules:
        opts = ("--std=c++17", "-arch=sm_90", f"-DNTOK={ntok}", f"-DR={R}", f"-DRW={RW}", f"-DKW={KW}", f"-DU={U}",
                "-DHILO=0", "-DOUTF32=0", "-DCOMP=1", "-DCLUSTER=0", "-DFUSE=0", "-DFUSE_MODE=0", f"-DXLD_CG={int(xcg)}",
                f"-DSS_OUT={int(mode == 'ss')}", f"-DX_FOLD={int(mode == 'x')}", f"-DU16={u16}", f"-DDBG={BND_DBG}")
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
    fn = _bnd_kernel(ntok, R, RW, KW, U, mode, int(use_pdl), BND_U16)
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
         "u": torch.empty((T, HIDDEN), dtype=torch.bfloat16 if BND_U16 else torch.float32, device=dev),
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


# ---------------------------------------------------------------------------------------------------------------
# Router consumer of the fold, one token (T = 1): logits[256] = rs * W_r (u + rf v) in fp32 (u, v read as the o kernel
# wrote them; x_pre stays unrounded, as the vendor boundary's fp32 router_input is). One CTA = RN router rows over the
# whole K (no cross-CTA reduction); every sum is in a fixed order.
_BND_ROUTER_SRC = r"""
typedef unsigned short bf16_t;
typedef unsigned int u32;
__device__ __forceinline__ float bf2f(u32 b) { return __uint_as_float(b << 16); }
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float4 ldw(const float* p) {
    float4 r;
    asm volatile("ld.global.nc.L1::no_allocate.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(r.x), "=f"(r.y), "=f"(r.z), "=f"(r.w) : "l"(p));
    return r;
}
__device__ __forceinline__ uint2 ldx(const void* p) {
    uint2 r;
    asm volatile("ld.global.cg.v2.u32 {%0,%1}, [%2];" : "=r"(r.x), "=r"(r.y) : "l"(p));
    return r;
}
extern "C" __global__ void __launch_bounds__(256)
bnd_router(const float* __restrict__ W, const bf16_t* __restrict__ u, const bf16_t* __restrict__ v,
           const float4* __restrict__ slots, float* __restrict__ logits, int ns)
{
    __shared__ float rf_s, rs_s, red[8][RN];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int row0 = blockIdx.x * RN;
    float4 w[RN][8];
#pragma unroll
    for (int r = 0; r < RN; ++r)
#pragma unroll
        for (int c = 0; c < 8; ++c) w[r][c] = ldw(W + (long)(row0 + r) * 8192 + tid * 4 + c * 1024);
    float4 a4 = make_float4(0.f, 0.f, 0.f, 0.f);
    if (warp == 0) {
#pragma unroll 8
        for (int i = lane; i < ns; i += 32) {
            const float4 s4 = __ldcg(slots + i);
            a4.x += s4.x; a4.y += s4.y; a4.z += s4.z; a4.w += s4.w;
        }
    }
    uint2 ux[8], vx[8];
#pragma unroll
    for (int c = 0; c < 8; ++c) { ux[c] = ldx(u + tid * 4 + c * 1024); vx[c] = ldx(v + tid * 4 + c * 1024); }
    if (warp == 0) {
        const float sx = warp_sum(a4.x), sy = warp_sum(a4.y), sz = warp_sum(a4.z), sw = warp_sum(a4.w);
        if (lane == 0) {
            const float rf = rsqrtf(sx / 8192.f + 1e-8f);
            rf_s = rf;
            rs_s = rsqrtf(fmaf(2.f * rf, sz, fmaf(rf * rf, sw, sy)) / 8192.f + 1e-5f);
        }
    }
    __syncthreads();
    const float rf = rf_s;
    float acc[RN];
#pragma unroll
    for (int r = 0; r < RN; ++r) acc[r] = 0.f;
#pragma unroll
    for (int c = 0; c < 8; ++c) {
        const float x0 = fmaf(rf, bf2f(vx[c].x & 0xFFFFu), bf2f(ux[c].x & 0xFFFFu));
        const float x1 = fmaf(rf, bf2f(vx[c].x >> 16), bf2f(ux[c].x >> 16));
        const float x2 = fmaf(rf, bf2f(vx[c].y & 0xFFFFu), bf2f(ux[c].y & 0xFFFFu));
        const float x3 = fmaf(rf, bf2f(vx[c].y >> 16), bf2f(ux[c].y >> 16));
#pragma unroll
        for (int r = 0; r < RN; ++r) {
            acc[r] = fmaf(w[r][c].x, x0, acc[r]); acc[r] = fmaf(w[r][c].y, x1, acc[r]);
            acc[r] = fmaf(w[r][c].z, x2, acc[r]); acc[r] = fmaf(w[r][c].w, x3, acc[r]);
        }
    }
#pragma unroll
    for (int r = 0; r < RN; ++r) {
        const float t = warp_sum(acc[r]);
        if (lane == 0) red[warp][r] = t;
    }
    __syncthreads();
    if (tid < RN) {
        float t = 0.f;
#pragma unroll
        for (int w_ = 0; w_ < 8; ++w_) t += red[w_][tid];
        logits[row0 + tid] = t * rs_s;
    }
}
"""
_bnd_router_fns = {}


def bnd_router(r, state, rn=2):
    """fp32 router logits [1, 256] from the o kernel's u (bf16), v and slots (T = 1)."""
    assert r["f"].shape[0] == 1 and BND_U16
    if rn not in _bnd_router_fns:
        _bnd_router_fns[rn] = cp.RawModule(code=_BND_ROUTER_SRC, options=("--std=c++17", "-arch=sm_90", f"-DRN={rn}")).get_function("bnd_router")
    fn = _bnd_router_fns[rn]
    out = torch.empty((1, N_EXPERTS), dtype=torch.float32, device=r["f"].device)
    p = lambda t: np.uint64(t.data_ptr())
    stream = cp.cuda.ExternalStream(torch.cuda.current_stream().cuda_stream)
    fn((N_EXPERTS // rn,), (256,), (p(state["router"]), p(r["u"]), p(r["v"]), p(r["slots"]), p(out), np.int32(r["ns"])), stream=stream)
    return out


# ---------------------------------------------------------------------------------------------------------------
BND_ON = True
BND_FORCE = False   # tests only: take the fold without the prepare gate
if "_kernel_fn_base" not in globals():
    _kernel_fn_base = kernel_fn
BND_TOKENS = {1}                          # token counts that take the fold
BND_O_PLAN = {1: (8, 2, 1, 8, 2, 1), 8: (8, 1, 1, 8, 2, 1)}
BND_P_PLAN = {1: (8, 1, 1, 8, 4, 1), 8: (8, 1, 1, 8, 4, 1)}
BND_ROUTER_RN = 2


def kernel_fn_bnd(data, state):
    """kernel_fn with the attention boundary folded into the o epilogue and the pooler/router prologues (T in BND_TOKENS)."""
    global _PDL_TOKENS_OK
    cfg = data["config"]
    batch, length, tokens = cfg["batch"], cfg["q_len"], cfg["tokens"]
    if tokens not in BND_TOKENS or not state.get("bnd_ok", {}).get(tokens, BND_FORCE):
        return _kernel_fn_base(data, state)
    _PDL_TOKENS_OK = tokens <= PDL_MAX_TOKENS
    qkv = _dense(data["attn_input"], "qkv_gate", 2304, state)
    window = cfg["window"]
    prefetch = state["prefetch"].get((tokens, bool(window)))
    if prefetch is not None:
        state["side_stream"].wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(state["side_stream"]):
            _l2_prefetch(prefetch, state)
    o = _attention(qkv, data, state)
    r = bnd_o(o, data["stream"], state, BND_O_PLAN[tokens])
    plan = state["moe_plans"].get(_moe_bucket(tokens))
    cplan = _cuda_plan(tokens, state)
    main_stream, side_stream = torch.cuda.current_stream(), state["side_stream"]
    side_stream.wait_stream(main_stream)
    expert_input, stream = bnd_pooler(r, state, BND_P_PLAN[tokens])
    with torch.cuda.stream(side_stream):
        logits = bnd_router(r, state, BND_ROUTER_RN)
        topk_weights, topk_ids = state["routing"](None, logits, TOP_K, True)
        if cplan:
            topk_ids = topk_ids.to(torch.int32).contiguous()
            topk_weights = topk_weights.to(torch.float32).contiguous()
            align = _cuda_moe_route(expert_input, topk_ids, topk_weights, data["local_start"], cplan, state)
        elif plan:
            align = _moe_align(topk_ids, data["local_start"], tokens, plan, state)
        elif state["marlin_side"]:
            align = _marlin_route(topk_ids, data["local_start"], tokens, state)
        else:
            align = None
    if cplan or (not plan and state["marlin_side"]):
        x_normed = _pre_expert_norm(expert_input, state)  # overlaps the router's tail
    main_stream.wait_stream(side_stream)
    if not torch.cuda.is_current_stream_capturing():
        for tensor in (topk_weights, topk_ids, *([v for v in align.values() if torch.is_tensor(v)] if cplan
                                                 else align[:4] if align else ())):
            tensor.record_stream(main_stream)
    if cplan:
        expert_output = _cuda_moe(x_normed, topk_weights, topk_ids, data["local_start"], align, cplan, state)
    elif plan:
        expert_output = _moe_triton(expert_input, topk_weights, topk_ids, data["local_start"], align, plan, state)
    elif state["marlin_side"]:
        expert_output = _experts_marlin_routed(x_normed, topk_weights, align, state)
    else:
        expert_output = _moe_marlin(expert_input, topk_weights, topk_ids, data, state)
    n_un = UNPOOL_SLICE if tokens <= SLICED_UNPOOL_MAX_TOKENS else HIDDEN
    fplan = _fuse_plan(state, "unpooler", n_un, tokens)
    if fplan is not None:
        next_attn_input, stream, _ = _bp_b1_boundary(expert_output, "unpooler", n_un, state, fplan, stream, 2, False)
    else:
        ffn_output = _dense(expert_output, "unpooler", n_un, state)
        next_attn_input, stream = _ffn_boundary(stream, ffn_output, tokens, state)
    return next_attn_input, stream, topk_ids


def _bnd_check(state, weights, tokens, trials=8):
    """The fold at `tokens` vs the production path (vendor boundary + pooler + router) on random inputs of the layer's
    scale: pooled / s2 / logits agree to the bf16 noise class, routing ids identical, replays bitwise identical."""
    global _PDL_TOKENS_OK
    _PDL_TOKENS_OK = tokens <= PDL_MAX_TOKENS
    dev = weights["qkv_gate"].device
    ab = state["attn_boundary"]
    gen = torch.Generator(device=dev).manual_seed(20261102)
    Wp = weights["pooler"].double()
    c = state["bnd"]
    worst = {"pooled": 0.0, "pooled_prod": 0.0, "s2": 0.0, "logits": 0.0}
    for trial in range(trials):
        o = torch.randn((tokens, 1024), generator=gen, device=dev).to(torch.bfloat16)
        stream = torch.randn((tokens, HIDDEN), generator=gen, device=dev)
        f = _dense(o, "o", HIDDEN, state)
        h, s2p, ri = ab(stream, f, branch_dtype=torch.bfloat16, router_dtype=torch.float32)
        pooled_p = _dense(h, "pooler", D_EXPERT, state).float()
        logits_p = _router_fp32(ri, state)
        r = bnd_o(o, stream, state, BND_O_PLAN[tokens])
        pooled_f, s2_f = bnd_pooler(r, state, BND_P_PLAN[tokens])
        logits_f = bnd_router(r, state, BND_ROUTER_RN)
        torch.cuda.synchronize()
        ff = r["f"].float()
        if not bool((r["f"] == f).all()):
            return False
        rf = torch.rsqrt(ff.pow(2).mean(-1, keepdim=True) + 1e-8)
        u = c["c1"] * stream
        if BND_U16:
            u = u.to(torch.bfloat16).float()
        v = (c["c2"] * ff).to(torch.bfloat16).float()
        a_s, b_f = c["a"] * stream, c["b"] * ff
        A, B, C = a_s.pow(2).sum(-1, keepdim=True), (a_s * b_f).sum(-1, keepdim=True), b_f.pow(2).sum(-1, keepdim=True)
        rs = torch.rsqrt((A + 2 * rf * B + rf * rf * C) / 8192 + 1e-5)
        emul = ((u + rf * v).to(torch.bfloat16).double() @ Wp.T) * rs.double()
        s2_e = a_s + rf * b_f
        rel = lambda x, y: float((x.double() - y.double()).norm() / y.double().norm())
        worst["pooled"] = max(worst["pooled"], rel(pooled_f, emul))
        worst["pooled_prod"] = max(worst["pooled_prod"], rel(pooled_f, pooled_p))
        worst["s2"] = max(worst["s2"], rel(s2_f, s2_e))
        worst["logits"] = max(worst["logits"], rel(logits_f, logits_p))
        ids_p = state["routing"](None, logits_p, TOP_K, True)[1].long()
        ids_f = state["routing"](None, logits_f, TOP_K, True)[1].long()
        # judge-style: experts chosen by only one of the two must sit within 5e-3 of the 8th best biased score
        # (the judge's tolerance is 5e-2; production's own noise against the reference is ~1e-3)
        sc = torch.sigmoid(logits_p.double() * 0.1767766952966369) + weights["router_bias"].double()
        eighth = sc.topk(TOP_K, dim=-1).values[:, TOP_K - 1:TOP_K]
        mp = torch.zeros_like(sc, dtype=torch.bool).scatter_(1, ids_p, True)
        mf = torch.zeros_like(sc, dtype=torch.bool).scatter_(1, ids_f, True)
        gap = float(((sc - eighth).abs() * (mp != mf)).max())
        worst["route_gap"] = max(worst.get("route_gap", 0.0), gap)
        worst["route_diff"] = worst.get("route_diff", 0) + int((mp != mf).any(-1).sum())
        if gap > 5e-3:
            _log(f"bnd T={tokens}: routing gap {gap:.1e} on trial {trial}")
            return False
        r2 = bnd_o(o, stream, state, BND_O_PLAN[tokens])
        pooled2, s22 = bnd_pooler(r2, state, BND_P_PLAN[tokens])
        logits2 = bnd_router(r2, state, BND_ROUTER_RN)
        torch.cuda.synchronize()
        if not (bool((pooled2 == pooled_f).all()) and bool((s22 == s2_f).all()) and bool((logits2 == logits_f).all())):
            _log(f"bnd T={tokens}: replay not bitwise identical")
            return False
    ok = worst["pooled"] < 3e-3 and worst["pooled_prod"] < 6e-3 and worst["s2"] < 1e-6 and worst["logits"] < 6e-3
    _log(f"bnd T={tokens}: pooled vs emulation {worst['pooled']:.2e}, vs production {worst['pooled_prod']:.2e}, "
         f"s2 {worst['s2']:.1e}, logits vs production {worst['logits']:.2e}, routing differs on {worst['route_diff']}/{trials * tokens} "
         f"tokens (gap {worst['route_gap']:.1e}) -> {'on' if ok else 'OFF'}")
    return ok


def _bnd_setup(state, weights, t0):
    """Boundary-1 fold (H160-H163): per token count, on only after _bnd_check passes; any failure leaves production."""
    state["bnd_ok"] = {}
    if not BND_ON or cp is None or not state.get("use_bp_b1") or _pdl_launcher() is None:
        return
    try:
        state["bnd"] = bnd_consts(weights)
        for tokens in sorted(BND_TOKENS):
            state["bnd_ok"][tokens] = _bnd_check(state, weights, tokens)
    except Exception as exc:  # noqa: BLE001
        _log(f"bnd setup failed: {type(exc).__name__}: {str(exc)[:300]}")
        state["bnd_ok"] = {}
    torch.cuda.synchronize()
    _log(f"bnd fold {state['bnd_ok']} {time.time() - t0:.1f}s")
