"""D14 step 1: own Triton kernel for the attention boundary (post-norm + gated residual + pre-FFN norm,
optionally the FP32 router copy) vs the vendor FusedPostNormResidualPreNorm (a 16-CTA cluster JIT kernel).

A row is split over P CTAs; P > 1 synchronises the two row reductions through a global arrival counter
(co-resident grid, like the merged MoE kernel). Exactness vs the vendor, isolated cold-L2 timing per
(T, P), then whole-layer paired A/B with the best P.

    OKC_WS=decode-d14 tools/h100/run.sh --lock python muse_decode_layer/dev/probe_attnb.py [d1s d1f v1s d16s d32s]
"""
import importlib.util
import statistics
import sys

import torch
import triton
import triton.language as tl

sys.path.insert(0, "muse_decode_layer")


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


@triton.jit
def _attnb_kernel(s_ptr, f_ptr, a_ptr, b_ptr, g_ptr, wn_ptr, out_s_ptr, out_h_ptr, out_r_ptr, part_ptr, cnt_ptr,
                  P: tl.constexpr, BLOCK: tl.constexpr, HAS_ROUTER: tl.constexpr, GATE: tl.constexpr):
    """Row t, slice p: nb = bf16(f * rsqrt(mean f^2 + 1e-8)); s2 = alpha * s + beta * nb (fp32 out);
    h = bf16(s2 * rsqrt(mean s2^2 + 1e-5) * wn); r = the fp32 value before rounding. GATE: alpha/beta from the bf16 gate in-kernel."""
    t = tl.program_id(0)
    p = tl.program_id(1)
    c = p * BLOCK + tl.arange(0, BLOCK)
    f = tl.load(f_ptr + t * 8192 + c).to(tl.float32)
    ss = tl.sum(f * f, 0)
    if P > 1:
        tl.store(part_ptr + (t * 2 + 0) * P + p, ss)
        tl.atomic_add(cnt_ptr + t * 4 + 0, 1)
        k = tl.atomic_add(cnt_ptr + t * 4 + 0, 0)
        while k < P:
            k = tl.atomic_add(cnt_ptr + t * 4 + 0, 0)
        ss = tl.sum(tl.load(part_ptr + (t * 2 + 0) * P + tl.arange(0, P), volatile=True), 0)
    rf = tl.rsqrt(ss / 8192.0 + 1e-8)
    nb = (f * rf).to(tl.bfloat16).to(tl.float32)
    s = tl.load(s_ptr + t * 8192 + c)
    if GATE:
        w = tl.load(g_ptr + c).to(tl.float32) / 0.3
        beta = tl.sigmoid(w)
        alpha = tl.sqrt(tl.maximum(tl.sigmoid(-w) * (1.0 + beta), 1e-3))
    else:
        alpha = tl.load(a_ptr + c)
        beta = tl.load(b_ptr + c)
    s2 = alpha * s + beta * nb
    tl.store(out_s_ptr + t * 8192 + c, s2)
    ss2 = tl.sum(s2 * s2, 0)
    if P > 1:
        tl.store(part_ptr + (t * 2 + 1) * P + p, ss2)
        tl.atomic_add(cnt_ptr + t * 4 + 1, 1)
        k2 = tl.atomic_add(cnt_ptr + t * 4 + 1, 0)
        while k2 < P:
            k2 = tl.atomic_add(cnt_ptr + t * 4 + 1, 0)
        ss2 = tl.sum(tl.load(part_ptr + (t * 2 + 1) * P + tl.arange(0, P), volatile=True), 0)
    rs = tl.rsqrt(ss2 / 8192.0 + 1e-5)
    hf = s2 * rs * tl.load(wn_ptr + c).to(tl.float32)
    tl.store(out_h_ptr + t * 8192 + c, hf.to(tl.bfloat16))
    if HAS_ROUTER:  # the vendor JIT kernel hands the router the unrounded fp32 value
        tl.store(out_r_ptr + t * 8192 + c, hf)
    if P > 1:
        done = tl.atomic_add(cnt_ptr + t * 4 + 2, 1)
        if done == P - 1:
            tl.atomic_xchg(cnt_ptr + t * 4 + 0, 0)
            tl.atomic_xchg(cnt_ptr + t * 4 + 1, 0)
            tl.atomic_xchg(cnt_ptr + t * 4 + 2, 0)


class AttnBoundary:
    """Drop-in for state["attn_boundary"]: (stream fp32 [T, 8192], branch bf16) -> (h bf16, new stream fp32, router fp32|None)."""

    def __init__(self, vendor, device, plan, gate_mode=0):
        vendor._ensure_cached_weights(torch.bfloat16)
        self.alpha, self.beta = vendor._cc_alpha.contiguous(), vendor._cc_beta.contiguous()
        self.wn = vendor._cc_pre_weight.contiguous()
        self.gate = vendor._residual_add.gate.detach().reshape(-1).contiguous()
        assert self.wn.dtype == torch.bfloat16 and self.wn.numel() == 8192 and self.alpha.numel() == 8192
        self.part = torch.zeros(256 * 2 * 16, dtype=torch.float32, device=device)
        self.cnt = torch.zeros(256 * 4, dtype=torch.int32, device=device)
        self.plan = plan          # tokens -> P
        self.gate_mode = gate_mode

    def __call__(self, stream, branch, branch_dtype=torch.bfloat16, router_dtype=None):
        T = branch.shape[0]
        P = self.plan(T)
        h = torch.empty((T, 8192), dtype=torch.bfloat16, device=branch.device)
        s2 = torch.empty((T, 8192), dtype=torch.float32, device=branch.device)
        r = torch.empty((T, 8192), dtype=torch.float32, device=branch.device) if router_dtype is not None else h
        block = 8192 // P
        _attnb_kernel[(T, P)](stream, branch, self.alpha, self.beta, self.gate, self.wn, s2, h, r, self.part, self.cnt,
                              P=P, BLOCK=block, HAS_ROUTER=router_dtype is not None, GATE=self.gate_mode,
                              num_warps=max(1, min(32, block // 256)))
        return h, s2, (r if router_dtype is not None else None)


if __name__ == "__main__":
    ref = load("muse_decode_layer/reference.py", "reference")
    sub = load("muse_decode_layer/submission.py", "submission")
    sub.TUNE_DENSE = False
    weights = ref.generate_weights(ref.WEIGHTS_SEED)
    state = sub.prepare(weights)
    dev = torch.device("cuda")
    vendor = state["attn_boundary"]
    flush = torch.ones(64 << 20, dtype=torch.int32, device=dev)
    fo = torch.empty((), dtype=torch.int64, device=dev)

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

    def replay(g):
        torch.sum(flush, 0, out=fo)
        a, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record(); g.replay(); e.record()
        torch.cuda.synchronize()
        return 1000 * a.elapsed_time(e)

    empty = statistics.median(replay(graph(lambda: flush[:1].add_(0))) for _ in range(30))
    rel = lambda a, b: float((a.float() - b.float()).norm() / b.float().norm().clamp(min=1e-12))
    gen = torch.Generator(device=dev).manual_seed(5)
    best_p = {}
    for T in (1, 8, 16, 32, 128, 256):
        stream = (torch.randn((T, 8192), generator=gen, device=dev) * 2 + 0.3).contiguous()
        branch = (torch.randn((T, 8192), generator=gen, device=dev) * 3).to(torch.bfloat16)
        router = torch.float32 if T <= 8 else None
        h0, s0, r0 = vendor(stream, branch, branch_dtype=torch.bfloat16, router_dtype=router)
        variants = {"vendor": lambda: vendor(stream, branch, branch_dtype=torch.bfloat16, router_dtype=router)}
        errs = []
        for gate_mode in (0, 1):
            for P in (1, 2, 4, 8, 16):
                if T * P > 1024:
                    continue
                ab = AttnBoundary(vendor, dev, (lambda P=P: (lambda t: P))(), gate_mode)
                h1, s1, r1 = ab(stream, branch, branch_dtype=torch.bfloat16, router_dtype=router)
                torch.cuda.synchronize()
                e = max(rel(h1, h0), rel(s1, s0), rel(r1, r0) if router else 0.0)
                bits = int((h1.view(torch.int16) != h0.view(torch.int16)).sum()) + int((s1 != s0).sum())
                errs.append(f"g{gate_mode}P{P}:{e:.1e}/{bits}")
                if e < 1e-3:
                    variants[f"g{gate_mode}P{P}"] = (lambda ab=ab: lambda: ab(stream, branch, branch_dtype=torch.bfloat16, router_dtype=router))()
        print(f"T{T} err/mismatches vs vendor: " + " ".join(errs), flush=True)
        graphs = {k: graph(fn) for k, fn in variants.items()}
        times = {k: [] for k in graphs}
        for i in range(30):
            order = list(graphs) if i % 2 == 0 else list(graphs)[::-1]
            for k in order:
                times[k].append(replay(graphs[k]) - empty)
        med = {k: statistics.median(v) for k, v in times.items()}
        print(f"T{T} us: " + " ".join(f"{k}={v:.2f}" for k, v in med.items()), flush=True)
        own = {k: v for k, v in med.items() if k != "vendor"}
        if own:
            k = min(own, key=own.get)
            best_p[T] = (k, round(own[k], 2), round(med["vendor"], 2))
        del graphs
    print("BEST per T (variant, us, vendor us):", best_p, flush=True)

    # whole-layer paired A/B with the best variant per bucket
    def plan_for(T):
        key = 1 if T == 1 else 8 if T <= 8 else 16 if T <= 16 else 32 if T <= 32 else 128 if T <= 128 else 256
        return int(best_p[key][0].split("P")[1])
    gate_mode = {key: int(v[0][1]) for key, v in best_p.items()}
    own_ab = {key: AttnBoundary(vendor, dev, plan_for, gate_mode[key]) for key in best_p}
    for name in sys.argv[1:] or ["d1s", "d1f", "v1s", "d16s", "d32s"]:
        b = {"1": 1, "16": 16, "32": 32}[name[1:-1]]
        case = dict(batch=b, ctx=80000, layer="sliding" if name[-1] == "s" else "full", page=1, dist="soft",
                    q_len=8 if name[0] == "v" else 1, spread="agentic" if b > 1 else "fixed")
        case.update(ref.case_fields({**case, "seed": 11}, weights))
        data = ref.generate_input(**case, seed=11)
        T = b * case["q_len"]
        key = 1 if T == 1 else 8 if T <= 8 else 16 if T <= 16 else 32 if T <= 32 else 128 if T <= 128 else 256
        if key not in own_ab:
            print(f"{name} T{T}: no exact own variant, skipped", flush=True)
            continue
        graphs = {}
        state["attn_boundary"] = vendor
        graphs["vendor"] = graph(lambda: sub.kernel_fn(data, state))
        state["attn_boundary"] = own_ab[key]
        graphs["own"] = graph(lambda: sub.kernel_fn(data, state))
        state["attn_boundary"] = vendor
        out_v = sub.kernel_fn(data, state)
        state["attn_boundary"] = own_ab[key]
        out_o = sub.kernel_fn(data, state)
        state["attn_boundary"] = vendor
        torch.cuda.synchronize()
        err = max(rel(out_o[0], out_v[0]), rel(out_o[1], out_v[1]))
        times = {v: [] for v in graphs}
        for i in range(24):
            order = list(graphs) if i % 2 == 0 else list(graphs)[::-1]
            for v in order:
                times[v].append(replay(graphs[v]) - empty)
        print(f"{name} T{T} P{plan_for(T)}: " + " ".join(f"{v}={statistics.median(t):.1f}" for v, t in times.items())
              + f" layer err {err:.1e}", flush=True)
        del graphs, data
        torch.cuda.empty_cache()
