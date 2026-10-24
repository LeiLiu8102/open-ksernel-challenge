"""H06: Marlin with SGLang's EP alignment vs a local-only alignment (no expert -1 blocks).
flock /tmp/okc_gpu.lock python muse_prefill_layer/dev/probe_marlin.py 753,3012"""
import importlib.util, os, sys
here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, here)
import torch
def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec); sys.modules[name] = m; spec.loader.exec_module(m); return m
reference = load(os.path.join(here, "reference.py"), "reference")
sub = load(os.path.join(here, "submission.py"), "submission")
sub.BENCH = False
from sglang.kernels.ops.moe.moe_wna16_marlin import moe_wna16_marlin_gemm
from sgl_kernel.scalar_type import scalar_types
weights = reference.generate_weights(reference.WEIGHTS_SEED, device="cuda")
state = sub.prepare(weights); tb = state["tbank"]; dev = "cuda"; bank = state["bank"]
flush = torch.empty(512 << 20, dtype=torch.uint8, device=dev)
gen = torch.Generator(device=dev).manual_seed(7)
pop = torch.randn((256,), generator=gen, device=dev) * 0.8; pop[:32] += 0.7

def local_align(lid, bs):
    order, off, _ = sub._route_prep(lid, tb)
    T8 = lid.numel(); ids, exps = [], []
    offh = off.tolist()
    for e in range(32):
        r = order[offh[e]:offh[e + 1]]
        if len(r) == 0: continue
        pad = (-len(r)) % bs
        ids.append(torch.cat([r, torch.full((pad,), T8, dtype=torch.int32, device=dev)]))
        exps += [e] * ((len(r) + pad) // bs)
    s = torch.cat(ids)
    return s, torch.tensor(exps, dtype=torch.int32, device=dev), torch.tensor([len(s)], dtype=torch.int32, device=dev)

def marlin_with(x, tw, lid, align, bs, atomic=False, fp32red=True):
    sorted_ids, block_experts, n_padded = align
    T, K = x.shape; N = bank["size_n"]
    local_ids = bank["expert_map"][lid].contiguous()
    cache1 = torch.empty((T * 8, 2 * N), dtype=x.dtype, device=dev); cache2 = torch.empty((T * 8, N), dtype=x.dtype, device=dev)
    cache3 = torch.empty((T * 8, K), dtype=x.dtype, device=dev)
    common = dict(moe_block_size=bs, mul_topk_weights=False, is_ep=True, b_q_type=scalar_types.float4_e2m1f, is_k_full=True,
                  use_atomic_add=atomic, use_fp32_reduce=fp32red, is_zp_float=False)
    moe_wna16_marlin_gemm(x, cache1, bank["w13"], None, bank["w13_s"], bank["w13_gs"], None, None, None, bank["workspace"],
                          sorted_ids, block_experts, n_padded, tw, top_k=8, size_m=T, size_n=2 * N, size_k=K, **common)
    sub.silu_and_mul(cache1, cache2, expert_ids=local_ids.view(-1), expert_step=1)
    y = moe_wna16_marlin_gemm(cache2, cache3, bank["w2"], None, bank["w2_s"], bank["w2_gs"], None, None, None, bank["workspace"],
                              sorted_ids, block_experts, n_padded, tw, top_k=1, size_m=T * 8, size_n=K, size_k=N, **common)
    return sub.fused_post_expert_norm_weighted_sum(y.view(T, 8, K), tw, norm_weight=state["post_expert_w"], eps=1e-8,
                                                   weight_first=True, slot_expert_ids=local_ids)

for T in [int(t) for t in sys.argv[1].split(",")]:
    lid = (torch.randn((T, 256), generator=gen, device=dev) + pop).topk(8, dim=-1).indices.to(torch.int32)
    tw = torch.rand((T, 8), generator=gen, device=dev) + 0.1; tw = tw / tw.sum(-1, keepdim=True)
    x = torch.randn((T, 4096), generator=gen, device=dev).to(torch.bfloat16)
    ref_out = sub._experts(x, tw, lid, state)
    print(f"T={T} baseline marlin {sub._bench_us(lambda: sub._experts(x, tw, lid, state), flush):.0f}us", flush=True)
    for bs in (16, 32, 48, 64):
        sg = sub.moe_align_block_size(bank["expert_map"][lid].contiguous(), bs, 256)
        la = local_align(lid, bs)
        for name, al in (("sglang-align", sg), ("local-align", la)):
            for atomic, fr in ((False, True), (True, False)):
                try:
                    out = marlin_with(x, tw, lid, al, bs, atomic, fr)
                    err = sub._rel(out, ref_out)
                    us = sub._bench_us(lambda: marlin_with(x, tw, lid, al, bs, atomic, fr), flush)
                    print(f"  bs={bs} {name} atomic={atomic}: {us:.0f}us diff {err:.1e}", flush=True)
                except Exception as exc:
                    print(f"  bs={bs} {name} atomic={atomic}: FAIL {type(exc).__name__} {str(exc)[:150]}", flush=True)
