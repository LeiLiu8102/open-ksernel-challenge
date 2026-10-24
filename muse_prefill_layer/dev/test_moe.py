"""Interpreter check of the prefill submission's Triton MoE pieces (align kernels, v1 GEMMs).
docker run --rm -v "$PWD:/work" -w /work okc-interp python muse_prefill_layer/dev/test_moe.py [file]"""
import sys, time
sys.path.insert(0, "/work/tools/interp"); sys.path.insert(0, "/work/muse_prefill_layer")
import run_check as rc
sys.meta_path.insert(0, rc._StubFinder()); rc._patch_cuda(); rc._patch_interpreter_bf16_dot()
import torch
path = sys.argv[1] if len(sys.argv) > 1 else "/work/muse_prefill_layer/submission.py"
sub = rc._load(path, "submission")
reference = rc._load("/work/muse_prefill_layer/reference.py", "reference")

def finalize(y, tw, norm_weight=None, eps=1e-8, weight_first=True, slot_expert_ids=None):
    f = y.float() * norm_weight.float()
    f = f * torch.rsqrt(f.pow(2).mean(-1, keepdim=True) + eps)
    live = (slot_expert_ids.reshape(tw.shape) >= 0).unsqueeze(-1)
    return (torch.where(live, f, 0.0) * tw.float().unsqueeze(-1)).sum(1).to(y.dtype)
sub.fused_post_expert_norm_weighted_sum = finalize

g = torch.Generator().manual_seed(0)
# 1) align kernels vs torch
for n_tok, ls in ((3, 0), (40, 32), (300, 224), (700, 96)):
    ids = torch.stack([torch.randperm(256, generator=g)[:8] for _ in range(n_tok)]).to(torch.int32)
    start = torch.tensor([ls], dtype=torch.int32)
    tb = {"ar33": torch.arange(33, dtype=torch.int32)}
    o1, f1, s1 = sub._route_prep_triton(ids, start, tb)
    o2, f2, s2 = sub._route_prep((ids - start) % 256, tb)
    R = int(f2[32])
    key = torch.where(s2.view(-1) >= 0, s2.view(-1), 32)
    ok = (torch.equal(f1, f2) and torch.equal(s1, s2) and torch.equal(torch.sort(o1[:R]).values, torch.sort(o2[:R]).values)
          and bool((key[o1[:R].long()][1:] >= key[o1[:R].long()][:-1]).all()))
    print(f"align T={n_tok} ls={ls} R={R}: {'ok' if ok else 'BAD'}", flush=True)

# 2) v1 GEMMs on real weights, small T, vs FP32 per-token reference
weights = reference.generate_weights(reference.WEIGHTS_SEED, device="cpu")
t0 = time.time()
w13 = torch.stack([sub._repack_v1(weights["w13"][e]) for e in range(32)])
w2 = torch.stack([sub._repack_v1(weights["w2"][e]) for e in range(32)])
tb = {"w13_v1": w13, "w2_v1": w2, "w13_sf": weights["w13_sf"], "w2_sf": weights["w2_sf"],
      "w13_gs": weights["w13_gs"].float(), "w2_gs": weights["w2_gs"].float(),
      "ar33": torch.arange(33, dtype=torch.int32), "sms": 4}
post_w = (1.0 + weights["post_expert_norm"].float()).to(torch.bfloat16)
state = {"tbank": tb, "post_expert_w": post_w}
print(f"repack {time.time()-t0:.1f}s", flush=True)
T = 6
pop = torch.zeros(256); pop[:32] += 3.0
ids = (torch.randn((T, 256), generator=g) + pop).topk(8, dim=-1).indices.to(torch.int32)
tw = torch.rand((T, 8), generator=g) + 0.1; tw = tw / tw.sum(-1, keepdim=True)
x = torch.randn((T, 4096), generator=g).to(torch.bfloat16)
start = torch.tensor([0], dtype=torch.int32)
for cfg1, cfg2 in (((True, 16, 64, 4, 2, 1, 1), (False, 16, 64, 4, 2, 1, 1)),):
    t0 = time.time()
    out = sub._experts_triton(x, tw, ids, start, state, cfg1, cfg2)
    ref = sub._ref_tokens(x, ids, tw, weights, post_w, torch.arange(T))
    print(f"v1 {cfg1} {cfg2}: rel {sub._rel(out, ref):.2e} ({time.time()-t0:.0f}s)", flush=True)
