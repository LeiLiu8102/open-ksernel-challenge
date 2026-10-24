"""Interpreter checks of E03's new kernels (run inside okc-interp):
docker run --rm -v "$PWD:/work" -w /work okc-interp python muse_decode_layer/dev/interp_e03.py"""
import sys
sys.path.insert(0, "/work/tools/interp"); sys.path.insert(0, "/work/muse_decode_layer")
import run_check as rc
sys.meta_path.insert(0, rc._StubFinder()); rc._patch_cuda(); rc._patch_interpreter_bf16_dot()
import torch
sub = rc._load("/work/muse_decode_layer/submission.py", "submission")

dev = "cpu"
inv_freq = 1.0 / (sub.ROPE_THETA ** (torch.arange(0, 64, 2, dtype=torch.float) / 64))
freqs = torch.outer(torch.arange(1 << 14, dtype=torch.float), inv_freq)
state = {"cos_sin": torch.cat((freqs.cos(), freqs.sin()), -1).contiguous(),
         "bd_counters": torch.zeros(4096, dtype=torch.int32),
         "pre_expert_gain": (1 + 0.1 * torch.randn(4096)).float()}


def rms(x, eps=1e-5):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)


def ref_attention(qkv, q8, data):
    cfg = data["config"]
    B, page, window = cfg["batch"], cfg["page_size"], cfg["window"]
    kc = data["k_cache"].view(-1, 2, 64).float() * data["k_scale"]
    vc = data["v_cache"].view(-1, 2, 64).float() * data["v_scale"]
    out = torch.empty(B, 16, 64)
    for b in range(B):
        seq = int(data["cache_seqlens"][b])
        lo = max(seq - window, 0) if window else 0
        t = torch.arange(lo, seq)
        rows = data["page_table"][b].long()[t // page] * page + t % page
        K, V = kc[rows], vc[rows]
        for h in range(16):
            s = (K[:, h // 8] @ q8[b, h].float()) * cfg["sm_scale"] * cfg["qk_scale_factor"]
            out[b, h] = torch.softmax(s, 0) @ V[:, h // 8]
    gate = qkv[:, 1280:].float().view(B, 16, 64)
    return (rms(out) * torch.sigmoid(gate)).reshape(B, 1024)


bad = 0
gen = torch.Generator().manual_seed(0)
for B, sliding, ctx, page, kv, plan in ((2, False, 300, 1, 1.0, (3, 64, 4, 3)), (3, True, 2500, 1, 0.015625, (2, 64, 4, 3)),
                                        (2, False, 700, 1, 0.015625, (5, 64, 4, 3, True)), (1, True, 3000, 1, 1.0, (7, 64, 4, 3, True)),
                                        (2, False, 200, 64, 1.0, (1, 64, 4, 3)), (1, True, 100, 64, 1.0, (4, 64, 4, 3))):
    data = sub._gen_layer_data(B, 1, sliding, gen, dev, ctx=ctx, page=page, kv_scale=kv)
    qkv = (torch.randn((B, 2304), generator=gen) * 2).to(torch.bfloat16)
    for rep in range(2):  # twice: the split counters must reset
        o = sub._attn_bd(qkv, data, state, plan)
    q8 = sub._attn_glue_triton(qkv, data, state)
    ref = ref_attention(qkv, q8, data)
    err = float((o.float() - ref).norm() / ref.norm())
    ok = err < 2e-2 and int(state["bd_counters"].abs().sum()) == 0
    bad += not ok
    print(f"{'PASS' if ok else 'FAIL'} bd B{B} {'sliding' if sliding else 'full'} ctx{ctx} page{page} kv{kv} {plan}: err {err:.2e}", flush=True)

ids = torch.randint(0, 256, (5, 8), dtype=torch.int32)
start = torch.tensor([224], dtype=torch.int32)
loc = torch.empty_like(ids)
sub._local_ids_kernel[(1,)](ids, start, loc, 40, BLOCK=1024)
l2 = (ids.long() - 224) % 256
want = torch.where(l2 < 32, l2, -1).int()
ok = torch.equal(loc, want); bad += not ok
print(f"{'PASS' if ok else 'FAIL'} local ids", flush=True)

x = torch.randn(3, 4096).to(torch.bfloat16)
out = torch.empty_like(x)
sub._rmsnorm_rows_kernel[(3,)](x, state["pre_expert_gain"], out, N=4096, EPS=1e-5)
ref = rms(x.float()) * state["pre_expert_gain"]
err = float((out.float() - ref).norm() / ref.norm()); ok = err < 1e-2; bad += not ok
print(f"{'PASS' if ok else 'FAIL'} rmsnorm rows err {err:.2e}", flush=True)
print("all ok" if not bad else f"{bad} FAILED")
