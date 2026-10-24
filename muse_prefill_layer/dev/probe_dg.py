"""Time the DG path's components. flock /tmp/okc_gpu.lock python muse_prefill_layer/dev/probe_dg.py T"""
import importlib.util, os, sys
here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, here)
import torch, triton
def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec); sys.modules[name] = m; spec.loader.exec_module(m); return m
reference = load(os.path.join(here, "reference.py"), "reference")
sub = load(os.path.join(here, "submission.py"), "submission")
sub.BENCH = False
T = int(sys.argv[1]) if len(sys.argv) > 1 else 16384
weights = reference.generate_weights(reference.WEIGHTS_SEED, device="cuda")
state = sub.prepare(weights); tb = state["tbank"]; dev = "cuda"
flush = torch.empty(512 << 20, dtype=torch.uint8, device=dev)
gen = torch.Generator(device=dev).manual_seed(7)
pop = torch.randn((256,), generator=gen, device=dev) * 0.8; pop[:32] += 0.7
lid = (torch.randn((T, 256), generator=gen, device=dev) + pop).topk(8, dim=-1).indices.to(torch.int32)
tw = torch.rand((T, 8), generator=gen, device=dev) + 0.1; tw = tw / tw.sum(-1, keepdim=True)
x = torch.randn((T, 4096), generator=gen, device=dev).to(torch.bfloat16)
zero = torch.zeros((1,), dtype=torch.int32, device=dev)
cap = T * 8
order, off, slot = sub._route_prep_triton(lid, zero, tb)
w13 = torch.empty((32, 8192, 4096), dtype=torch.bfloat16, device=dev); w2 = torch.empty((32, 4096, 4096), dtype=torch.bfloat16, device=dev)
B = lambda f: sub._bench_us(f, flush)
for bn, kb, nw in eval(os.environ.get("DQ", "[(64,128,4),(32,256,4),(64,256,8),(128,128,8),(16,512,4)]")):
    def dq():
        sub._dequant_kernel[(32 * 8192 // bn, 4096 // kb)](tb["w13_v4"].view(torch.int32), tb["w13_sf"], w13, K=4096, BN=bn, KB=kb, EMU=False, num_warps=nw)
    try:
        us = B(dq); print(f"dequant w13 BN={bn} KB={kb} w={nw}: {us:.0f}us {(2*32*8192*4096 + 32*8192*2048*1.06)/us/1e6:.0f} GB/s", flush=True)
    except Exception as exc:
        print(f"dequant {bn},{kb},{nw} FAIL {type(exc).__name__}", flush=True)
a = torch.empty((cap, 4096), dtype=torch.bfloat16, device=dev); inv = torch.empty((cap,), dtype=torch.int32, device=dev)
for br, bc, nw in eval(os.environ.get("GA", "[(16,1024,4),(1,4096,4),(4,1024,4),(2,2048,4)]")):
    g = lambda: sub._gather_kernel[(triton.cdiv(cap, br), 4096 // bc)](x, order, off, a, inv, K=4096, NUM_E=32, TOPK=8, BR=br, BC=bc, num_warps=nw)
    print(f"gather {br},{bc},{nw}: {B(g):.0f}us", flush=True)
g(); ends = off[1:]
sub._dequant_kernel[(32 * 8192 // 64, 32)](tb["w13_v4"].view(torch.int32), tb["w13_sf"], w13, K=4096, BN=64, KB=128, EMU=False, num_warps=4)
sub._dequant_kernel[(32 * 4096 // 64, 32)](tb["w2_v4"].view(torch.int32), tb["w2_sf"], w2, K=4096, BN=64, KB=128, EMU=False, num_warps=4)
R = int(off[32])
print(f"R={R} gm1 {B(lambda: torch._grouped_mm(a, w13.transpose(1, 2), offs=ends)):.0f}us", flush=True)
h = torch._grouped_mm(a, w13.transpose(1, 2), offs=ends)
inter = torch.empty((cap, 4096), dtype=torch.bfloat16, device=dev)
for br, bc, nw in eval(os.environ.get("SI", "[(16,1024,4),(1,4096,4),(2,2048,4),(4,1024,4),(8,512,4),(4,2048,8)]")):
    s = lambda: sub._silu_kernel[(triton.cdiv(cap, br), 4096 // bc)](h, tb["w13_gs"], off, inter, N=4096, NUM_E=32, BR=br, BC=bc, num_warps=nw)
    print(f"silu {br},{bc},{nw}: {B(s):.0f}us", flush=True)
s()
print(f"gm2 {B(lambda: torch._grouped_mm(inter, w2.transpose(1, 2), offs=ends)):.0f}us", flush=True)
y = torch._grouped_mm(inter, w2.transpose(1, 2), offs=ends)
out = torch.empty((T, 4096), dtype=torch.bfloat16, device=dev)
f = lambda: sub._finalize_kernel[(T,)](y, inv, slot, tw, tb["w2_gs"], state["post_expert_w"], out, 1e-8, H=4096, TOPK=8, num_warps=8)
print(f"finalize {B(f):.0f}us prep {B(lambda: sub._route_prep_triton(lid, zero, tb)):.0f}us", flush=True)
print(f"total DG {B(lambda: sub._experts_dg(x, tw, lid, zero, state)):.0f}us", flush=True)
