"""Run one v4 GEMM config once at T tokens (for ncu / SASS dumps).
python muse_prefill_layer/dev/one_gemm.py T which 'cfg'"""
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
T, which, cfg = int(sys.argv[1]), sys.argv[2], eval(sys.argv[3])
weights = reference.generate_weights(reference.WEIGHTS_SEED, device="cuda")
state = sub.prepare(weights); tb = state["tbank"]
gen = torch.Generator(device="cuda").manual_seed(7)
pop = torch.randn((256,), generator=gen, device="cuda") * 0.8; pop[:32] += 0.7
lid = (torch.randn((T, 256), generator=gen, device="cuda") + pop).topk(8, dim=-1).indices.to(torch.int32)
x = torch.randn((T, 4096), generator=gen, device="cuda").to(torch.bfloat16)
order, off, slot = sub._route_prep(lid, tb)
out = torch.empty((T * 8, 4096), dtype=torch.bfloat16, device="cuda")
a = x if which == "w13" else torch.randn((T * 8, 4096), device="cuda").to(torch.bfloat16)
for _ in range(2):
    k = sub._moe_gemm(a, tb, which, order, off, out, cfg)
torch.cuda.synchronize()
os.makedirs("h100_out", exist_ok=True)
open("h100_out/kernel.cubin", "wb").write(k.asm["cubin"])
open("h100_out/kernel.ttgir", "w").write(k.asm["ttgir"])
print("done", sub._kinfo(k))
