"""H111 debug: instrument gs2's spin-wait with a bail-out + diagnostic dump after 2M spins (~128 ms),
so a stuck CTA reports (e, chunk, observed dep value, need) instead of hanging forever. Reproduces the
T8 hang found by h111_probe2.py (T1 active=2 OK, T8 active=10/routes=17 hangs during the warmup launch).
    OKC_WS=decode-h111f tools/h100/run.sh --lock python muse_decode_layer/dev/h111_probe4.py"""
import importlib.util
import sys

import numpy as np
import torch

sys.path.insert(0, "muse_decode_layer")


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


ref = load("muse_decode_layer/reference.py", "reference")
sub = load("muse_decode_layer/dev/h111_wip.py", "submission")
sub.BENCH_D19 = sub.CALIB_ROUTING = False
state = sub.prepare(ref.generate_weights(ref.WEIGHTS_SEED))
mw = state["mw"]
dev = "cuda"
import cupy as cp  # noqa: E402

src = sub.CUDA_SRC
anchor = "typedef unsigned short u16;"
assert src.count(anchor) == 1
src = src.replace(anchor, anchor + "\n__device__ int g_diag[1024];", 1)
old = 'while (ld_acquire(dep) < need) asm volatile("nanosleep.u32 64;");'
assert src.count(old) == 1, src.count(old)
new = """{
      int spins = 0;
      while (ld_acquire(dep) < need) {
        asm volatile("nanosleep.u32 64;");
        if (++spins > 2000000) {
          if (tid == 0) {
            g_diag[blockIdx.x * 4 + 0] = e;
            g_diag[blockIdx.x * 4 + 1] = chunk;
            g_diag[blockIdx.x * 4 + 2] = ld_acquire(dep);
            g_diag[blockIdx.x * 4 + 3] = need;
          }
          break;
        }
      }
    }"""
src = src.replace(old, new, 1)
old2 = "item_prefix(c, TM, 64, lane, nch, items, pre, total);"
assert src.count(old2) == 1
new2 = old2 + """
  if (blockIdx.x == 0) {
    g_diag[600 + lane * 5 + 0] = c;
    g_diag[600 + lane * 5 + 1] = nch;
    g_diag[600 + lane * 5 + 2] = items;
    g_diag[600 + lane * 5 + 3] = pre;
    if (lane == 0) g_diag[600 + 32 * 5] = total;
  }"""
src = src.replace(old2, new2, 1)

mod = cp.RawModule(code=src, options=("--std=c++17", "-DXLD_CG=0", "-DD19_ONLY", "-DD19_NT=1", "-DD19_R=1",
                                       "-DMOE_G1ONLY=1"))
f_g1, f_s2 = mod.get_function("gm_n1_r1"), mod.get_function("gs2_n1")
S2_SMEM = 131072 + 16384 + 2 * 8 * 1040 + 64
f_s2.max_dynamic_shared_size_bytes = S2_SMEM
G1_SMEM = sub._smem_bytes(("b", 1, 1, 1))
p = lambda t: np.uint64(t.data_ptr())  # noqa: E731
sms = mw["sms"]
diag_ptr = mod.get_global("g_diag")


def launch(fn, grid, args, smem):
    with cp.cuda.ExternalStream(torch.cuda.current_stream().cuda_stream):
        fn((grid,), (128,), args, shared_mem=smem)


def calib(batch, q_len, seed):
    gen = torch.Generator(device=dev).manual_seed(7800 + seed)
    data = sub._gen_layer_data(batch, q_len, True, gen, dev)
    stream = sub._calib_stream(batch, q_len, gen, dev)
    data["stream"] = stream
    data["attn_input"] = (stream * torch.rsqrt(stream.pow(2).mean(-1, keepdim=True) + sub.RMS_EPS)).to(torch.bfloat16)
    ids = sub.kernel_fn(data, state)[2].to(torch.int32).contiguous()
    pairs = torch.bincount((ids.long() // 32).flatten(), minlength=8)
    start = 32 * int(pairs.argmax())
    return ids, torch.tensor([start], dtype=torch.int32, device=dev), sub._route_stats(ids, start)


batch, q_len = 1, 8
ids, start, st = calib(batch, q_len, 0)
m = ids.shape[0]
print(f"m={m} active={st['active']} routes={st['routes']}", flush=True)
x = torch.randn((m, 4096), device=dev)
x = (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-5)).to(torch.bfloat16)
w = torch.rand((m, 8), device=dev) + 0.1
w = (w / w.sum(-1, keepdim=True)).float().contiguous()
maxch = (m + 7) // 8
b = sub._alloc(m, dev, 2 * 32 * maxch)
inp = (x, ids, w, start)

diag = cp.ndarray((1024,), dtype=cp.int32, memptr=diag_ptr)
diag.fill(0)

s_a, s_b = torch.cuda.Stream(), torch.cuda.Stream()
sub._launch_route(mw, inp, b)
main = torch.cuda.current_stream()
s_a.wait_stream(main); s_b.wait_stream(main)
with torch.cuda.stream(s_b):
    launch(f_s2, sms, (p(mw["w2q"]), p(mw["w2s"]), p(mw["g2"]), p(b["inter"]), p(b["cnt"]), p(b["lst"]),
                       np.int32(m), p(b["y"]), p(b["ss"]), p(mw["nw1"]), p(b["done"]), np.int32(maxch),
                       np.int32(128)), S2_SMEM)
g1bps = 2
with torch.cuda.stream(s_a):
    launch(f_g1, sms * g1bps, (p(mw["w13q"]), p(mw["w13s"]), p(mw["g13"]), p(mw["w2q"]), p(mw["w2s"]),
                               p(mw["g2"]), p(x), p(b["cnt"]), p(b["lst"]), np.int32(m), p(b["inter"]),
                               p(b["y"]), p(b["ss"]), p(mw["nw1"]), p(b["done"]), np.int32(maxch), p(ids),
                               p(w), p(start), p(b["pos"]), p(b["out"])), G1_SMEM)
main.wait_stream(s_a); main.wait_stream(s_b)
torch.cuda.synchronize()
print("both streams finished (no hang with the bail-out patch)", flush=True)

diag_host = diag.get()
stuck = [(i // 4, diag_host[i], diag_host[i + 1], diag_host[i + 2], diag_host[i + 3])
         for i in range(0, 1024, 4) if diag_host[i + 3] != 0]
print(f"CTAs that hit the 2M-spin bail-out: {len(stuck)}", flush=True)
for cta, e, chunk, got, need in stuck[:20]:
    print(f"  CTA {cta}: e={e} chunk={chunk} dep_value={got} need={need}", flush=True)
done_snap = b["done"][: 32 * maxch].cpu().numpy()
print("done[:32*maxch]:", list(enumerate(done_snap.tolist())), flush=True)
print("total (gs2, CTA0):", int(diag_host[600 + 32 * 5]), flush=True)
for lane in range(32):
    c_, nch_, items_, pre_ = diag_host[600 + lane * 5: 600 + lane * 5 + 4]
    if c_ != 0 or items_ != 0:
        print(f"  lane {lane}: c(route count)={c_} nch={nch_} items={items_} pre={pre_}", flush=True)
