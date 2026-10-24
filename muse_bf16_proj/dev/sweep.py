"""Broad random plan search for muse_bf16_proj on the H100.

    python muse_bf16_proj/dev/sweep.py <layer> <m> [n_samples] [seed]

Holds the GPU lock for the whole run (compiling launches kernels too), checks each candidate plan,
then times them with bench.Timer (judge-style: cold L2, overhead subtracted, paired against cuBLAS).
"""
import fcntl, importlib.util, json, os, random, sys, time
import torch
sys.path.insert(0, "tools/h100"); sys.path.insert(0, "muse_bf16_proj")
from bench import Timer, LOCK_PATH
import reference

spec = importlib.util.spec_from_file_location("submission", "muse_bf16_proj/submission.py")
sub = importlib.util.module_from_spec(spec); spec.loader.exec_module(sub)
sub.TUNE = False

layer, m = sys.argv[1], int(sys.argv[2])
n_samples = int(sys.argv[3]) if len(sys.argv) > 3 else 150
rng = random.Random(int(sys.argv[4]) if len(sys.argv) > 4 else 0)
n, k = reference.out_features(layer, m), reference.LAYERS[layer][1]
router = layer == "router"
tm = max(16, triton_next := 1 << (m - 1).bit_length()) if m > 1 else 16
tm = min(tm, 256)

def smem(plan):
    kind, bn, bm, bk, sk, nw, ns, red = plan
    return ns * (bn * bk * 2 * (2 if router else 1) + bk * bm * 2)

def valid(plan):
    kind, bn, bm, bk, sk, nw, ns, red = plan
    ctas = (n // bn) * -(-m // bm) * sk
    return (n % bn == 0 and k % (sk * bk) == 0 and k // sk >= bk and smem(plan) <= 225_000
            and 32 <= ctas <= 4096 and not (kind == "t" and bn < 16) and sub._fits(plan, m, n, k))

grid = dict(kind=["p", "q", "t"], bn=[16, 32, 64, 128], bk=[64, 128, 256, 512], sk=[1, 2, 4, 8, 16, 32, 64],
            nw=[2, 4, 8], ns=[2, 3, 4, 5, 6, 8])
plans = set(p for p in sub.PLANS.values() if p and p[2] == tm)
key = (layer, n, sub._bucket(m))
if sub.PLANS.get(key):
    plans.add(sub.PLANS[key])
tries = 0
while len(plans) < n_samples and tries < 100000:
    tries += 1
    sk = rng.choice(grid["sk"])
    plan = (rng.choice(grid["kind"]), rng.choice(grid["bn"]), tm, rng.choice(grid["bk"]), sk,
            rng.choice(grid["nw"]), rng.choice(grid["ns"]), 1 if sk > 1 else 0)
    if valid(plan):
        plans.add(plan)
plans = sorted(plans)

from gpu_lock import gpu_lock
_GPU_LOCK_CONTEXT = gpu_lock("bf16 " + __file__)
_GPU_LOCK_CONTEXT.__enter__()  # strong global reference holds the lock until exit
weights = reference.generate_weights(reference.WEIGHTS_SEED)
state = sub.prepare(weights)
data = reference.generate_input(m, layer, seed=7)
x = data["x"]
ok_plans, t0 = [], time.time()
for plan in plans:  # compile + correctness
    try:
        out = sub._project(x, layer, n, state, plan)
        good, msg = reference.check_implementation(data, out, weights)
        if good:
            ok_plans.append(plan)
        else:
            print("WRONG", plan, msg, flush=True)
    except Exception as e:
        pass
torch.cuda.synchronize()
print(f"{layer} m={m} n={n}: {len(ok_plans)}/{len(plans)} plans compiled+correct in {time.time() - t0:.0f}s", flush=True)

timer = Timer(16)
cublas = lambda: sub._cublas(x, layer, n, state)
results = []
for plan in ok_plans:
    ours, base, speedup = timer.paired(lambda: sub._project(x, layer, n, state, plan), cublas)
    results.append((ours, base, plan))
results.sort()
inc = sub.PLANS.get(key)
inc_t = next((f"{o:.2f}" for o, b, p in results if p == inc), "-")
print(f"cublas {sorted(b for _, b, _ in results)[len(results) // 2]:.2f} us; incumbent {inc} {inc_t}")
for ours, base, plan in results[:8]:
    print(f"  {ours:6.2f} us  {plan}")
os.makedirs("h100_out", exist_ok=True)
with open(f"h100_out/sweep_{layer}_m{m}.json", "w") as f:
    json.dump([(o, b, list(p)) for o, b, p in results], f)
