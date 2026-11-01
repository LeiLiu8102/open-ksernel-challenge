"""H119 diagnosis: nsys per-kernel timeline of d1s (T1) for h118_integrate.py (green MoE) vs
h100_compose.py (baseline), to see WHERE the full-layer regression's extra time goes (the green
kernels themselves running slower in-layer, a stall around them, or something else in the chain).
    OKC_WS=decode-h119 tools/h100/run.sh --lock python muse_decode_layer/dev/h119_profile.py [green|base]"""
import csv
import importlib.util
import io
import subprocess
import sys
from pathlib import Path

OUT = Path("h100_out/h119")


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


def child(which):
    import torch
    sys.path.insert(0, "muse_decode_layer")
    ref = load("muse_decode_layer/reference.py", "reference")
    fname = "muse_decode_layer/dev/h118_integrate.py" if which == "green" else "muse_decode_layer/dev/h100_compose.py"
    sub = load(fname, "submission")
    sub.BENCH_D19 = sub.CALIB_ROUTING = False
    state = sub.prepare(ref.generate_weights(ref.WEIGHTS_SEED))
    flush = torch.empty(512 << 20, dtype=torch.uint8, device="cuda")
    data = ref.generate_input(batch=1, ctx=80000, layer="sliding", page=1, dist="soft", q_len=1,
                               spread="fixed", seed=11)
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        sub.kernel_fn(data, state); sub.kernel_fn(data, state)
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        sub.kernel_fn(data, state)
    torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStart()
    for _ in range(8):
        flush.zero_()
        torch.cuda.nvtx.range_push("d1s")
        g.replay()
        torch.cuda.synchronize()
        torch.cuda.nvtx.range_pop()
    torch.cuda.cudart().cudaProfilerStop()


def main(which):
    OUT.mkdir(parents=True, exist_ok=True)
    rep = OUT / f"tl_{which}"
    subprocess.run(["nsys", "profile", "--capture-range=cudaProfilerApi", "--cuda-graph-trace=node", "-t", "cuda,nvtx",
                    "-o", str(rep), "--force-overwrite", "true", sys.executable, __file__, "--child", which],
                   stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, check=False)
    r = subprocess.run(["nsys", "stats", "--force-export=true", "--report", "cuda_gpu_trace", "--format", "csv",
                        "--output", "-", str(rep) + ".nsys-rep"], capture_output=True, text=True)
    lines = [ln for ln in r.stdout.splitlines() if ln.count(",") > 5]
    rows = list(csv.DictReader(io.StringIO("\n".join(lines))))
    ks = [x for x in rows if x.get("Name") and not x["Name"].startswith("[CUDA mem")]
    ks.sort(key=lambda x: int(x["Start (ns)"]))
    reps, cur = [], []
    for k in ks:
        if ("Fill" in k["Name"] or "fill" in k["Name"]) and int(k["Duration (ns)"]) > 50000:
            if cur:
                reps.append(cur)
            cur = []
            continue
        cur.append(k)
    if cur:
        reps.append(cur)
    reps = reps[1:] if len(reps) > 1 else reps   # drop the first (often includes warmup tail)
    rep = reps[len(reps) // 2] if reps else []
    print(f"=== {which}: one replay, {len(rep)} kernels ===", flush=True)
    t0 = int(rep[0]["Start (ns)"]) if rep else 0
    prev_end = t0
    total = 0
    for k in rep:
        st, du = int(k["Start (ns)"]), int(k["Duration (ns)"])
        gap = (st - prev_end) / 1000.0
        name = k["Name"][:60]
        print(f"  t={+(st - t0) / 1000.0:7.2f}us dur={du / 1000.0:6.2f}us gap_before={gap:6.2f}us  {name}",
              flush=True)
        prev_end = max(prev_end, st + du)
        total += du
    print(f"  span={ (prev_end - t0)/1000.0:.2f}us sum_kernel_time={total/1000.0:.2f}us", flush=True)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--child":
        child(sys.argv[2])
    else:
        main(sys.argv[1] if len(sys.argv) > 1 else "green")
