"""H97: per-kernel timeline of one layer replay (CUDA graph, production S04) at the T<=8 scored shapes (H100):
start/end of every kernel node relative to the replay start, gaps on the critical path, overlap of the side stream.
    OKC_WS=decode-h97 tools/h100/run.sh --lock python muse_decode_layer/dev/h97_timeline.py   (runs nsys on itself)"""
import csv
import importlib.util
import io
import subprocess
import sys
from pathlib import Path

OUT = Path("h100_out/h97")
SHAPES = [(n, b, l, ly) for n, b, l, ly in (("d1s", 1, 1, "sliding"), ("d1f", 1, 1, "full"), ("v1s", 1, 8, "sliding"), ("v1f", 1, 8, "full"), ("d32s", 32, 1, "sliding"), ("d32f", 32, 1, "full"))]


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


def child():
    import torch
    sys.path.insert(0, "muse_decode_layer")
    ref = load("muse_decode_layer/reference.py", "reference")
    sub = load("muse_decode_layer/submission.py", "submission")
    sub.BENCH_D19 = sub.CALIB_ROUTING = False
    state = sub.prepare(ref.generate_weights(ref.WEIGHTS_SEED))
    flush = torch.empty(512 << 20, dtype=torch.uint8, device="cuda")
    graphs = []
    for name, b, L, layer in SHAPES:
        data = ref.generate_input(batch=b, ctx=80000, layer=layer, page=1, dist="soft", q_len=L, spread="agentic" if b > 1 else "fixed", seed=11)
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            sub.kernel_fn(data, state); sub.kernel_fn(data, state)
        torch.cuda.current_stream().wait_stream(s)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            sub.kernel_fn(data, state)
        graphs.append((name, g, data))
    torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStart()
    for name, g, _ in graphs:
        for _ in range(5):
            flush.zero_()
            torch.cuda.nvtx.range_push(name)
            g.replay()
            torch.cuda.synchronize()
            torch.cuda.nvtx.range_pop()
    torch.cuda.cudart().cudaProfilerStop()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rep = OUT / "tl"
    subprocess.run(["nsys", "profile", "--capture-range=cudaProfilerApi", "--cuda-graph-trace=node", "-t", "cuda,nvtx",
                    "-o", str(rep), "--force-overwrite", "true", sys.executable, __file__, "--child"],
                   stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, check=False)
    r = subprocess.run(["nsys", "stats", "--force-export=true", "--report", "cuda_gpu_trace", "--format", "csv", "--output", "-",
                        str(rep) + ".nsys-rep"], capture_output=True, text=True)
    lines = [ln for ln in r.stdout.splitlines() if ln.count(",") > 5]
    rows = list(csv.DictReader(io.StringIO("\n".join(lines))))
    ks = [x for x in rows if x.get("Name") and not x["Name"].startswith("[CUDA mem")]
    # group into replays: a gap > 30 us between kernel starts separates replays (synchronize + flush between them)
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
    reps = [rp for rp in reps if len(rp) > 4]
    if not reps:
        print(sorted({k["Name"][:60] for k in ks})[:40])
    print(f"{len(reps)} replays found", flush=True)
    for si, (name, *_ ) in enumerate(SHAPES):
        rp = reps[si * 5 + 4] if len(reps) >= (si + 1) * 5 else None
        if not rp:
            continue
        t0 = int(rp[0]["Start (ns)"])
        end = max(int(k["Start (ns)"]) + int(k["Duration (ns)"]) for k in rp)
        busy = 0
        print(f"== {name}: span {(end - t0) / 1e3:.1f} us, {len(rp)} kernels")
        prev_end = t0
        for k in rp:
            st, du = int(k["Start (ns)"]) - t0, int(k["Duration (ns)"])
            gap = (int(k["Start (ns)"]) - prev_end) / 1e3
            prev_end = max(prev_end, int(k["Start (ns)"]) + du)
            busy += du
            print(f"  {st / 1e3:7.1f} +{du / 1e3:6.1f}  gap {gap:+6.1f}  strm {k.get('Strm', '?'):>3s}  {k['Name'][:70]}")


if __name__ == "__main__":
    if "--child" in sys.argv:
        child()
    else:
        main()
