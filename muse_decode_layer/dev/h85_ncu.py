"""H85: ncu counters of the production family-B MoE kernels (G1 gb1 / G2 gb2) on hot-only vs cold-only expert
routings, at the T=256 split geometry (NT=2, R=2, 3 CTAs/SM) and the T=128 merged geometry run split (NT=2, R=1,
4 CTAs/SM). Hot: 256 tokens, 4 local experts x 64 routes. Cold: 32 local routes on 16 experts x 2 routes.
Usage: OKC_WS=decode-h79 tools/h100/run.sh --lock python muse_decode_layer/dev/h85_ncu.py  (spawns ncu on itself)."""
import csv
import importlib.util
import io
import subprocess
import sys
from pathlib import Path

NCU = "/usr/local/cuda/bin/ncu"
METRICS = [
    "gpu__time_duration.sum",
    "sm__pipe_tensor_op_hmma_cycles_active.avg.pct_of_peak_sustained_active",
    "sm__inst_executed_pipe_tensor_op_hmma.sum",
    "sm__issue_active.avg.pct_of_peak_sustained_active",
    "sm__inst_issued.sum",
    "sm__pipe_alu_cycles_active.avg.pct_of_peak_sustained_active",
    "sm__pipe_fma_cycles_active.avg.pct_of_peak_sustained_active",
    "sm__warps_active.avg.pct_of_peak_sustained_active",
    "dram__throughput.avg.pct_of_peak_sustained_elapsed",
    "dram__bytes_read.sum.per_second",
    "lts__throughput.avg.pct_of_peak_sustained_elapsed",
    "lts__t_bytes.sum.per_second",
]
CASES = [("hot", (2, 2, 3)), ("cold", (2, 2, 3)), ("hot", (2, 1, 4)), ("cold", (2, 1, 4))]


def child():
    import torch
    sys.path.insert(0, "muse_decode_layer")

    def load(path, name):
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
        return mod

    ref = load("muse_decode_layer/reference.py", "reference")
    sub = load("muse_decode_layer/dev/h79_wip.py", "submission")
    sub.DEV = False
    weights = ref.generate_weights(ref.WEIGHTS_SEED)
    state = sub.prepare(weights)
    sub._tune_cuda_moe(state, weights, 0.0)
    dev = "cuda"
    T = 256
    start = torch.zeros((1,), dtype=torch.int32, device=dev)
    nonlocal_ = [64 + 9 * j for j in range(8)]
    hot = torch.tensor([[t % 4] + nonlocal_[:7] for t in range(T)], dtype=torch.int32, device=dev)
    cold = torch.tensor([[t // 2] + nonlocal_[:7] if t < 32 else nonlocal_ for t in range(T)], dtype=torch.int32,
                        device=dev)
    x = torch.randn((T, 4096), device=dev)
    x = (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-5)).to(torch.bfloat16)
    w = torch.full((T, 8), 0.125, dtype=torch.float32, device=dev)
    runs = []
    for name, (nt, r, bps) in CASES:
        ids = hot if name == "hot" else cold
        plan = {"g1": ("b", nt, r, bps), "g2": ("b", nt, r, bps), "pdl": False}
        bufs = sub._cuda_moe_route(x, ids, w, start, plan, state)
        sub._cuda_moe(x, w, ids, start, bufs, plan, state)
        runs.append((ids, plan))
    torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStart()
    for ids, plan in runs:
        bufs = sub._cuda_moe_route(x, ids, w, start, plan, state)
        sub._cuda_moe(x, w, ids, start, bufs, plan, state)
    torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStop()


def main():
    out = Path("h100_out/h85")
    out.mkdir(parents=True, exist_ok=True)
    log = out / "ncu.csv"
    cmd = [NCU, "--profile-from-start", "off", "--target-processes", "all", "--kernel-name", "regex:gb[12]_",
           "--launch-count", str(2 * len(CASES)), "--cache-control", "all", "--metrics", ",".join(METRICS), "--csv",
           "--page", "raw", "--log-file", str(log), sys.executable, str(Path(__file__).resolve()), "--child"]
    run = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, check=False)
    print(run.stdout[-1500:], flush=True)
    text = log.read_text() if log.exists() else ""
    lines = [ln for ln in text.splitlines() if ln.startswith('"')]
    rows = list(csv.reader(io.StringIO("\n".join(lines))))
    if len(rows) < 3:
        print("no rows", text[:2000])
        return
    header, units, data = rows[0], rows[1], rows[2:]
    kidx = header.index("Kernel Name")
    labels = []
    for i, r in enumerate(data):
        name, geo = CASES[i // 2]
        labels.append(f"{name}{''.join(map(str, geo))}:{r[kidx][:9]}")
    print(f"{'metric':72s} " + " ".join(f"{n:>16s}" for n in labels))
    for m in METRICS:
        if m in header:
            i = header.index(m)
            print(f"{m:72s} " + " ".join(f"{r[i]:>16s}" for r in data) + f"  [{units[i]}]")


if __name__ == "__main__":
    if "--child" in sys.argv:
        child()
    else:
        main()
