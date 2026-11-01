"""H89: where do the production MoE kernel's instructions go? (H100)
(a) static SASS of the family-B kernels gb1_n1_r1 / gb1_n2_r2 and merged gmf_n1_r1 (nvcc -cubin, same source and
    defines as the production RawModule), saved for opcode classification of the inner loop;
(b) ncu per-pipe instruction counts and warp stall reasons on the H85 hot/cold T=256 cases (NT 2, R 2, 3 CTAs/SM)
    and a T=1 two-expert merged case (production plan mf 1 1 3).
Usage: OKC_WS=decode-h79 tools/h100/run.sh --lock python muse_decode_layer/dev/h89_isa.py"""
import csv
import importlib.util
import io
import subprocess
import sys
from pathlib import Path

NCU = "/usr/local/cuda/bin/ncu"
NVCC = "/usr/local/cuda/bin/nvcc"
OUT = Path("h100_out/h89")
SECTIONS = ["SpeedOfLight", "ComputeWorkloadAnalysis", "InstructionStats", "WarpStateStats", "Occupancy",
            "SchedulerStats"]


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def sass():
    sub = load("muse_decode_layer/submission.py", "submission")
    cu = OUT / "moe.cu"
    cu.write_text(sub.CUDA_SRC)
    for tag, defs in (("n1r1", ["-DD19_NT=1", "-DD19_R=1"]), ("n2r2", ["-DD19_NT=2", "-DD19_R=2"])):
        cubin = OUT / f"moe_{tag}.cubin"
        cmd = [NVCC, "-cubin", "-arch=sm_90", "-std=c++17", "-DXLD_CG=0", "-DD19_ONLY", *defs, "-o", str(cubin),
               str(cu), "-Xptxas", "-v"]
        r = subprocess.run(cmd, capture_output=True, text=True)
        print(tag, "nvcc rc", r.returncode, r.stderr[-1200:], flush=True)
        d = subprocess.run(["/usr/local/cuda/bin/cuobjdump", "-sass", str(cubin)], capture_output=True, text=True)
        (OUT / f"moe_{tag}.sass").write_text(d.stdout)
        print(tag, "sass lines", len(d.stdout.splitlines()), flush=True)


def child():
    import torch
    sys.path.insert(0, "muse_decode_layer")
    ref = load("muse_decode_layer/reference.py", "reference")
    sub = load("muse_decode_layer/dev/h79_wip.py", "submission")
    sub.DEV = False
    weights = ref.generate_weights(ref.WEIGHTS_SEED)
    state = sub.prepare(weights)
    sub._tune_cuda_moe(state, weights, 0.0)
    dev = "cuda"
    start = torch.zeros((1,), dtype=torch.int32, device=dev)
    nonlocal_ = [64 + 9 * j for j in range(8)]
    T = 256
    hot = torch.tensor([[t % 4] + nonlocal_[:7] for t in range(T)], dtype=torch.int32, device=dev)
    cold = torch.tensor([[t // 2] + nonlocal_[:7] if t < 32 else nonlocal_ for t in range(T)], dtype=torch.int32,
                        device=dev)
    t1 = torch.tensor([[0, 1] + nonlocal_[:6]], dtype=torch.int32, device=dev)   # judge d1: 2 local experts
    cases = [(hot, {"g1": ("b", 2, 2, 3), "g2": ("b", 2, 2, 3), "pdl": False}),
             (cold, {"g1": ("b", 2, 2, 3), "g2": ("b", 2, 2, 3), "pdl": False}),
             (t1, {"m": ("mf", 1, 1, 3), "pdl": False})]
    runs = []
    for ids, plan in cases:
        x = torch.randn((ids.shape[0], 4096), device=dev)
        x = (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-5)).to(torch.bfloat16)
        w = torch.full((ids.shape[0], 8), 0.125, dtype=torch.float32, device=dev)
        bufs = sub._cuda_moe_route(x, ids, w, start, plan, state)
        sub._cuda_moe(x, w, ids, start, bufs, plan, state)
        runs.append((x, w, ids, plan))
    torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStart()
    for x, w, ids, plan in runs:
        bufs = sub._cuda_moe_route(x, ids, w, start, plan, state)
        sub._cuda_moe(x, w, ids, start, bufs, plan, state)
    torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStop()


def ncu():
    log = OUT / "ncu.csv"
    cmd = [NCU, "--profile-from-start", "off", "--target-processes", "all", "--kernel-name", "regex:g(b[12]|mf)_",
           "--launch-count", "5", "--cache-control", "all"]
    for s in SECTIONS:
        cmd += ["--section", s]
    cmd += ["--metrics", "sm__inst_executed_pipe_alu.sum,sm__inst_executed_pipe_fma.sum,"
            "sm__inst_executed_pipe_fmaheavy.sum,sm__inst_executed_pipe_lsu.sum,sm__inst_executed_pipe_adu.sum,"
            "sm__inst_executed_pipe_cbu.sum,sm__inst_executed_pipe_uniform.sum,sm__inst_executed_pipe_xu.sum,"
            "sm__inst_executed_pipe_tensor_op_hmma.sum,sm__inst_executed.sum,sm__cycles_elapsed.avg,"
            "sm__pipe_alu_cycles_active.avg.pct_of_peak_sustained_active,"
            "sm__pipe_fma_cycles_active.avg.pct_of_peak_sustained_active,"
            "sm__pipe_fmaheavy_cycles_active.avg.pct_of_peak_sustained_active,"
            "sm__pipe_tensor_op_hmma_cycles_active.avg.pct_of_peak_sustained_active,"
            "smsp__inst_executed_op_shared_ld.sum,smsp__inst_executed_op_global_ld.sum,"
            "dram__bytes_read.sum,lts__t_bytes.sum,gpu__time_duration.sum",
            "--csv", "--page", "raw", "--log-file", str(log), sys.executable, str(Path(__file__).resolve()), "--child"]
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
    labels = ["hot:" + data[0][kidx][:9], "hot:" + data[1][kidx][:9], "cold:" + data[2][kidx][:9],
              "cold:" + data[3][kidx][:9], "t1:" + data[4][kidx][:9]][:len(data)]
    keys = ("inst_executed", "pipe_", "stall", "issue_active", "warps_active", "duration", "bytes", "cycles_elapsed",
            "registers", "op_shared", "op_global")
    with open(OUT / "table.txt", "w") as f:
        f.write(f"{'metric':96s} " + " ".join(f"{n:>15s}" for n in labels) + "\n")
        for i, m in enumerate(header):
            if any(k in m for k in keys):
                f.write(f"{m[:96]:96s} " + " ".join(f"{r[i][:15]:>15s}" for r in data) + f"  [{units[i]}]\n")
    print((OUT / "table.txt").read_text()[:9000])


if __name__ == "__main__":
    if "--child" in sys.argv:
        child()
    else:
        OUT.mkdir(parents=True, exist_ok=True)
        sass()
        ncu()
