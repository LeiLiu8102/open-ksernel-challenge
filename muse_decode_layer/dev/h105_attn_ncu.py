"""H105: ncu of the production attention kernels at v32f / v16f (verify full) and d1f / v1s (small batch): pipes
(tensor, xu = MUFU, FMA, ALU, LSU), issue, occupancy limits, stalls, DRAM/L2. (H100)
    OKC_WS=decode-h105 tools/h100/run.sh --lock python muse_decode_layer/dev/h105_attn_ncu.py"""
import csv
import importlib.util
import io
import subprocess
import sys
from pathlib import Path

SHAPES = [("v32f", 32, 8, "full"), ("v16f", 16, 8, "full"), ("d1f", 1, 1, "full"), ("v1s", 1, 8, "sliding")]
METRICS = ["gpu__time_duration.sum", "smsp__issue_active.avg.pct_of_peak_sustained_active", "sm__inst_executed.sum",
           "sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active", "sm__inst_executed_pipe_xu.sum",
           "sm__inst_executed_pipe_xu.avg.pct_of_peak_sustained_active",
           "sm__pipe_fma_cycles_active.avg.pct_of_peak_sustained_active",
           "sm__pipe_alu_cycles_active.avg.pct_of_peak_sustained_active",
           "sm__inst_executed_pipe_lsu.avg.pct_of_peak_sustained_active",
           "sm__warps_active.avg.pct_of_peak_sustained_active",
           "dram__bytes_read.sum", "dram__throughput.avg.pct_of_peak_sustained_elapsed", "lts__t_bytes.sum",
           "launch__grid_size", "launch__block_size", "launch__registers_per_thread",
           "launch__shared_mem_per_block_dynamic", "launch__occupancy_limit_shared_mem",
           "launch__occupancy_limit_registers",
           "smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio",
           "smsp__average_warps_issue_stalled_short_scoreboard_per_issue_active.ratio",
           "smsp__average_warps_issue_stalled_math_pipe_throttle_per_issue_active.ratio",
           "smsp__average_warps_issue_stalled_wait_per_issue_active.ratio",
           "smsp__average_warps_issue_stalled_barrier_per_issue_active.ratio",
           "smsp__average_warps_issue_stalled_mio_throttle_per_issue_active.ratio",
           "smsp__average_warps_issue_stalled_not_selected_per_issue_active.ratio",
           "smsp__average_warps_issue_stalled_gmma_per_issue_active.ratio",
           "smsp__average_warps_issue_stalled_lg_throttle_per_issue_active.ratio"]


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


def child():
    import torch
    sys.path.insert(0, "muse_decode_layer")
    load("muse_decode_layer/reference.py", "reference")
    ref = sys.modules["reference"]
    sub = load("muse_decode_layer/submission.py", "submission")
    runs = []
    for name, b, L, layer in SHAPES:
        data = ref.generate_input(batch=b, ctx=80000, layer=layer, page=1, dist="soft", q_len=L,
                                  spread="agentic" if b > 1 else "fixed", seed=7)
        qkv = (torch.randn((b, L, 2304), device="cuda") * 2).to(torch.bfloat16)
        d = dict(data, qkv=qkv)
        sub._at_run(d)
        runs.append(d)
    torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStart()
    for d in runs:
        sub._at_run(d)
    torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStop()


def main():
    out = Path("h100_out/h105")
    out.mkdir(parents=True, exist_ok=True)
    log = out / "ncu.csv"
    cmd = ["/usr/local/cuda/bin/ncu", "--profile-from-start", "off", "--target-processes", "all",
           "--kernel-name", "regex:_at_", "--cache-control", "all", "--metrics", ",".join(METRICS), "--csv",
           "--page", "raw", "--log-file", str(log), sys.executable, __file__, "--child"]
    r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, check=False)
    print(r.stdout[-800:])
    lines = [ln for ln in log.read_text().splitlines() if ln.startswith('"')]
    rows = list(csv.reader(io.StringIO("\n".join(lines))))
    header, units, data = rows[0], rows[1], rows[2:]
    print(f"{'metric':72s} " + " ".join(f"{s[0]:>14s}" for s in SHAPES[:len(data)]))
    for m in METRICS:
        if m in header:
            i = header.index(m)
            print(f"{m[:72]:72s} " + " ".join(f"{r[i][:14]:>14s}" for r in data) + f" [{units[i]}]")


if __name__ == "__main__":
    if "--child" in sys.argv:
        child()
    else:
        main()
