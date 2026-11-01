"""ncu counters for family W G1 (one variant, N16-only and all classes) and production G1 on bs256/seed777.
Usage: run.sh --lock python muse_moe_w4a16/dev/wg_ncu.py [variant]   (parent spawns ncu on itself with --child)."""
from __future__ import annotations

import csv
import io
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROBLEM = HERE.parent
ROOT = PROBLEM.parent
sys.path.insert(0, str(PROBLEM))
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "tools" / "h100"))
BASE = HERE / "versions/submission_h40_static.py"
NCU = "/usr/local/cuda/bin/ncu"
VARIANT = next((a for a in sys.argv[1:] if not a.startswith("--")), "n32_b3")
TMA = "--cpasync" not in sys.argv
METRICS = [
    "gpu__time_duration.sum", "dram__bytes_read.sum", "dram__bytes_write.sum",
    "lts__t_sectors_op_read.sum", "lts__t_sector_hit_rate.pct",
    "l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum", "l1tex__data_pipe_lsu_wavefronts_mem_shared.sum",
    "smsp__inst_executed.sum", "smsp__inst_executed_pipe_tensor.sum", "sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active",
    "smsp__inst_executed_pipe_alu.sum", "smsp__inst_executed_pipe_fma.sum", "smsp__inst_executed_pipe_fmaheavy.sum",
    "smsp__inst_executed_pipe_lsu.sum", "smsp__inst_executed_pipe_uniform.sum", "smsp__inst_executed_pipe_xu.sum",
    "sm__pipe_alu_cycles_active.avg.pct_of_peak_sustained_active", "sm__pipe_fma_cycles_active.avg.pct_of_peak_sustained_active",
    "sm__pipe_fmaheavy_cycles_active.avg.pct_of_peak_sustained_active", "sm__pipe_shared_cycles_active.avg.pct_of_peak_sustained_active",
    "sm__inst_executed_pipe_lsu.avg.pct_of_peak_sustained_active", "smsp__thread_inst_executed_per_inst_executed.ratio",
    "sm__throughput.avg.pct_of_peak_sustained_elapsed", "l1tex__throughput.avg.pct_of_peak_sustained_elapsed",
    "lts__throughput.avg.pct_of_peak_sustained_elapsed", "dram__throughput.avg.pct_of_peak_sustained_elapsed",
    "smsp__issue_active.avg.pct_of_peak_sustained_active", "sm__warps_active.avg.pct_of_peak_sustained_active",
    "smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct", "smsp__warp_issue_stalled_short_scoreboard_per_warp_active.pct",
    "smsp__warp_issue_stalled_barrier_per_warp_active.pct", "smsp__warp_issue_stalled_math_pipe_throttle_per_warp_active.pct",
    "smsp__warp_issue_stalled_mio_throttle_per_warp_active.pct", "smsp__warp_issue_stalled_wait_per_warp_active.pct",
    "smsp__warp_issue_stalled_lg_throttle_per_warp_active.pct", "smsp__warp_issue_stalled_not_selected_per_warp_active.pct",
    "smsp__warp_issue_stalled_selected_per_warp_active.pct", "smsp__warp_issue_stalled_membar_per_warp_active.pct",
    "smsp__warp_issue_stalled_sleeping_per_warp_active.pct", "smsp__warp_issue_stalled_dispatch_stall_per_warp_active.pct",
    "smsp__warp_issue_stalled_imc_miss_per_warp_active.pct", "smsp__warp_issue_stalled_no_instruction_per_warp_active.pct",
    "smsp__warp_issue_stalled_drain_per_warp_active.pct", "smsp__warp_issue_stalled_tex_throttle_per_warp_active.pct",
    "smsp__warp_issue_stalled_misc_per_warp_active.pct", "smsp__warp_issue_stalled_branch_resolving_per_warp_active.pct",
]


def child() -> None:
    import torch
    import reference
    from h31_conditional_fused_finalize import _load
    sub = _load(BASE, "ncu_prod")
    weights = reference.generate_weights(reference.WEIGHTS_SEED)
    state = sub.prepare(weights)
    data = reference.generate_input(256, "ep8", seed=777)
    inp = sub._prep_inputs(data)
    cb = sub._alloc(256, "cuda")
    wb = sub._alloc(256, "cuda")
    sub._launch_route(state, inp, cb)
    sub._launch_route(state, inp, wb)
    if "--prod-small" in sys.argv:
        bs = 1 if "--bs8" not in sys.argv else 8
        data = reference.generate_input(bs, "ep8", seed=9001 if bs == 1 else 9002)
        flush = torch.ones(256 << 20, dtype=torch.uint8, device="cuda")
        torch.cuda.synchronize()
        cudart = torch.cuda.cudart()
        cudart.cudaProfilerStart()
        for _ in range(2):
            flush.zero_()
            torch.cuda.synchronize()
            sub._run_mine(data, state)
            torch.cuda.synchronize()
        cudart.cudaProfilerStop()
        print("CHILD_DONE", flush=True)
        return
    if TMA:
        import wg_tma
        wg = wg_tma.WtKernels(sub, state)
        wg.gather(inp[0], wb, 256)
        run_w = lambda mask: wg.gemm(1, state, wb, 256, VARIANT, clsmask=mask)  # noqa: E731
    else:
        import wg_kernel
        wg = wg_kernel.WgKernels(sub)
        xp = torch.empty_like(inp[0])
        wg.permute(inp[0], xp)
        run_w = lambda mask: wg.gemm(1, state, xp, wb, 256, variant=VARIANT, clsmask=mask)  # noqa: E731
    flush = torch.ones(256 << 20, dtype=torch.uint8, device="cuda")
    torch.cuda.synchronize()
    cudart = torch.cuda.cudart()
    cudart.cudaProfilerStart()
    for launch in ("prod_g1", "w_n16", "w_all"):
        flush.zero_()
        torch.cuda.synchronize()
        if launch == "prod_g1":
            sub._launch_gemm(state, 1, ("b", 2, 1, 4), inp, cb)
        elif launch == "w_n16":
            run_w(1)
        else:
            run_w(15)
        torch.cuda.synchronize()
    cudart.cudaProfilerStop()
    print("CHILD_DONE", flush=True)


def main() -> None:
    out = Path("h100_out/wg_ncu")
    out.mkdir(parents=True, exist_ok=True)
    log = out / f"{VARIANT}.csv"
    small = "--prod-small" in sys.argv
    extra = [a for a in sys.argv[1:] if a in ("--cpasync", "--prod-small", "--bs8")]
    cmd = [NCU, "--profile-from-start", "off", "--target-processes", "all",
           "--kernel-name", "regex:gmf_|gm_|route_kernel|finalize" if small else "regex:gw1_|gt1_|gb1_",
           "--launch-count", "4" if small else "3", "--cache-control", "none", "--metrics", ",".join(METRICS), "--csv", "--page", "raw",
           "--log-file", str(log), sys.executable, str(Path(__file__).resolve()), "--child", VARIANT] + extra
    run = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, check=False)
    print(run.stdout[-3000:], flush=True)
    text = log.read_text() if log.exists() else ""
    lines = [ln for ln in text.splitlines() if ln.startswith('"')]
    rows = list(csv.reader(io.StringIO("\n".join(lines))))
    if len(rows) < 3:
        print("no rows", text[:2000])
        return
    header, units, data = rows[0], rows[1], rows[2:]
    kidx = header.index("Kernel Name")
    names = [r[kidx][:28] for r in data]
    print(f"{'metric':70s} " + " ".join(f"{n:>28s}" for n in names))
    for m in METRICS:
        if m in header:
            i = header.index(m)
            print(f"{m:70s} " + " ".join(f"{r[i]:>28s}" for r in data) + f"  [{units[i]}]")


if __name__ == "__main__":
    if "--child" in sys.argv:
        child()
    else:
        main()
