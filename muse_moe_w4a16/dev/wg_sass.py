"""CPU-only: compile family W to a cubin with NVRTC (sm_90a), print the compiler log and per-kernel
SASS instruction counts (spills, HGMMA, barriers, cp.async, wgmma waits). Run via run.sh without --lock."""
from __future__ import annotations

import collections
import importlib.util
import os
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import wg_kernel  # noqa: E402

BASE = HERE / "versions/submission_h40_static.py"
CUOBJDUMP = "/usr/local/cuda-13.0/bin/cuobjdump"
PATTERNS = {
    "total": re.compile(r"^\s+/\*[0-9a-f]+\*/\s+(\S+)"),
    "STL": re.compile(r"\bSTL\b"), "LDL": re.compile(r"\bLDL\b"), "HGMMA": re.compile(r"\bHGMMA\b"),
    "WARPGROUP": re.compile(r"\bWARPGROUP\.\w+"), "BAR": re.compile(r"\bBAR\.SYNC\b"), "LDGSTS": re.compile(r"\bLDGSTS\b"),
    "LDG": re.compile(r"\bLDG\b"), "LDS": re.compile(r"\bLDS\b"), "HFMA2": re.compile(r"\bHFMA2\b"), "PRMT": re.compile(r"\bPRMT\b"),
}


def main() -> None:
    spec = importlib.util.spec_from_file_location("prod", BASE)
    prod = importlib.util.module_from_spec(spec)
    src_text = BASE.read_text()
    cuda_src = re.search(r'CUDA_SRC = r"""(.*?)"""', src_text, re.S).group(1)
    source = wg_kernel.build_source(cuda_src)
    from cuda.bindings import nvrtc
    err, prog = nvrtc.nvrtcCreateProgram(source.encode(), b"wg.cu", 0, [], [])
    opts = [b"--std=c++17", b"--gpu-architecture=sm_90a"]
    res = nvrtc.nvrtcCompileProgram(prog, len(opts), opts)
    err, n = nvrtc.nvrtcGetProgramLogSize(prog)
    log = b" " * n
    nvrtc.nvrtcGetProgramLog(prog, log)
    print("compile:", res, "\n", log.decode(errors="replace")[:4000])
    err, n = nvrtc.nvrtcGetCUBINSize(prog)
    cubin = b" " * n
    nvrtc.nvrtcGetCUBIN(prog, cubin)
    out = Path("h100_out/wg_sass")
    out.mkdir(parents=True, exist_ok=True)
    (out / "wg.cubin").write_bytes(cubin)
    sass = subprocess.run([CUOBJDUMP, "-sass", str(out / "wg.cubin")], capture_output=True, text=True, check=True).stdout
    (out / "wg.sass").write_text(sass)
    counts = collections.defaultdict(collections.Counter)
    fn = None
    for line in sass.splitlines():
        m = re.match(r"\s+Function : (\S+)", line)
        if m:
            fn = m.group(1)
            continue
        if fn is None:
            continue
        for key, pat in PATTERNS.items():
            if pat.search(line):
                counts[fn][key] += 1
    keys = list(PATTERNS)
    print(f"{'kernel':24s} " + " ".join(f"{k:>9s}" for k in keys))
    for name, c in sorted(counts.items()):
        print(f"{name:24s} " + " ".join(f"{c[k]:9d}" for k in keys))


if __name__ == "__main__":
    main()
