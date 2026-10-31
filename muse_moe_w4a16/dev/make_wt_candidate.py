"""Generate dev/versions/wt_candidate.py: production submission_h40_static.py plus the family-WT path
(dev/wg_tma.py) for M >= WT_MIN_TOKENS. Self-contained single file for the judge."""
from __future__ import annotations

import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE / "versions/submission_h40_static.py"
OUT = HERE / "versions/wt_candidate.py"

import sys  # noqa: E402

sys.path.insert(0, str(HERE))
import wg_tma  # noqa: E402

WT_BLOCK = '''
# --------------------------------------------------------------------------- family WT (TMA + mbarrier + wgmma)
import ctypes

WT_MIN_TOKENS = 128
WT_STAGES = 8
WT_DIST = 6
WT_CLASSES = (16, 32, 64, 128)
WT_MAXROWS = 2304
WT_NMAX = 64

WT_SRC = r"""__WT_SRC__"""


def _wt_wgmma_struct(n):
    nacc = n // 2
    d = ",".join(f"%{i}" for i in range(nacc))
    a = ",".join(f"%{nacc + i}" for i in range(4))
    outs = ", ".join(f'"+f"(acc[{i}])' for i in range(nacc))
    return (
        f"template <> struct Wg<{n}> {{\\n"
        f"  static __device__ __forceinline__ void mma(float* acc, u32 a0, u32 a1, u32 a2, u32 a3, u64 desc, u32 sd) {{\\n"
        f'    asm volatile("{{\\\\n.reg .pred p;\\\\nsetp.ne.b32 p, %{nacc + 5}, 0;\\\\n'
        f"wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 {{{d}}}, {{{a}}}, %{nacc + 4}, p, 1, 1, 0;\\\\n}}\\\\n\\"\\n"
        f'      : {outs}\\n'
        f'      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc), "r"(sd));\\n'
        f"  }}\\n}};\\n"
    )


def _wt_source():
    marker = "// ---------------------------------------------------------------- routing"
    preamble = CUDA_SRC.split(marker)[0]
    body = WT_SRC.replace("WGMMA_STRUCTS", "".join(_wt_wgmma_struct(n) for n in WT_CLASSES))
    body = body.replace("WT_INSTANCES", f"WT_KERNELS({WT_NMAX}, 2, 0, main)\\n").replace("DIST", str(WT_DIST))
    return preamble + body


def _wt_smem_bytes():
    return 1024 + WT_STAGES * (WT_NMAX * 128 + 4096) + 128


def _wt_repack(words):
    n_e, ntiles = words.shape[0], words.shape[1]
    return words.view(n_e, ntiles // 8, 8, 64, 32, 4).permute(0, 1, 3, 2, 4, 5).contiguous()


def _wt_tensor_maps(t):
    from cuda.bindings import driver as cu

    maps = []
    for ntok in WT_CLASSES:
        res = cu.cuTensorMapEncodeTiled(
            cu.CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, t.data_ptr(),
            [cu.cuuint64_t(4096), cu.cuuint64_t(t.shape[0])], [cu.cuuint64_t(t.stride(0) * 2)],
            [cu.cuuint32_t(64), cu.cuuint32_t(ntok)], [cu.cuuint32_t(1), cu.cuuint32_t(1)],
            cu.CUtensorMapInterleave.CU_TENSOR_MAP_INTERLEAVE_NONE,
            cu.CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_128B,
            cu.CUtensorMapL2promotion.CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
            cu.CUtensorMapFloatOOBfill.CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE)
        err, tmap = res[0], res[1]
        if err != cu.CUresult.CUDA_SUCCESS:
            raise RuntimeError(f"cuTensorMapEncodeTiled: {err}")
        maps.append(bytes(ctypes.string_at(tmap.getPtr(), 128)))
    host = torch.frombuffer(bytearray(b"".join(maps)), dtype=torch.uint8).clone()
    return host.view(4, 128).to(t.device)


class _WtKernels:
    """TMA/mbarrier wgmma grouped GEMM path for M >= WT_MIN_TOKENS (uses production route/finalize)."""

    def __init__(self, state):
        import cupy as cp
        self.cp = cp
        t0 = time.time()
        self.mod = cp.RawModule(code=_wt_source(), options=("--std=c++17", "-arch=sm_90a"))
        self.fn = {name: self.mod.get_function(name) for name in ("gather_x_kernel", "gt1_main", "gt2_main")}
        self.smem = _wt_smem_bytes()
        for name in ("gt1_main", "gt2_main"):
            self.fn[name].max_dynamic_shared_size_bytes = self.smem
        occ = min(int(cp.cuda.driver.occupancyMaxActiveBlocksPerMultiprocessor(self.fn[n].kernel.ptr, 256, self.smem))
                  for n in ("gt1_main", "gt2_main"))
        if occ <= 0:
            raise RuntimeError("family WT not launchable")
        self.grid = state["sms"] * occ
        self.w13r = _wt_repack(state["w13q"])
        self.w2r = _wt_repack(state["w2q"])
        dev = state["w13q"].device
        self.xs = torch.zeros((WT_MAXROWS, 4096), dtype=torch.bfloat16, device=dev)
        self.hs = torch.zeros((WT_MAXROWS, 4096), dtype=torch.bfloat16, device=dev)
        self.xoff = torch.zeros(32, dtype=torch.int32, device=dev)
        self.tmap_x = _wt_tensor_maps(self.xs)
        self.tmap_h = _wt_tensor_maps(self.hs)
        self.compile_s = time.time() - t0
        print(f"OKC| WT compiled in {self.compile_s:.1f}s, occupancy {occ} CTA/SM, grid {self.grid}", flush=True)

    def _launch(self, name, grid, block, args, smem=0):
        stream = torch.cuda.current_stream().cuda_stream
        with self.cp.cuda.ExternalStream(stream):
            self.fn[name]((grid,), (block,), args, shared_mem=smem)

    def run(self, state, inp, b):
        x = inp[0]
        m = x.shape[0]
        gb = 4
        _launch_route(state, inp, b)
        self._launch("gather_x_kernel", 32 * gb, 256,
                     (_p(x), _p(b["cnt"]), _p(b["lst"]), _i(m), _i(gb), _p(self.xs), _p(self.xoff)))
        for mode in (1, 2):
            if mode == 1:
                w, sf, gs, ntiles, tm = self.w13r, state["w13s"], state["g13"], 512, self.tmap_x
            else:
                w, sf, gs, ntiles, tm = self.w2r, state["w2s"], state["g2"], 256, self.tmap_h
            self._launch(f"gt{mode}_main", self.grid, 256,
                         (_p(w), _p(sf), _p(gs), _p(tm), _p(b["cnt"]), _p(self.xoff), _p(b["lst"]), _i(m), _i(ntiles),
                          _p(self.hs), _p(b["y"]), _p(b["ss"]), _p(state["nw1"]), _i(15)), self.smem)
        _launch_fin(state, inp, b)
        return b["out"]

'''


def main() -> None:
    text = BASE.read_text()
    # 1. WT block after the kernel runner section header (before BUCKETS)
    anchor = "BUCKETS = (1, 8, 16, 32, 128, 256)"
    assert anchor in text
    block = WT_BLOCK.replace("__WT_SRC__", wg_tma.WT_SRC)
    text = text.replace(anchor, block + "\n" + anchor, 1)
    # 2. dispatch in _run_mine
    old = '''def _run_mine(data, state, plan=None):
    inp = _prep_inputs(data)
    m = inp[0].shape[0]
'''
    new = '''def _run_mine(data, state, plan=None):
    inp = _prep_inputs(data)
    m = inp[0].shape[0]
    if plan is None and state.get("wt") is not None and m >= WT_MIN_TOKENS:
        return state["wt"].run(state, inp, _alloc(m, inp[0].device))
'''
    assert old in text
    text = text.replace(old, new, 1)
    # 3. build WT in prepare and validate; fall back to production-only if it fails
    old = '''            state["mine"] = _tune(state, weights) if TUNE else _quick_check(state, weights)'''
    new = '''            try:
                state["wt"] = _WtKernels(state)
            except Exception as exc:  # noqa: BLE001
                import traceback
                state["wt"] = None
                print("OKC| WT disabled: " + "".join(traceback.format_exception(exc))[-1500:], flush=True)
            state["mine"] = _tune(state, weights) if TUNE else _quick_check(state, weights)
            if not state["mine"] and state.get("wt") is not None:
                print("OKC| WT quick check failed; retrying production-only", flush=True)
                state["wt"] = None
                state["mine"] = _quick_check(state, weights)'''
    assert old in text
    text = text.replace(old, new, 1)
    header = text.split("\n", 1)[0]
    assert header.startswith("# okc: problem=muse_moe_w4a16"), header
    OUT.write_text(text)
    print(f"wrote {OUT} ({len(text.splitlines())} lines)")


if __name__ == "__main__":
    main()
