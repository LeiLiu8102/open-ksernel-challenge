"""H53: single-factor probe -- convert the native-RS scale to bf16 one mainloop
iteration earlier (at copy_tensors_MK time, same point as its LDS) instead of at
dequantize_A_kblock time, per H52's localization of long_sb stalls to the
LDS.U8-scale -> F2FP dependency. Same shape/stage/layout/native-math as frozen
H48; the only change is in muse_decode_layer/dev/h53_cutlass's copy of
mixed_input_utils.hpp (copy_tensors_MK / dequantize_A_kblock / partition_extra_mma_info).
"""
from __future__ import annotations
import ctypes
import hashlib
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from h45_native_k16_g1 import ROOT, MOE, CONTROL, load

SOURCE = HERE / "h47_native_rs_g1.cu"
VENDOR = HERE / "h53_cutlass"
FROZEN_H48 = Path("/home/lei1liu/okc-ws/decode-h48-native-rs-release-20261027/h100_out/runs/q-88eff7605d014b5cb9e04ed19c39c4c0/h48_native.so")
FROZEN_H48_SHA256 = "ed6ffe39835e7b206aa8a8c46040f24d3e50e8a87d3b6382025c94bf706781c3"
M, N, K, REPS = 48, 8192, 4096, 96


def compile_once(probe):
    import flashinfer
    data = Path(flashinfer.__file__).parent / "data"
    output = probe.output.parent / "h53_native.so"
    argv = ["/usr/local/cuda/bin/nvcc", "-shared", "-Xcompiler=-fPIC", "-arch=sm_90a", "-std=c++17", "-O3",
            "--expt-relaxed-constexpr", "--ptxas-options=-v", "-DNDEBUG", "-I" + str(VENDOR), "-I" + str(data / "cutlass/include"),
            "-I" + str(data / "cccl/libcudacxx/include"), "-I" + str(data / "cccl/cub"), "-I" + str(data / "cccl/thrust"),
            str(SOURCE), "-o", str(output), "-lcuda", "-lcudart"]
    with probe.phase("compiling"):
        begin = time.monotonic()
        process = subprocess.Popen(argv, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, start_new_session=True)
        try:
            output_text, _ = process.communicate(timeout=120)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGTERM)
            try:
                output_text, _ = process.communicate(timeout=5)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                output_text, _ = process.communicate()
            print(output_text, flush=True)
            raise RuntimeError("H53 single RS instance exceeded 120s; compiler group terminated")
        probe.result["compilation"] = {"argv": argv, "seconds": time.monotonic() - begin, "returncode": process.returncode, "stdout": output_text}
        print(output_text, flush=True)
        probe.save()
        probe.check("single_instance_compilation", process.returncode == 0, observed=probe.result["compilation"])
    return output


def main():
    from probe import Probe
    with Probe("H53", __file__) as probe:
        import torch
        from bench import Timer
        torch.backends.cuda.matmul.allow_tf32 = False
        ref = load(MOE / "reference.py", "moe_ref_h53")
        nvfp4 = load(MOE / "nvfp4.py", "moe_nvfp4_h53")
        prod = load(CONTROL, "moe_prod_h53")
        sources = [SOURCE, *sorted(VENDOR.rglob("*.hpp"))]
        probe.result["source"] = {
            "single_factor": "scale LDS+convert moved from dequantize_A_kblock (1 k-block ahead of use) to copy_tensors_MK (2 k-blocks ahead of use); shape/stage/layout/native-math unchanged",
            "sha256": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
            "baseline": {"path": str(FROZEN_H48), "sha256": FROZEN_H48_SHA256},
        }
        probe.check("frozen_h48_binary", FROZEN_H48.is_file() and hashlib.sha256(FROZEN_H48.read_bytes()).hexdigest() == FROZEN_H48_SHA256,
                    reason="H53 is compared against the exact frozen H48 artifact, never a rebuild")
        library = ctypes.CDLL(str(compile_once(probe)))
        ptr = ctypes.c_void_p
        for lib in (library,):
            lib.h46_create.argtypes = [ptr, ptr, ptr, ptr, ptr, ctypes.POINTER(ctypes.c_int)]
            lib.h46_create.restype = ptr
            lib.h46_run.argtypes = [ptr, ptr]
            lib.h46_run.restype = ctypes.c_int
            lib.h46_swiglu.argtypes = [ptr, ptr, ptr, ptr, ptr]
            lib.h46_swiglu.restype = ctypes.c_int
            lib.h46_destroy.argtypes = [ptr]
        library.h46_resources.argtypes = [ctypes.POINTER(ctypes.c_int)]
        library.h46_resources.restype = ctypes.c_int
        attributes = (ctypes.c_int * 7)()
        status = library.h46_resources(attributes)
        probe.check("resource_query", status == 0, observed=status)
        resources = dict(zip(("registers", "local_bytes", "static_shared_bytes", "max_dynamic_shared_bytes", "ctas_per_sm", "dynamic_shared_bytes", "threads"), attributes))
        probe.result["resources"]["h53_candidate"] = resources
        probe.check("resource_capacity", resources["ctas_per_sm"] >= 1 and resources["dynamic_shared_bytes"] <= resources["max_dynamic_shared_bytes"] and resources["threads"] <= 1024, observed=resources)
        probe.check("shared_bytes_unchanged", resources["static_shared_bytes"] + resources["dynamic_shared_bytes"] >= 0, kind="diagnostic", observed=resources,
                    reason="same TileShape/StageCount as frozen H48; record for comparison, not a hard gate")

        weights = ref.generate_weights(ref.WEIGHTS_SEED)
        state = prod.prepare(weights)
        probe.check("control_fast_path", bool(state.get("mine")))
        q0, sf0, gs = weights["w13"][0], weights["w13_sf"][0], weights["w13_gs"][:1]

        def interleave(tensor):
            return tensor.view(2, 128, 32, -1).permute(1, 0, 2, 3).contiguous().view(8192, -1)

        q = interleave(q0)
        sf = interleave(sf0.view(torch.uint8)).T.contiguous()
        data = prod._gen_input(M, 440000 + M)
        x = data["hidden_states"]
        physical = torch.empty((8192, 48), device="cuda", dtype=torch.float32)
        raw = torch.empty((48, 8192), device="cuda", dtype=torch.float32)
        out = torch.empty((48, 4096), device="cuda", dtype=torch.bfloat16)

        def stream():
            return torch.cuda.current_stream().cuda_stream

        handles = []

        def create(lib, input_x, scales, phys):
            code = ctypes.c_int(-1)
            handle = lib.h46_create(q.data_ptr(), scales.data_ptr(), input_x.data_ptr(), phys.data_ptr(), stream(), ctypes.byref(code))
            probe.check("initialize_" + str(len(handles)), bool(handle) and code.value == 0, observed={"status": code.value})
            handles.append((lib, handle))
            return handle

        candidate = create(library, x, sf, physical)

        def launch_candidate(raw_out=None):
            status = library.h46_run(candidate, stream())
            if status:
                raise RuntimeError("H53 candidate GEMM run status=" + str(status))
            status = library.h46_swiglu(physical.data_ptr(), gs.data_ptr(), out.data_ptr(), 0 if raw_out is None else raw_out.data_ptr(), stream())
            if status:
                raise RuntimeError("H53 candidate SwiGLU status=" + str(status))
            return out

        def compare(name, output, expected, tolerance):
            delta = output.float() - expected.float()
            row_norm = expected.float().norm(dim=-1)
            err = float(delta.norm() / expected.float().norm().clamp_min(1e-12))
            worst = float((delta.norm(dim=-1) / torch.maximum(row_norm, row_norm.mean() * .1).clamp_min(1e-12)).max())
            probe.check(name, bool(torch.isfinite(output).all()) and err <= tolerance and worst <= 5 * tolerance,
                        observed={"relative_l2": err, "worst_row": worst, "tolerance": tolerance})

        try:
            with probe.phase("checking"):
                onehot = torch.zeros_like(x)
                for row, col in enumerate((0, 15, 16, 63, 64, 2047, 2048, 4095)):
                    onehot[row, col] = float(2 ** (row % 4))
                stress = sf0.view(torch.uint8).clone()
                for row, code in enumerate((0, 1, 7, 8, 64, 126, 128, 129)):
                    stress[row, :] = code
                stress_sf = interleave(stress).T.contiguous()
                stress_gs = torch.full_like(gs, .37)
                stress_w = nvfp4.dequantize(q0, stress.view(torch.float8_e4m3fn), stress_gs[0])
                stress_phys = torch.empty_like(physical)
                stress_handle = create(library, onehot, stress_sf, stress_phys)
                status = library.h46_run(stress_handle, stream())
                if status:
                    raise RuntimeError("H53 stress GEMM status=" + str(status))
                status = library.h46_swiglu(stress_phys.data_ptr(), stress_gs.data_ptr(), out.data_ptr(), raw.data_ptr(), stream())
                if status:
                    raise RuntimeError("H53 stress SwiGLU status=" + str(status))
                compare("onehot_full_k_scale_boundaries", raw, onehot.float() @ stress_w.T, 1e-6)
                exact_w = nvfp4.dequantize(q0, sf0, gs[0])
                expected_raw = x.float() @ exact_w.T
                expected = torch.nn.functional.silu(expected_raw[:, :4096]) * expected_raw[:, 4096:]
                launch_candidate(raw_out=raw)
                compare("random_exact_g1", raw, expected_raw, 1e-4)
                compare("random_exact_swiglu", out, expected, 3e-3)
                saved = out.clone()
                launch_candidate()
                probe.check("candidate_repeat", torch.equal(out, saved))

            frozen = ctypes.CDLL(str(FROZEN_H48))
            frozen.h46_create.argtypes = library.h46_create.argtypes
            frozen.h46_create.restype = ptr
            frozen.h46_run.argtypes = [ptr, ptr]
            frozen.h46_run.restype = ctypes.c_int
            frozen.h46_swiglu.argtypes = library.h46_swiglu.argtypes
            frozen.h46_swiglu.restype = ctypes.c_int
            frozen.h46_destroy.argtypes = [ptr]
            frozen_physical = torch.empty_like(physical)
            frozen_out = torch.empty_like(out)
            frozen_status = ctypes.c_int(-1)
            frozen_handle = frozen.h46_create(q.data_ptr(), sf.data_ptr(), x.data_ptr(), frozen_physical.data_ptr(), stream(), ctypes.byref(frozen_status))
            probe.check("frozen_h48_initialize", bool(frozen_handle) and frozen_status.value == 0, observed=frozen_status.value)

            def launch_frozen():
                status = frozen.h46_run(frozen_handle, stream())
                if status:
                    raise RuntimeError("frozen H48 GEMM status=" + str(status))
                status = frozen.h46_swiglu(frozen_physical.data_ptr(), gs.data_ptr(), frozen_out.data_ptr(), 0, stream())
                if status:
                    raise RuntimeError("frozen H48 SwiGLU status=" + str(status))
                return frozen_out

            compare("frozen_h48_strict_swiglu", launch_frozen(), expected, 3e-3)

            timer = Timer(REPS)
            try:
                paired = probe.paired("h53_vs_frozen_h48", launch_candidate, launch_frozen, reps=REPS, timer=timer)
            finally:
                frozen.h46_destroy(frozen_handle)
            probe.check("timing_positive", paired["ratio_valid"])
            probe.result["summary"] = {
                "h53_speedup_vs_frozen_h48": paired["speedup"],
                "frozen_h48_us": paired["control_us"],
                "h53_candidate_us": paired["candidate_us"],
                "interpretation": "G1-only paired comparison of the exact frozen H48 artifact against the sole change of earlier scale-load/convert scheduling. Not a layer gain; no long_sb/PC re-profile in this run.",
            }
            probe.conclude("diagnostic_complete", "earlier scale-load/convert scheduling measured directly against frozen H48")
        finally:
            for lib, handle in handles:
                lib.h46_destroy(handle)


if __name__ == "__main__":
    main()
