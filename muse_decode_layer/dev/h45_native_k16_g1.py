"""H45: exact native K16 NVFP4, one full-K CuTe/CUTLASS collective adaptation."""
from __future__ import annotations
import hashlib
import importlib.util
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
PROBLEM = ROOT / "muse_decode_layer"
MOE = ROOT / "muse_moe_w4a16"
SOURCE = Path(__file__).with_suffix(".cu")
CONTROL = MOE / "dev/versions/submission_h31_static.py"
sys.path[:0] = [str(ROOT / "tools/h100"), str(MOE)]
M, N, K, REPS = 48, 8192, 4096, 96


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def compile_once(probe):
    import flashinfer
    data = Path(flashinfer.__file__).parent / "data"
    cutlass = data / "cutlass/include"
    probe.check("cutlass_headers_exist", (cutlass / "cutlass/pipeline/sm90_pipeline.hpp").is_file())
    out = probe.output.parent / "h45_native.cubin"
    argv = ["/usr/local/cuda/bin/nvcc", "-cubin", "-arch=sm_90a", "-std=c++17", "-O3",
            "--expt-relaxed-constexpr", "--ptxas-options=-v", "-I"+str(cutlass),
            "-I"+str(data / "cccl/libcudacxx/include"), "-I"+str(data / "cccl/cub"),
            "-I"+str(data / "cccl/thrust"), str(SOURCE), "-o", str(out)]
    with probe.phase("compiling"):
        started = time.monotonic()
        process = subprocess.Popen(argv, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, start_new_session=True)
        try:
            text, _ = process.communicate(timeout=120)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGTERM)
            try:
                text, _ = process.communicate(timeout=5)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                text, _ = process.communicate()
            print(text, flush=True)
            raise RuntimeError("Single-instance compilation exceeded 120s cap; process group terminated")
        probe.result["compilation"] = {"argv": argv, "seconds": time.monotonic()-started,
                                       "returncode": process.returncode, "stdout": text}
        print(text, flush=True)
        probe.save()
        probe.check("single_instance_compilation", process.returncode == 0, observed=probe.result["compilation"])
    return out


def main():
    from probe import Probe
    with Probe("H45", __file__) as probe:
        import cupy as cp
        import numpy as np
        import torch
        from bench import Timer
        torch.backends.cuda.matmul.allow_tf32 = False
        ref = load(MOE / "reference.py", "moe_reference_h45")
        nvfp4 = load(MOE / "nvfp4.py", "moe_nvfp4_h45")
        prod = load(CONTROL, "moe_control_h45")
        probe.result["source"] = {
            "control_sha256": hashlib.sha256(CONTROL.read_bytes()).hexdigest(),
            "cuda_source_sha256": hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
            "gemm_instances": 1, "auxiliary_kernels": 1,
            "core": "CuTe SM90_64x64x16 BF16 SS MMA / CUTLASS PipelineAsync<2>",
            "geometry": "128 CTAs, 256 threads, 128 producer + 128 consumer, tile64x64x64, fullK4096",
            "weight_semantics": "lossless native codes/K16 E4M3, exact code*sf*2^-22 BF16 producer, global FP32 epilogue",
            "limitations": "custom collective adaptation, not a complete production GEMM; fixed contiguous cohort, no route gather/scatter or G2 integration",
        }
        cubin = compile_once(probe)
        module = cp.RawModule(path=str(cubin))
        kernel, activation = module.get_function("native_g1"), module.get_function("cublas_swiglu")
        # sizeof(Shared): 32KiB operand ring + 16KiB epilogue + pipeline storage/alignment.
        # Allocate 50KiB, strictly above aligned two-barrier storage requirements.
        smem = 50 * 1024
        resources = probe.resources("native_g1", kernel, threads=256, dynamic_shared=smem)
        probe.check("native_launch_capacity", resources["ctas_per_sm"] >= 1)
        weights = ref.generate_weights(ref.WEIGHTS_SEED)
        state = prod.prepare(weights)
        probe.check("control_fast_path", bool(state.get("mine")))
        q0, sf0, gs = weights["w13"][0], weights["w13_sf"][0], weights["w13_gs"][:1]
        def pack(bank):
            return bank.view(2,128,32,-1).permute(1,0,2,3).contiguous().view(8192,-1)
        q = pack(q0)
        sf = pack(sf0.view(torch.uint8))
        restored = q.view(128,2,32,-1).permute(1,0,2,3).contiguous().view_as(q0)
        restored_sf = sf.view(128,2,32,-1).permute(1,0,2,3).contiguous().view_as(sf0.view(torch.uint8))
        probe.check("lossless_repack", torch.equal(q0,restored) and torch.equal(sf0.view(torch.uint8),restored_sf))
        data = prod._gen_input(M, 440000+M)
        data["topk_ids"].fill_(32); data["topk_ids"][:,0].zero_()
        data["topk_weights"].zero_(); data["topk_weights"][:,0].fill_(1.)
        x=data["hidden_states"]
        actual_data=prod._gen_input(128, 440000+M)
        actual_data["hidden_states"][:M].copy_(x)
        actual_data["topk_ids"].fill_(32); actual_data["topk_ids"][:M,0].zero_()
        actual_data["topk_weights"].zero_(); actual_data["topk_weights"][:M,0].fill_(1.)
        probe.result["actual_control"]={"tokens":128,"hot_expert_rows":48,"bucket":prod._bucket(128),"plan":state["plans"][prod._bucket(128)]}
        out=torch.empty((M,4096),dtype=torch.bfloat16,device="cuda")
        raw=torch.empty((M,8192),dtype=torch.float32,device="cuda")
        def launch(input_x=x, scales=sf, global_scale=gs, raw_out=None):
            probe.launch(kernel,(128,),(256,),tuple(np.uint64(t.data_ptr()) for t in (input_x,q,scales,global_scale,out))+(np.uint64(0 if raw_out is None else raw_out.data_ptr()),),shared_mem=smem)
            return out
        def compare(name, output, expected, tolerance):
            delta=output.float()-expected.float()
            err=float(delta.norm()/expected.float().norm().clamp_min(1e-12))
            rows=expected.float().norm(dim=-1)
            worst=float((delta.norm(dim=-1)/torch.maximum(rows,rows.mean()*.1).clamp_min(1e-12)).max())
            probe.check(name, bool(torch.isfinite(output).all()) and err<=tolerance and worst<=5*tolerance,
                        observed={"relative_l2":err,"worst_row":worst,"tolerance":tolerance})
        with probe.phase("checking"):
            # One-hot rows cover K16 boundaries and both full-K halves, across all N tiles.
            onehot=torch.zeros_like(x)
            for row, col in enumerate((0,15,16,63,64,2047,2048,4095)):
                onehot[row,col]=float(2**(row%4))
            stress=sf0.view(torch.uint8).clone()
            for row, code in enumerate((0,1,7,8,64,126,128,129)):
                stress[row,:]=code
            stress_float=stress.view(torch.float8_e4m3fn)
            stress_gs=torch.full_like(gs,.37)
            stress_w=nvfp4.dequantize(q0,stress_float,stress_gs[0])
            launch(onehot,pack(stress),stress_gs,raw)
            compare("onehot_full_k_e4m3_boundaries",raw,onehot.float()@stress_w.T,1e-6)
            exact_w=nvfp4.dequantize(q0,sf0,gs[0])
            expected_raw=x.float()@exact_w.T
            expected=torch.nn.functional.silu(expected_raw[:,:4096])*expected_raw[:,4096:]
            launch(raw_out=raw)
            compare("random_exact_g1",raw,expected_raw,1.5e-2)
            compare("random_exact_swiglu",out,expected,1.5e-2)
            saved=out.clone(); launch()
            probe.check("native_repeat",torch.equal(out,saved))
            control_out=prod.kernel_fn(actual_data,state)
            ok,message=ref.check_implementation(actual_data,control_out,weights)
            probe.check("control_complete_correct",ok,observed=message)
            local_count=int((actual_data["topk_ids"]==0).sum())
            probe.check("actual_control_route_count",local_count==48,observed=local_count)
            probe.check("actual_control_nonlocal_zero",bool((control_out[M:]==0).all()))
        bf16_w=exact_w.to(torch.bfloat16).contiguous()
        h=torch.empty((M,8192),dtype=torch.bfloat16,device="cuda")
        bf16_out=torch.empty_like(out)
        def cublas_g1():
            torch.mm(x,bf16_w.T,out=h)
            probe.launch(activation,((M*4096+255)//256,),(256,),tuple(np.uint64(t.data_ptr()) for t in (h,bf16_out)))
            return bf16_out
        compare("cublas_proxy_swiglu",cublas_g1(),expected,1.5e-2)
        timer=Timer(REPS)
        paired=probe.paired("native_vs_prebuilt_g1_swiglu",launch,cublas_g1,reps=REPS,timer=timer)
        complete=probe.paired("native_g1_vs_current_complete_service",launch,lambda:prod.kernel_fn(actual_data,state),reps=REPS,timer=timer)
        probe.check("timings_positive",paired["ratio_valid"] and complete["ratio_valid"])
        probe.result["summary"]={
            "native_g1_us":paired["candidate_us"],"cublas_g1_swiglu_us":paired["control_us"],
            "native_over_cublas_speedup":paired["speedup"],
            "actual_complete_service_us":complete["control_us"],
            "complete_budget_remaining_us":complete["control_us"]-complete["candidate_us"],
            "native_g1_weight_bytes":18874372,"activation_bytes_per_cta":48*4096*2,
            "interpretation":"G1-only exact core; complete-service ratio is a budget diagnostic, not complete-kernel speedup. Current bucket128 service merges G1/G2. Native weights stay compressed; row gather/scatter, variable experts, G2/postnorm and integration are omitted. No strict lower bound or architecture-family closure.",
        }
        probe.conclude("diagnostic_complete","measured one native exact full-K CUTLASS-pipeline/CuTe-MMA collective adaptation")


if __name__ == "__main__":
    main()
