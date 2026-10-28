"""H48: one production Hopper TMA/RS mixed-input instance, native K16 scales."""
from __future__ import annotations
import ctypes
import hashlib
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from h45_native_k16_g1 import ROOT, MOE, CONTROL, load
SOURCE=HERE/"h47_native_rs_g1.cu"
VENDOR=HERE/"h46_cutlass"
M,N,K,REPS=48,8192,4096,96


def elf_calls(path):
    # CPU-only, bounded CUDA ELF callgraph extraction; no full disassembly output.
    import struct
    binary=Path(path).read_bytes()
    result={"sha256":hashlib.sha256(binary).hexdigest(),"cuda_elfs":[]}
    base=binary.find(b"\x7fELF",1)
    while base>=0:
        if binary[base+4:base+6]==b"\x02\x01" and struct.unpack_from("<H",binary,base+18)[0]==190:
            offset=struct.unpack_from("<Q",binary,base+40)[0]
            ents,count,stridx=struct.unpack_from("<HHH",binary,base+58)
            sections=[struct.unpack_from("<IIQQQQIIQQ",binary,base+offset+i*ents) for i in range(count)]
            names=binary[base+sections[stridx][4]:base+sections[stridx][4]+sections[stridx][5]]
            def name(section):return names[section[0]:].split(b"\0",1)[0].decode()
            item={"offset":base,"undefined_device_functions":[],"kernel_callees":[],"callgraph_u32":[]}
            for table in (section for section in sections if section[1]==2):
                strings_section=sections[table[6]]
                strings=binary[base+strings_section[4]:base+strings_section[4]+strings_section[5]]
                symbols=[]
                for k in range(0,table[5],table[9]):
                    value=struct.unpack_from("<IBBHQQ",binary,base+table[4]+k)
                    symbol=strings[value[0]:].split(b"\0",1)[0].decode(errors="replace")
                    symbols.append((symbol,value[1]&15,value[3]))
                item["undefined_device_functions"] += [symbol for symbol,typ,section in symbols if symbol and typ==2 and section==0]
                for section in sections:
                    if name(section)==".nv.callgraph":
                        data=binary[base+section[4]:base+section[4]+section[5]]
                        words=list(struct.unpack("<"+"I"*(len(data)//4),data));item["callgraph_u32"]=words
                        for caller,callee in zip(words[::2],words[1::2]):
                            if caller<len(symbols) and callee<len(symbols) and "device_kernel" in symbols[caller][0]:
                                item["kernel_callees"].append({"caller_symbol":caller,"callee_symbol":callee,"callee":symbols[callee][0]})
            result["cuda_elfs"].append(item)
        base=binary.find(b"\x7fELF",base+1)
    return result


def compile_once(probe):
    import flashinfer
    data=Path(flashinfer.__file__).parent/"data"
    output=probe.output.parent/"h48_native.so"
    argv=["/usr/local/cuda/bin/nvcc","-shared","-Xcompiler=-fPIC","-arch=sm_90a","-std=c++17","-O3",
          "--expt-relaxed-constexpr","--ptxas-options=-v","-DNDEBUG","-I"+str(VENDOR),"-I"+str(data/"cutlass/include"),
          "-I"+str(data/"cccl/libcudacxx/include"),"-I"+str(data/"cccl/cub"),"-I"+str(data/"cccl/thrust"),
          str(SOURCE),"-o",str(output),"-lcuda","-lcudart"]
    with probe.phase("compiling"):
        begin=time.monotonic()
        process=subprocess.Popen(argv,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,start_new_session=True)
        try:
            output_text,_=process.communicate(timeout=120)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid,signal.SIGTERM)
            try: output_text,_=process.communicate(timeout=5)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid,signal.SIGKILL);output_text,_=process.communicate()
            print(output_text,flush=True)
            raise RuntimeError("single production RS instance exceeded120s; compiler group terminated")
        probe.result["compilation"]={"argv":argv,"seconds":time.monotonic()-begin,"returncode":process.returncode,"stdout":output_text}
        print(output_text,flush=True);probe.save()
        probe.check("single_instance_compilation",process.returncode==0,observed=probe.result["compilation"])
    return output


def main():
    from probe import Probe
    with Probe("H48",__file__) as probe:
        import torch
        from bench import Timer
        torch.backends.cuda.matmul.allow_tf32=False
        ref=load(MOE/"reference.py","moe_ref_h46")
        nvfp4=load(MOE/"nvfp4.py","moe_nvfp4_h46")
        prod=load(CONTROL,"moe_prod_h46")
        sources=[SOURCE,*sorted(VENDOR.rglob("*.hpp"))]
        probe.result["source"]={"single_factor":"add -DNDEBUG; no algorithm or header changes","control_sha256":hashlib.sha256(CONTROL.read_bytes()).hexdigest(),
            "sha256":{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
            "instances":1,"auxiliary_kernels":"native1 plus cached H44 proxy module2 (postnorm unused)","backend":"CUTLASS production GemmUniversalAdapter / TMA warp-specialized RS mixed-input",
            "native_changes":"four raw E4M3 scale columns perK64, perK16 register scale view/copy, mature E2M1-to-BF16 LUT, direct exact scale multiply; global FP32 epilogue",
            "retained":"production TMA Q/X/SF loads and PipelineTmaAsync; RS register prefetch/retile/conversion, WGMMA consumer mainloop; standard kernel scheduling/TMA output epilogue",
            "omitted":"variable experts, route gather/scatter, fused G2 and postnorm; fixed contiguous M48 cohort"}
        library=ctypes.CDLL(str(compile_once(probe)))
        ptr=ctypes.c_void_p
        library.h46_create.argtypes=[ptr,ptr,ptr,ptr,ptr,ctypes.POINTER(ctypes.c_int)];library.h46_create.restype=ptr
        library.h46_run.argtypes=[ptr,ptr];library.h46_run.restype=ctypes.c_int
        library.h46_swiglu.argtypes=[ptr,ptr,ptr,ptr,ptr];library.h46_swiglu.restype=ctypes.c_int
        library.h46_destroy.argtypes=[ptr]
        library.h46_shared_bytes.restype=ctypes.c_int;library.h46_threads.restype=ctypes.c_int
        library.h46_resources.argtypes=[ctypes.POINTER(ctypes.c_int)];library.h46_resources.restype=ctypes.c_int
        attributes=(ctypes.c_int*7)()
        status=library.h46_resources(attributes)
        probe.check("resource_query",status==0,observed=status)
        resources=dict(zip(("registers","local_bytes","static_shared_bytes","max_dynamic_shared_bytes","ctas_per_sm","dynamic_shared_bytes","threads"),attributes))
        probe.result["resources"]["native_rs"]=resources
        probe.check("resource_capacity",resources["ctas_per_sm"]>=1 and resources["dynamic_shared_bytes"]<=resources["max_dynamic_shared_bytes"] and resources["threads"]<=1024,observed=resources)
        weights=ref.generate_weights(ref.WEIGHTS_SEED);state=prod.prepare(weights)
        probe.check("control_fast_path",bool(state.get("mine")))
        q0,sf0,gs=weights["w13"][0],weights["w13_sf"][0],weights["w13_gs"][:1]
        def interleave(tensor):return tensor.view(2,128,32,-1).permute(1,0,2,3).contiguous().view(8192,-1)
        q=interleave(q0)
        sf=interleave(sf0.view(torch.uint8)).T.contiguous()
        restored_q=q.view(128,2,32,-1).permute(1,0,2,3).contiguous().view_as(q0)
        restored_sf=sf.T.contiguous().view(128,2,32,-1).permute(1,0,2,3).contiguous().view_as(sf0.view(torch.uint8))
        probe.check("lossless_repack",torch.equal(q0,restored_q) and torch.equal(sf0.view(torch.uint8),restored_sf))
        data=prod._gen_input(M,440000+M);x=data["hidden_states"]
        actual=prod._gen_input(128,440000+M);actual["hidden_states"][:M].copy_(x)
        actual["topk_ids"].fill_(32);actual["topk_ids"][:M,0].zero_()
        actual["topk_weights"].zero_();actual["topk_weights"][:M,0].fill_(1.)
        probe.result["actual_control"]={"tokens":128,"hot_expert_rows":48,"bucket":prod._bucket(128),"plan":state["plans"][prod._bucket(128)]}
        physical=torch.empty((8192,48),device="cuda",dtype=torch.float32)
        raw=torch.empty((48,8192),device="cuda",dtype=torch.float32)
        out=torch.empty((48,4096),device="cuda",dtype=torch.bfloat16)
        def stream():return torch.cuda.current_stream().cuda_stream
        handles=[]
        def create(input_x,scales):
            code=ctypes.c_int(-1)
            handle=library.h46_create(q.data_ptr(),scales.data_ptr(),input_x.data_ptr(),physical.data_ptr(),stream(),ctypes.byref(code))
            probe.check("initialize_"+str(len(handles)),bool(handle) and code.value==0,observed={"status":code.value})
            handles.append(handle);return handle
        native=create(x,sf)
        def launch(handle=native,global_scale=gs,raw_out=None):
            status=library.h46_run(handle,stream())
            if status:raise RuntimeError("production GEMM run status="+str(status))
            status=library.h46_swiglu(physical.data_ptr(),global_scale.data_ptr(),out.data_ptr(),0 if raw_out is None else raw_out.data_ptr(),stream())
            if status:raise RuntimeError("SwiGLU CUDA launch status="+str(status))
            return out
        def compare(name,output,expected,tolerance):
            delta=output.float()-expected.float();row_norm=expected.float().norm(dim=-1)
            err=float(delta.norm()/expected.float().norm().clamp_min(1e-12))
            worst=float((delta.norm(dim=-1)/torch.maximum(row_norm,row_norm.mean()*.1).clamp_min(1e-12)).max())
            probe.check(name,bool(torch.isfinite(output).all()) and err<=tolerance and worst<=5*tolerance,
                observed={"relative_l2":err,"worst_row":worst,"tolerance":tolerance})
        try:
            with probe.phase("checking"):
                onehot=torch.zeros_like(x)
                for row,col in enumerate((0,15,16,63,64,2047,2048,4095)):onehot[row,col]=float(2**(row%4))
                stress=sf0.view(torch.uint8).clone()
                for row,code in enumerate((0,1,7,8,64,126,128,129)):stress[row,:]=code
                stress_sf=interleave(stress).T.contiguous();stress_gs=torch.full_like(gs,.37)
                stress_w=nvfp4.dequantize(q0,stress.view(torch.float8_e4m3fn),stress_gs[0])
                stress_handle=create(onehot,stress_sf)
                launch(stress_handle,stress_gs,raw)
                compare("onehot_full_k_scale_boundaries",raw,onehot.float()@stress_w.T,1e-6)
                exact_w=nvfp4.dequantize(q0,sf0,gs[0]);expected_raw=x.float()@exact_w.T
                expected=torch.nn.functional.silu(expected_raw[:,:4096])*expected_raw[:,4096:]
                launch(raw_out=raw)
                compare("random_exact_g1",raw,expected_raw,1e-4)
                compare("random_exact_swiglu",out,expected,3e-3)
                saved=out.clone();launch();probe.check("native_repeat",torch.equal(out,saved))
                control_out=prod.kernel_fn(actual,state);ok,message=ref.check_implementation(actual,control_out,weights)
                probe.check("actual_control_correct",ok,observed=message)
                probe.check("actual_route_count",int((actual["topk_ids"]==0).sum())==48)
                probe.check("actual_nonlocal_zero",bool((control_out[M:]==0).all()))
            # Comparable prebuilt proxy, including its actual separate SwiGLU launch.
            import cupy as cp
            import numpy as np
            from h44_cublas_cohort import SOURCE as AUX_SOURCE
            auxiliary=probe.compile(AUX_SOURCE,options=("--std=c++17","-arch=sm_90a"))
            activation=auxiliary.get_function("activate")
            bf16_w=exact_w.to(torch.bfloat16).contiguous()
            h=torch.empty((48,8192),device="cuda",dtype=torch.bfloat16);proxy=torch.empty_like(out)
            def cublas():
                torch.mm(x,bf16_w.T,out=h)
                probe.launch(activation,((48*4096+255)//256,),(256,),tuple(np.uint64(t.data_ptr()) for t in (h,proxy))+(np.int32(48),))
                return proxy
            compare("cublas_proxy_swiglu",cublas(),expected,1.5e-2)
            # Exact prior production instance, same q/scales/x and real output work.
            old_binary=Path("/home/lei1liu/okc-ws/decode-h47-native-rs-alias-20261027/h100_out/runs/q-053d6c36a29f4cb3b117e3c6caabb6ba/h47_native.so")
            expected_hash="a2efd5762c7a2ed7fd880caaf0ef903e2f08762538df64dc1486208c7edf5dc5"
            probe.check("frozen_h47_binary",old_binary.is_file() and hashlib.sha256(old_binary.read_bytes()).hexdigest()==expected_hash)
            old=ctypes.CDLL(str(old_binary))
            old.h46_create.argtypes=library.h46_create.argtypes;old.h46_create.restype=ptr
            old.h46_run.argtypes=[ptr,ptr];old.h46_run.restype=ctypes.c_int
            old.h46_swiglu.argtypes=library.h46_swiglu.argtypes;old.h46_swiglu.restype=ctypes.c_int
            old.h46_destroy.argtypes=[ptr]
            old_physical=torch.empty_like(physical);old_out=torch.empty_like(out)
            old_status=ctypes.c_int(-1)
            old_handle=old.h46_create(q.data_ptr(),sf.data_ptr(),x.data_ptr(),old_physical.data_ptr(),stream(),ctypes.byref(old_status))
            probe.check("frozen_h47_initialize",bool(old_handle) and old_status.value==0,observed=old_status.value)
            def old_launch():
                status=old.h46_run(old_handle,stream())
                if status:raise RuntimeError("frozen H47 GEMM status="+str(status))
                status=old.h46_swiglu(old_physical.data_ptr(),gs.data_ptr(),old_out.data_ptr(),0,stream())
                if status:raise RuntimeError("frozen H47 SwiGLU status="+str(status))
                return old_out
            compare("frozen_h47_strict_swiglu",old_launch(),expected,3e-3)
            probe.result["codegen"]={"old_binary_sha256":expected_hash,
                "release_c7510_count":probe.result["compilation"]["stdout"].count("C7510"),
                "debug_c7510_count":1,
                "old_confirmed_callee":"production kernel -> __assertfail, .nv.callgraph symbol3->35; debug strings subbyte x.idx_==0 and swizzle alignment",
                "new_binary_sha256":hashlib.sha256((probe.output.parent/"h48_native.so").read_bytes()).hexdigest()}
            probe.result["codegen"]["debug_elf"]=elf_calls(old_binary)
            release_elf=elf_calls(probe.output.parent/"h48_native.so")
            probe.result["codegen"]["release_elf"]=release_elf
            assert_callees=[call for elf in release_elf["cuda_elfs"] for call in elf["kernel_callees"] if call["callee"]=="__assertfail"]
            probe.check("release_assert_call_removed",not assert_callees,kind="diagnostic",observed=assert_callees)
            timer=Timer(REPS)
            try:
                release_pair=probe.paired("release_vs_frozen_h47",launch,old_launch,reps=REPS,timer=timer)
            finally:
                old.h46_destroy(old_handle)
            paired=probe.paired("native_rs_vs_cublas_g1_swiglu",launch,cublas,reps=REPS,timer=timer)
            complete=probe.paired("native_rs_g1_vs_actual_complete",launch,lambda:prod.kernel_fn(actual,state),reps=REPS,timer=timer)
            probe.check("timing_positive",paired["ratio_valid"] and complete["ratio_valid"])
            probe.result["summary"]={"release_vs_h47_speedup":release_pair["speedup"],"frozen_h47_us":release_pair["control_us"],"release_paired_us":release_pair["candidate_us"],"native_g1_swiglu_us":paired["candidate_us"],"cublas_proxy_us":paired["control_us"],
                "native_over_cublas_speedup":paired["speedup"],"actual_t128_service_us":complete["control_us"],
                "remaining_complete_budget_us":complete["control_us"]-complete["candidate_us"],
                "interpretation":"Exact full-K production RS core plus a real auxiliary materialized FP32 epilogue/SwiGLU; G1-only is not complete service or layer speedup. Native packed weights retained. Variable route gather/scatter/G2/postnorm and integration remain unimplemented."}
            probe.conclude("diagnostic_complete","one production TMA/RS mixed-input instance with exact nativeK16 scale adaptation measured")
        finally:
            for handle in handles:library.h46_destroy(handle)


if __name__=="__main__":main()
