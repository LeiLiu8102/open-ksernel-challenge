"""H44: prebuilt BF16 GEMM service diagnostic; not a compressed NVFP4 candidate."""
from __future__ import annotations
import hashlib
import importlib.util
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[2]
MOE = ROOT / "muse_moe_w4a16"
CONTROL = MOE / "dev/versions/submission_h31_static.py"
sys.path[:0] = [str(ROOT / "tools/h100"), str(MOE)]
MS = (32, 48, 64, 96)
REPS = 96
SOURCE = r'''
#include <cuda_bf16.h>
extern "C" __global__ void activate(const __nv_bfloat16* h, __nv_bfloat16* a, int m) {
  int j = blockIdx.x * blockDim.x + threadIdx.x;
  if (j >= m * 4096) return;
  int r = j / 4096, c = j % 4096;
  float g = __bfloat162float(h[r * 8192 + c]);
  float u = __bfloat162float(h[r * 8192 + 4096 + c]);
  a[j] = __float2bfloat16((g / (1.0f + expf(-g))) * u);
}
extern "C" __global__ void postnorm(const __nv_bfloat16* y, const float* nw, __nv_bfloat16* o) {
  __shared__ float sums[256];
  int row = blockIdx.x, t = threadIdx.x;
  float sum = 0.0f;
  for (int c=t;c<4096;c+=256) {
    float v = __bfloat162float(y[row*4096+c]) * nw[c]; sum += v*v;
  }
  sums[t] = sum; __syncthreads();
  for (int d=128;d;d>>=1) { if(t<d) sums[t]+=sums[t+d]; __syncthreads(); }
  float scale = rsqrtf(sums[0] / 4096.0f + 1.e-8f);
  for(int c=t;c<4096;c+=256)
    o[row*4096+c] = __float2bfloat16(__bfloat162float(y[row*4096+c])*nw[c]*scale);
}
'''


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def main():
    from probe import Probe
    with Probe("H44", __file__) as probe:
        import numpy as np
        import torch
        from bench import Timer
        ref = load(MOE / "reference.py", "moe_reference_h44")
        nvfp4 = load(MOE / "nvfp4.py", "moe_nvfp4_h44")
        prod = load(CONTROL, "moe_control_h44")
        probe.result["source"] = {
            "control_sha256": hashlib.sha256(CONTROL.read_bytes()).hexdigest(),
            "gemm_compilation_instances": 0,
            "auxiliary_compilation": "one NVRTC translation unit with two pointwise kernels",
            "backend": "prebuilt torch.mm / cuBLAS BF16",
            "semantics": "untimed NVFP4 dequantization and BF16 rounding; diagnostic only",
            "torch_version": torch.__version__,
        }
        weights = ref.generate_weights(ref.WEIGHTS_SEED)
        state = prod.prepare(weights)
        probe.check("control_fast_path", bool(state.get("mine")))
        w1 = nvfp4.dequantize(weights["w13"][0], weights["w13_sf"][0], weights["w13_gs"][0]).to(torch.bfloat16).contiguous()
        w2 = nvfp4.dequantize(weights["w2"][0], weights["w2_sf"][0], weights["w2_gs"][0]).to(torch.bfloat16).contiguous()
        nw = (1.0 + weights["post_norm_w"].float()).contiguous()
        module = probe.compile(SOURCE, options=("--std=c++17", "-arch=sm_90a"))
        activation, norm = module.get_function("activate"), module.get_function("postnorm")
        probe.resources("activation", activation, threads=256)
        probe.resources("postnorm", norm, threads=256)
        rows = []
        for m in MS:
            data = prod._gen_input(m, 440000 + m)
            data["topk_ids"].fill_(32)
            data["topk_ids"][:, 0].zero_()
            data["topk_weights"].zero_()
            data["topk_weights"][:, 0].fill_(1.)
            x = data["hidden_states"]
            h = torch.empty((m, 8192), device="cuda", dtype=torch.bfloat16)
            a = torch.empty((m, 4096), device="cuda", dtype=torch.bfloat16)
            y, out = torch.empty_like(a), torch.empty_like(a)
            def g1(): torch.mm(x, w1.T, out=h)
            def act(): probe.launch(activation, ((m*4096+255)//256,), (256,), (np.uint64(h.data_ptr()), np.uint64(a.data_ptr()), np.int32(m)))
            def g2(): torch.mm(a, w2.T, out=y)
            def post(): probe.launch(norm, (m,), (256,), (np.uint64(y.data_ptr()), np.uint64(nw.data_ptr()), np.uint64(out.data_ptr())))
            def core():
                g1(); act(); g2()
            def service():
                core(); post()
                return out
            with probe.phase("checking"):
                control_out = prod.kernel_fn(data, state)
                ok, message = ref.check_implementation(data, control_out, weights)
                probe.check(f"m{m}_control_correct", ok, observed=message)
                candidate = service().clone()
                ok, message = ref.check_implementation(data, candidate, weights)
                probe.check(f"m{m}_service_correct", ok, observed=message, reason="same formal checker despite diagnostic weight materialization")
                probe.check(f"m{m}_repeat", torch.equal(candidate, service()), reason="same-input deterministic BF16 service")
            timer = Timer(REPS)
            full = probe.paired(f"m{m}_complete", service, lambda: prod.kernel_fn(data, state), reps=REPS, timer=timer)
            probe.check(f"m{m}_positive", full["ratio_valid"])
            margin = probe.paired(f"m{m}_norm_increment", service, core, reps=REPS, timer=timer)
            stages = {}
            for name, fn in (("g1", g1), ("activation", act), ("g2", g2), ("postnorm", post)):
                graph = timer._graph(fn)
                samples = [v-timer.overhead for v in timer._replays(graph, 32)]
                stages[name] = {"median_us": statistics.median(samples), "samples_us": samples}
            rows.append({"m": m, "complete": full, "postnorm_increment": margin, "isolated_stages": stages})
            probe.result["rows"] = rows
            probe.save()
        primary = next(r for r in rows if r["m"] == 48)
        probe.result["summary"] = {
            "primary_m48_speedup": primary["complete"]["speedup"],
            "primary_m48_candidate_us": primary["complete"]["candidate_us"],
            "primary_m48_control_us": primary["complete"]["control_us"],
            "native_weight_bytes": 28311560,
            "materialized_bf16_weight_bytes": 100663296,
            "flops_m48": 4831838208,
            "interpretation": "Complete measured service is a semantic/traffic diagnostic. BF16 materialization is prohibited as a submitted weight representation. Native timed decode/scale remains unimplemented. Isolated stages cannot be added as a rigorous fused-kernel bound. One cohort does not establish full-layer gain or close native NVFP4 GEMM families.",
            "next_gate": "A positive complete paired margin supports native K16 conversion work; otherwise compare GEMM service and 3.56x byte inflation before selecting an exact mixed-input single-instance core. No universal ingredient-size rejection threshold.",
        }
        probe.conclude("diagnostic_complete", "prebuilt full-K production GEMM cohort measured without whole-library JIT")


if __name__ == "__main__":
    main()
