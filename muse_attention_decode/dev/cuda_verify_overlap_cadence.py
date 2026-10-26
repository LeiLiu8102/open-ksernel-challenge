"""H25: one fixed all-warp producer / four-warp WGMMA overlap schedule.

Reuses H14's exact QK, online-softmax, PV and output fragment code. No CUDA
imports are needed for --source-check. This is a cached-partial diagnostic.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "tools/h100"))


def source() -> str:
    tree = ast.parse((HERE / "cuda_verify_wgmma_probe.py").read_text())
    old = next(ast.literal_eval(n.value) for n in tree.body
               if isinstance(n, ast.Assign)
               and any(isinstance(t, ast.Name) and t.id == "CUDA_SRC" for t in n.targets))
    asm_fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "wgmma_asm")
    namespace = {}
    exec(compile(ast.Module(body=[asm_fn], type_ignores=[]), "h14_asm", "exec"), namespace)
    prefix = old[:old.index('extern "C" __global__')].replace("THREADS = 160", "THREADS = 256")
    begin = old.index("  const int row0 =")
    loop = old.index("  for (int it = 0; it < niter; ++it) {", begin)
    state = old[begin:loop]
    state += r"""
  u32 qa[16];
  if (warp < 4) {
#pragma unroll
    for (int kk = 0; kk < D; kk += 16) {
      const int qi = kk >> 2;
      qa[qi] = *reinterpret_cast<const u32*>(q0 + kk + 2 * t);
      qa[qi + 1] = *reinterpret_cast<const u32*>(q1 + kk + 2 * t);
      qa[qi + 2] = *reinterpret_cast<const u32*>(q0 + kk + 8 + 2 * t);
      qa[qi + 3] = *reinterpret_cast<const u32*>(q1 + kk + 8 + 2 * t);
    }
  }
"""
    qk_begin = old.index("    float score[16];", loop)
    qk_end = old.index("    wg_wait<0>();", qk_begin)
    qk = old[qk_begin:qk_end].replace("    float score[16];\n", "", 1)
    a_begin = qk.index("      const u32 a0 =")
    a_end = qk.index("      const u64 desc =", a_begin)
    qk = qk[:a_begin] + "      const int qi = kk >> 2;\n" + qk[a_end:]
    qk = qk.replace("wgmma32(score, a0, a1, a2, a3, desc, 1)",
                    "wgmma32(score, qa[qi], qa[qi+1], qa[qi+2], qa[qi+3], desc, 1)")
    pv_begin = qk_end + len("    wg_wait<0>();")
    pv_end = old.index("    wg_wait<0>();", pv_begin)
    softmax_pv = old[pv_begin:pv_end].replace("    u32 pp[8];\n", "", 1)
    def ordered(instruction, arrays, wait=False):
        operands = [f'"{("+" if wait else "") + kind}"({name}[{i}])'
                    for name, count, kind in arrays for i in range(count)]
        constraints = ", ".join(operands)
        return f'asm volatile("{instruction};" : {constraints} : : "memory");' if wait else (
            f'asm volatile("{instruction};" : : {constraints} : "memory");')
    q_arrays = (("qa", 16, "r"), ("score", 16, "f"))
    p_arrays = (("pp", 8, "r"), ("outacc", 32, "f"))
    qk = qk.replace("wg_fence();", ordered("wgmma.fence.sync.aligned", q_arrays))
    softmax_pv = softmax_pv.replace("wg_fence();", ordered("wgmma.fence.sync.aligned", p_arrays))
    store = old[old.index("  const long long group =", pv_end):old.rindex("\n}")]
    helpers = r"""
__device__ __forceinline__ void issue_tile(
    unsigned char* raw, const unsigned char* kc, const unsigned char* vc,
    const int* pt, int pt_stride, int b, int h, int token0, int seq) {
  const int tid = threadIdx.x;
  const int which = tid >> 7;
  const int n = (tid & 127) >> 2;
  const int d16 = (tid & 3) * 16;
  const int token = token0 + n;
  const bool valid = token < seq;
  const int row = valid ? pt[b * pt_stride + token] : 0;
  const unsigned char* cache = which == 0 ? kc : vc;
  cp_async_16(raw + which * BN * D + n * D + d16,
              cache + static_cast<long long>(row) * HKV * D + h * D + d16,
              valid ? 16 : 0);
  asm volatile("cp.async.commit_group;" ::: "memory");
}

__device__ __forceinline__ void convert_tile(unsigned char* storage, int buf) {
  const unsigned char* raw = storage + buf * RAW_BYTES;
  half* ks = reinterpret_cast<half*>(storage + 8192 + buf * 12288);
  half* vs = ks + K_HALF;
#pragma unroll
  for (int x = threadIdx.x; x < BN * D; x += THREADS) {
    const int n = x >> 6;
    const int d = x & 63;
    const int ki = n * D + (((d >> 3) ^ (n & 7)) << 3) + (d & 7);
    const int vi = d * 64 + (((n >> 3) ^ (d & 7)) << 3) + (n & 7);
    ks[ki] = fp8_to_half(raw[x]);
    vs[vi] = fp8_to_half(raw[BN * D + x]);
  }
}

extern "C" __global__ __launch_bounds__(THREADS) void verify_overlap_partial(
    const half* q, const unsigned char* kc, const unsigned char* vc,
    const int* page_table, const int* seq_lens,
    float* out, float* out_m, float* out_l, half* tile_probe, int pt_stride) {
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int split = blockIdx.x % SPLITS;
  const int h = (blockIdx.x / SPLITS) % HKV;
  const int b = blockIdx.x / (SPLITS * HKV);
  const int seq = seq_lens[b];
  const int nblk = (seq + BN - 1) / BN;
  const int per = (nblk + SPLITS - 1) / SPLITS;
  const int blk0 = split * per;
  const int blk1 = min(blk0 + per, nblk);
  const int niter = max(0, blk1 - blk0);
  __shared__ __align__(1024) unsigned char storage[32768];
  if (niter <= 0) return;
  issue_tile(storage, kc, vc, page_table, pt_stride, b, h, blk0 * BN, seq);
  asm volatile("cp.async.wait_group 0;" ::: "memory");
  __syncthreads();
  convert_tile(storage, 0);
  __syncthreads();
"""
    cadence = r"""
  for (int it = 0; it < niter; ++it) {
    const int buf = it & 1;
    half* ks = reinterpret_cast<half*>(storage + 8192 + buf * 12288);
    half* vs = ks + K_HALF;
    float score[16];
    u32 pp[8];
    if (warp < 4) {
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
QK
    }
    const bool next = it + 1 < niter;
    if (next) {
      issue_tile(storage + (buf ^ 1) * RAW_BYTES, kc, vc, page_table,
                 pt_stride, b, h, (blk0 + it + 1) * BN, seq);
    }
    if (warp < 4) {
      Q_WAIT
SOFTMAX_PV
    }
    if (next) {
      asm volatile("cp.async.wait_group 0;" ::: "memory");
      __syncthreads();
      convert_tile(storage, buf ^ 1);
      __syncthreads();
    }
    if (warp < 4) {
      P_WAIT
    }
  }
  const int slot = blockIdx.x == 3 ? 0 : (blockIdx.x == 511 ? 1 : -1);
  if (slot >= 0) {
    const int buf = (niter - 1) & 1;
    half* ks = reinterpret_cast<half*>(storage + 8192 + buf * 12288);
    half* vs = ks + K_HALF;
    for (int x = tid; x < BN * D; x += THREADS) {
      const int n = x >> 6;
      const int d = x & 63;
      const int ki = n * D + (((d >> 3) ^ (n & 7)) << 3) + (d & 7);
      const int vi = d * 64 + (((n >> 3) ^ (d & 7)) << 3) + (n & 7);
      tile_probe[(slot * 2) * BN * D + x] = ks[ki];
      tile_probe[(slot * 2 + 1) * BN * D + x] = vs[vi];
    }
  }
  if (warp < 4) {
STORE
  }
}
"""
    cadence = cadence.replace("Q_WAIT", ordered("wgmma.wait_group.sync.aligned 0", q_arrays, True))
    cadence = cadence.replace("P_WAIT", ordered("wgmma.wait_group.sync.aligned 0", p_arrays, True))
    result = prefix + helpers + state + cadence.replace("QK", qk).replace("SOFTMAX_PV", softmax_pv).replace("STORE", store)
    return result.replace("WGMMA32", namespace["wgmma_asm"](32, "score")).replace(
        "WGMMA64", namespace["wgmma_asm"](64, "outacc"))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reps", type=int, default=21)
    parser.add_argument("--source-check", action="store_true")
    args = parser.parse_args()
    cuda = source()
    if args.source_check:
        assert cuda.count('wgmma.mma_async.sync.aligned.m64n32k16') == 1
        assert cuda.count('wgmma.mma_async.sync.aligned.m64n64k16') == 1
        assert cuda.count('extern "C" __global__') == 1
        assert all(s not in cuda for s in ("ready[", "done[", "__cluster", "WGMMA32", "SOFTMAX_PV"))
        print("CPU source assembly passed; CUDA is not compiled; sha256=" + hashlib.sha256(cuda.encode()).hexdigest())
        return

    import numpy as np
    import torch
    from probe import Probe
    sys.path.insert(0, str(HERE))
    import cuda_verify_wgmma_probe as h14
    import cuda_verify_wide_producer as h18
    import h08

    with Probe("H25", __file__) as probe:
        data = h14.h11.reference.generate_input(batch=16, ctx=80000, heads="tp8",
            layer="full", page=1, q_len=8, spread="agentic", dist="coherent", seed=20261025)
        q = data["qkv"][..., :1024].reshape(16, 8, 2, 8, 64).float()
        q = q.permute(0, 2, 1, 3, 4).reshape(16, 2, 64, 64)
        scale = data["config"]["qk_scale_factor"] * data["config"]["sm_scale"] * h14.h11.LOG2E * float(data["k_scale"])
        q = (q * torch.rsqrt(q.square().mean(-1, keepdim=True) + 1e-5) * scale).half().contiguous()
        outputs = h14.h11.alloc_outputs()
        tile_probe = torch.empty((2, 2, 32, 64), dtype=torch.float16, device="cuda")
        module = probe.compile(cuda, options=("--std=c++17", "-arch=sm_90a", "--use_fast_math"))
        fn = module.get_function("verify_overlap_partial")
        args_gpu = tuple(np.uint64(x.data_ptr()) for x in (q, data["k_cache"], data["v_cache"],
            data["page_table"], data["seq_lens"], *outputs, tile_probe)) + (np.int32(data["page_table"].stride(0)),)
        launch = lambda: probe.launch(fn, (512,), (256,), args_gpu)
        with probe.phase("checking"):
            resources = probe.resources("overlap", fn, threads=256)
            probe.check("resource_capacity", resources["local_bytes"] == 0 and resources["ctas_per_sm"] >= 2,
                observed=resources, reason="The fixed overlap hypothesis requires spill-free >=2 CTA/SM residency.")
            launch()
            torch.cuda.synchronize()
            for slot, (b, h, split) in enumerate(((0, 0, 3), (15, 1, 15))):
                tile_ref = h18._last_tile_reference(data, b, h, split)
                probe.check(f"conversion_exact_{slot}", torch.equal(tile_probe[slot], tile_ref))
                rm, rl, ro = h14.h11.partial_reference(data, q, b, h, split)
                go, gm, gl = (outputs[0][b, h, split], outputs[1][b, h, split], outputs[2][b, h, split])
                error = h14.rel_l2(go / gl[:, None], ro / rl[:, None])
                logmass_error = float(((gm + torch.log2(gl)) - (rm + torch.log2(rl))).abs().max())
                probe.check(f"partial_{b}_{h}_{split}", bool(torch.isfinite(go).all() and torch.isfinite(gm).all()
                    and torch.isfinite(gl).all()) and error <= 3e-3 and logmass_error <= 3e-3,
                    observed={"normalized_l2": error, "max_logmass_error": logmass_error,
                    "sum_l2": h14.rel_l2(gl, rl), "max_abs_m": float((gm-rm).abs().max())})
            saved = tuple(x.clone() for x in (*outputs, tile_probe))
            launch()
            torch.cuda.synchronize()
            probe.check("repeat_exact", all(torch.equal(x, y) for x, y in zip((*outputs, tile_probe), saved)))
            lengths = [int(x) for x in data["seq_lens"].tolist()]
            tiles = 2 * sum((x + 31) // 32 for x in lengths)
            probe.result["work"] = {"seq_lens": lengths, "tiles": tiles,
                "raw_valid_bytes": 256 * sum(lengths), "converted_store_bytes": 8192 * tiles,
                "page_lane_loads": 256 * tiles, "qk_wgmma": 4 * tiles, "pv_wgmma": 2 * tiles,
                "cta_barriers": 2 * tiles, "cuda_sha256": hashlib.sha256(cuda.encode()).hexdigest()}
            h08.kernel_fn(data)
            torch.cuda.synchronize()
            compiled = h08._STATE["k"]
            probe.result["incumbent_resources"] = {"registers": compiled.n_regs,
                "spills": compiled.n_spills, "shared_bytes": compiled.metadata.shared,
                "plan": h08.PLANS[(16, 8, 16, 2, False, 1)],
                "ptx_mma_sync": compiled.asm.get("ptx", "").count("mma.sync"),
                "ptx_wgmma": compiled.asm.get("ptx", "").count("wgmma.mma_async")}
            probe.save()
        timing = probe.paired("partial_vs_h08_complete", launch, lambda: h08.kernel_fn(data), reps=args.reps)
        passed = timing["ratio_valid"] and timing["candidate_us"] <= 168.25534198086874 and timing["speedup"] >= 1.10
        probe.check("partial_headroom", passed, kind="diagnostic", observed=timing,
            reason="Partial <=168.255us and >=1.10x complete H08 leave a 9us estimated integration reserve.")
        probe.conclude("promising" if passed else "implementation_failed",
            "Fixed cooperative producer / WGMMA overlap passed headroom gates." if passed else
            "Fixed cooperative producer / WGMMA cadence misses headroom; no depth/layout sweep.")


if __name__ == "__main__":
    main()
