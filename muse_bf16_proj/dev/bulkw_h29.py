"""H29: exact o M8 geometry, bulk-W transport versus direct packed loads.

A transport diagnostic, not a complete projection or a proven kernel lower bound.
Weights are losslessly tile-packed offline; both paths consume all identical bytes.
"""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/h100"))
from probe import Probe

GRID, THREADS, STAGES, STAGE_BYTES = 128, 128, 8, 16384
SMEM = 2 * STAGE_BYTES
SRC = r'''
typedef unsigned int u32;
typedef unsigned long long u64;
struct alignas(16) V { u32 x,y,z,w; };
extern __shared__ __align__(128) unsigned char ring[];
__device__ __forceinline__ u32 addr(const void* p) {
  u32 a; asm("{ .reg .u64 t; cvta.to.shared.u64 t,%1; cvt.u32.u64 %0,t; }"
            : "=r"(a) : "l"(p)); return a;
}
__device__ __forceinline__ V global_load(const void* p) {
  V v; asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3},[%4];"
    : "=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w) : "l"(p) : "memory"); return v;
}
__device__ __forceinline__ V shared_load(const void* p) {
  V v; asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3},[%4];"
    : "=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w) : "r"(addr(p)) : "memory"); return v;
}
__device__ __forceinline__ void issue(const char* w, int p, u32 bar) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _,[%0],16384;"
               :: "r"(bar) : "memory");
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes "
               "[%0],[%1],16384,[%2];"
               :: "r"(addr(ring+(p&1)*16384)),"l"(w+p*16384),"r"(bar) : "memory");
}
__device__ __forceinline__ void wait(u32 bar, int phase) {
  asm volatile("{ .reg .pred done; H29_WAIT: "
    "mbarrier.try_wait.parity.shared::cta.b64 done,[%0],%1; "
    "@!done bra H29_WAIT; }" :: "r"(bar),"r"(phase) : "memory");
}
template<bool BULK> __device__ void run(const char* w, V* out) {
  __shared__ __align__(8) u64 bars[2];
  const int tid=threadIdx.x;
  w += (u64)blockIdx.x*8*16384;
  const u32 b0=addr(&bars[0]),b1=addr(&bars[1]);
  if (BULK) {
    if(tid<2) asm volatile("mbarrier.init.shared::cta.b64 [%0],1;"
                            :: "r"(tid?b1:b0) : "memory");
    __syncthreads();
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    if(tid==0) { issue(w,0,b0); issue(w,1,b1); }
  }
  V sum={0,0,0,0};
#pragma unroll 1
  for(int p=0;p<8;++p) {
    if(BULK) wait((p&1)?b1:b0,(p>>1)&1);
#pragma unroll
    for(int q=0;q<8;++q) {
      const int offset=(q*128+tid)*16;
      const V v=BULK ? shared_load(ring+(p&1)*16384+offset)
                     : global_load(w+p*16384+offset);
      sum.x+=v.x; sum.y+=v.y; sum.z+=v.z; sum.w+=v.w;
    }
    if(BULK) {
      __syncthreads(); // all 128 consumers release the reused slot
      if(tid==0 && p+2<8) issue(w,p+2,(p&1)?b1:b0);
    }
  }
  out[blockIdx.x*128+tid]=sum;
  if(BULK) {
    __syncthreads();
    if(tid<2) asm volatile("mbarrier.inval.shared::cta.b64 [%0];"
                            :: "r"(tid?b1:b0) : "memory");
  }
}
extern "C" __global__ __launch_bounds__(128) void h29_bulk(const char* w,V* out) { run<true>(w,out); }
extern "C" __global__ __launch_bounds__(128) void h29_direct(const char* w,V* out) { run<false>(w,out); }
'''


def main():
    import numpy as np
    import torch
    with Probe("H29", __file__) as probe:
        module = probe.compile(SRC, options=("--std=c++17", "-arch=sm_90a"))
        bulk, direct = (module.get_function("h29_" + k) for k in ("bulk", "direct"))
        gen = torch.Generator(device="cuda").manual_seed(20261025)
        w = (torch.randn((8192, 1024), generator=gen, device="cuda") / 32).to(torch.bfloat16)
        packed = w.reshape(128, 64, 8, 128).permute(0, 2, 1, 3).contiguous()
        words = packed.view(torch.int32).reshape(128, 8, 8, 128, 4)
        expected = words.to(torch.int64).sum(dim=(1, 2)).to(torch.int32)
        outputs = [torch.empty_like(expected) for _ in range(2)]
        def invoke(kernel, output, smem):
            probe.launch(kernel, (GRID,), (THREADS,),
                         (np.uint64(packed.data_ptr()), np.uint64(output.data_ptr())), shared_mem=smem)
        candidate = lambda: invoke(bulk, outputs[0], SMEM)
        control = lambda: invoke(direct, outputs[1], 0)
        with probe.phase("checking"):
            restored = packed.permute(0, 2, 1, 3).reshape_as(w)
            probe.check("lossless_pack", torch.equal(restored, w), reason="all BF16 weight bits preserved")
            for name, kernel, smem in (("bulk", bulk, SMEM), ("direct", direct, 0)):
                res = probe.resources(name, kernel, threads=THREADS, dynamic_shared=smem)
                probe.check(name + "_capacity", res["ctas_per_sm"] >= 1 and res["block_capacity"] >= GRID,
                            observed=res, reason="128 ordinary CTAs fit device capacity; no cooperative launch")
                probe.check(name + "_spill", res["local_bytes"] == 0, observed=res["local_bytes"],
                            reason="the transport comparison must not measure local-memory spill traffic")
            candidate(); control()
            probe.check("bulk_exact", torch.equal(outputs[0], expected), reason="all 65536 u32 lane sums exact")
            probe.check("direct_exact", torch.equal(outputs[1], expected), reason="same packed source and consumer arithmetic")
            first = outputs[0].clone(); candidate()
            probe.check("repeat", torch.equal(first, outputs[0]), reason="two bulk launches bitwise repeat")
        timing = probe.paired("o_m8_transport", candidate, control, reps=64)
        gate = (timing["ratio_valid"] and timing["candidate_us"] <= 6.46
                and timing["speedup"] >= 1 / 0.95 and timing["delta_us"] <= -0.2)
        probe.check("transport_margin", gate, kind="diagnostic", observed=timing,
                    reason="<=6.46us, >=5% and >=0.2us transport margin; no full-kernel promotion claim")
        probe.conclude("promising" if gate else "implementation_failed",
                       "Fixed bulk-W schedule warrants one core-restoration proposal" if gate else
                       "Stop this fixed transport schedule; no parameter sweep or architecture-wide impossibility claim")


if __name__ == "__main__":
    main()
