"""H44 OFFLINE / NOT RUN: shared-W traffic floor with cold production G1.

CPU source assembly only; no NVRTC compilation, device correctness, resource or
performance evidence exists. This is an incomplete diagnostic, not a candidate.
A fresh review and committed queue manifest are required before any GPU run.
"""
from __future__ import annotations
import ast
import hashlib
from pathlib import Path
import struct
import sys

HERE = Path(__file__).resolve().parent
BASE = HERE / "versions/submission_h40_static.py"

KERNEL = r"""
__device__ __forceinline__ U4 sw_read(const void* p) {
  U4 a; u32 s = smem_u32(p);
  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(a.x), "=r"(a.y), "=r"(a.z), "=r"(a.w) : "r"(s) : "memory");
  return a;
}
__device__ __forceinline__ u32 sw_xor(U4 a) { return a.x ^ a.y ^ a.z ^ a.w; }
__device__ __forceinline__ void sw_wait(int n) {
  switch(n) {
    case 7: cp_wait<7>(); break; case 6: cp_wait<6>(); break;
    case 5: cp_wait<5>(); break; case 4: cp_wait<4>(); break;
    case 3: cp_wait<3>(); break; case 2: cp_wait<2>(); break;
    case 1: cp_wait<1>(); break; default: cp_wait<0>();
  }
}
__device__ __forceinline__ void sw_issue_w(const U4* wq, int e, int tgi, int grp) {
  const int lane = threadIdx.x & 31;
  u32 sb = smem_u32(dsmem);
#pragma unroll
  for (int r = 0; r < 4; ++r) {
    const U4* p = wq + ((size_t)e * 512 + tgi * 4 + r) * 2048 + grp * 32 + lane;
    cp_async16(sb + (((grp & 7) * 4 + r) * 32 + lane) * 16, p);
  }
  cp_commit();
}
__device__ __forceinline__ u32 sw_decode(const U4* sf, int e, int tgi, int col0,
                                        int grp, U4 (&sc)[4], U4* probe) {
  const int lane = threadIdx.x & 31;
  u32 result = 0;
#pragma unroll
  for (int r = 0; r < 4; ++r) {
    if ((grp & 7) == 0) sc[r] = ld_nc(sf + ((size_t)e * 512 + tgi * 4 + r) * 256 + (grp >> 3) * 32 + lane);
    const U4 w = sw_read((char*)dsmem + (((grp & 7) * 4 + r) * 32 + lane) * 16);
    const u32 words[4] = {w.x, w.y, w.z, w.w};
    u32 sl, sh; group_scales(sc[r], grp & 7, sl, sh);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const u32 q = words[j];
      U4 a;
      a.x = bmul(q & 0x81C081C0u, sl);
      a.y = bmul((q << 3) & 0x81C081C0u, sh);
      a.z = bmul(((q << 6) & 0x01C001C0u) | ((q << 2) & 0x80008000u), sl);
      a.w = bmul(((q >> 3) & 0x01C001C0u) | ((q << 1) & 0x80008000u), sh);
      *((U4*)((char*)dsmem + 16384) + ((((grp & 1) * 4 + r) * 4 + j) * 32 + lane)) = a;
      result ^= sw_xor(a);
      if (e == 16 && tgi == 0 && col0 == 0 && (grp == 0 || grp == 63))
        probe[((((grp == 63) * 4 + r) * 4 + j) * 32 + lane)] = a;
    }
  }
  return result;
}
__device__ __forceinline__ void sw_issue_x(const u16* src, const int* lst, int col0, int ce, int grp) {
  const int lane = threadIdx.x & 31, consumer = (threadIdx.x >> 5) - 1;
  const int first = col0 + consumer * 16;
  if (first >= ce) return;
  const int rows = min(2, (ce - first + 7) >> 3) * 8;
  const u32 base = smem_u32(dsmem) + 32768 + (grp & 1) * 6144 + consumer * 2048;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int seg = lane + j * 32;
    if (seg < rows * 8) {
      const int row = seg >> 3, d = (seg & 7) * 8;
      const int p = lst[min(first + row, ce - 1)];
      cp_async16(base + seg * 16, src + (size_t)(p >> 3) * 4096 + grp * 64 + d);
    }
  }
  cp_commit();
}
__device__ __forceinline__ void sw_hot(const U4* wq, const U4* sf, const u16* src,
                                      int e, int tgi, int col0, int ce, const int* lst,
                                      u32& ws, u32& xs, U4* probe) {
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int g = lane >> 2, t = lane & 3;
  U4 sc[4];
  cp_wait<0>();
  if (warp == 0) {
#pragma unroll
    for (int k = 0; k < 8; ++k) sw_issue_w(wq, e, tgi, k);
    cp_wait<7>();
    ws ^= sw_decode(sf, e, tgi, col0, 0, sc, probe);
  } else { sw_issue_x(src, lst, col0, ce, 0); cp_wait<0>(); }
  __syncthreads();
#pragma unroll 1
  for (int k = 0; k < 64; ++k) {
    if (warp == 0) {
      if (k + 1 < 64) {
        if (k + 8 < 64) sw_issue_w(wq, e, tgi, k + 8);
        sw_wait(min(7, 62 - k));
        ws ^= sw_decode(sf, e, tgi, col0, k + 1, sc, probe);
      }
    } else {
      if (k + 1 < 64) sw_issue_x(src, lst, col0, ce, k + 1);
      const int first = col0 + (warp - 1) * 16;
      if (first < ce) {
#pragma unroll
        for (int r = 0; r < 4; ++r)
#pragma unroll
          for (int j = 0; j < 4; ++j)
            ws ^= sw_xor(sw_read((char*)dsmem + 16384 + ((((k & 1) * 4 + r) * 4 + j) * 32 + lane) * 16));
        const int ntl = min(2, (ce - first + 7) >> 3);
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) if (nt < ntl) {
          const char* p = (char*)dsmem + 32768 + (k & 1) * 6144 + (warp - 1) * 2048 + (nt * 8 + g) * 128 + 32 * t;
          xs ^= sw_xor(sw_read(p)) ^ sw_xor(sw_read(p + 16));
        }
      }
      cp_wait<0>();
    }
    __syncthreads();
  }
}
extern "C" __global__ void shared_w_floor(GEMM_PARAMS, u32* sw_sink, u32* sx_sink, U4* probe) {
  const int lane = threadIdx.x & 31;
  const int c = ld_cg(cnt + lane);
  const int nch = c >= 33 ? (c + 47) / 48 : (c + 15) / 16;
  const int items = nch * 128;
  int pre = items;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) { int v = __shfl_up_sync(FULL, pre, o); if (lane >= o) pre += v; }
  const int total = __shfl_sync(FULL, pre, 31);
  for (int item = blockIdx.x; item < total; item += gridDim.x) {
    const int e = __popc(__ballot_sync(FULL, pre <= item));
    const int local = item - __shfl_sync(FULL, pre - items, e);
    const int ne = __shfl_sync(FULL, nch, e), ce = __shfl_sync(FULL, c, e);
    const int tgi = local / ne, chunk = local - tgi * ne;
    const int* lst = list + (size_t)e * M;
    u32 ws = 0, xs = 0;
    if (ce >= 33) sw_hot(wq, wsf, src, e, tgi, chunk * 48, ce, lst, ws, xs, probe);
    else b_item<1, 2, 1>(wq, wsf, gsc[e], src, 512, e, tgi, chunk * 16, ce, lst,
                        inter, yout, ss, nw1, nullptr, 0);
    sw_sink[(size_t)item * 128 + threadIdx.x] = ws;
    sx_sink[(size_t)item * 128 + threadIdx.x] = xs;
  }
  cp_wait<0>();
}
"""


def source():
    tree = ast.parse(BASE.read_text())
    return next(ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign)
                and any(isinstance(t, ast.Name) and t.id == "CUDA_SRC" for t in n.targets)) + KERNEL


def packet_reference(state):
    import torch
    result = []
    for grp in (0, 63):
        words = state["w13q"][16, :4, grp].cpu().tolist()
        scales = state["w13s"][16, :4, grp // 8].cpu().tolist()
        rows = []
        for r in range(4):
            js = []
            for j in range(4):
                lanes = []
                for lane in range(32):
                    q = words[r][lane][j] & 0xffffffff
                    a = (q & 0x81C081C0, (q << 3) & 0x81C081C0,
                         ((q << 6) & 0x01C001C0) | ((q << 2) & 0x80008000),
                         ((q >> 3) & 0x01C001C0) | ((q << 1) & 0x80008000))
                    out = []
                    for index, value in enumerate(a):
                        sf = scales[r][lane][2 * (grp % 8) + (index in (1, 3))] * 16 + 0x7000
                        s = struct.unpack("<f", struct.pack("<I", sf << 16))[0]
                        parts = []
                        for shift in (0, 16):
                            f = struct.unpack("<f", struct.pack("<I", ((value >> shift) & 65535) << 16))[0]
                            parts.append(struct.unpack("<I", struct.pack("<f", f * s))[0] >> 16)
                        packed = parts[0] | (parts[1] << 16)
                        out.append(packed if packed < 2**31 else packed - 2**32)
                    lanes.append(out)
                js.append(lanes)
            rows.append(js)
        result.append(rows)
    return torch.tensor(result, dtype=torch.int32)


def validate_hot(data, bufs, counts, ws, xs):
    import numpy as np
    w = ws.cpu().numpy().view(np.uint32).reshape(-1, 4, 32)
    x = xs.cpu().numpy().view(np.uint32).reshape(-1, 4, 32)
    hidden = data["hidden_states"].view(__import__("torch").int32).cpu().numpy().view(np.uint32)
    lists = bufs["lst"].cpu().numpy().reshape(32, 256)
    prefix = 0
    for e, ce in enumerate(counts):
        chunks = (ce + (47 if ce >= 33 else 15)) // (48 if ce >= 33 else 16)
        if ce >= 33:
            for chunk in range(chunks):
                expected = np.zeros((4, 32), dtype=np.uint32)
                for warp in range(1, 4):
                    first = chunk * 48 + (warp - 1) * 16
                    if first >= ce: continue
                    for lane in range(32):
                        g, t = lane >> 2, lane & 3
                        for nt in range(min(2, (ce - first + 7) // 8)):
                            p = lists[e, min(first + nt * 8 + g, ce - 1)] >> 3
                            columns = (np.arange(64)[:, None] * 32 + t * 8 + np.arange(8)[None, :]).reshape(-1)
                            expected[warp, lane] ^= np.bitwise_xor.reduce(hidden[p, columns])
                for tile in range(128):
                    index = prefix + tile * chunks + chunk
                    assert np.array_equal(x[index], expected), "activation stage/read mismatch"
                    for warp in range(1, 4):
                        assert np.array_equal(w[index, warp], w[index, 0] if chunk * 48 + (warp - 1) * 16 < ce else np.zeros(32, np.uint32)), "shared W handoff mismatch"
        else:
            assert not w[prefix:prefix + 128 * chunks].any()
        prefix += 128 * chunks


def main():
    import torch
    import h31_conditional_fused_finalize as h31
    from h34_item_n_specialization import production_counts
    from probe import Probe
    sub = h31._load(BASE, "h44_current")
    with Probe("H44", __file__) as probe:
        weights = h31.reference.generate_weights(h31.reference.WEIGHTS_SEED)
        state = sub.prepare(weights)
        probe.check("current_fast", bool(state.get("mine") and state.get("merged")), reason="optimized production control")
        state["pdl"] = False
        data = h31.reference.generate_input(256, "ep8", seed=777)
        ok, msg = h31.reference.check_implementation(data, sub.kernel_fn(data, state), weights)
        probe.check("full_control", ok, observed=msg, reason="current complete path correct")
        counts = production_counts(data)
        ce = counts["expert_counts"]
        probe.check("representative_hot", ce[16] >= 33 and ce[28] >= 33, observed=ce, reason="registered hot coverage")
        groups = sum((c + (47 if c >= 33 else 15)) // (48 if c >= 33 else 16) for c in ce)
        items = groups * 128
        inp = sub._prep_inputs(data)
        control_bufs, floor_bufs = (sub._alloc(256, "cuda") for _ in range(2))
        ws = torch.empty((items, 128), dtype=torch.int32, device="cuda")
        xs = torch.empty_like(ws)
        decoded = torch.empty((2, 4, 4, 32, 4), dtype=torch.int32, device="cuda")
        module = probe.compile(source(), options=("--std=c++17",))
        fn = module.get_function("shared_w_floor")
        resource = probe.resources("floor", fn, threads=128, dynamic_shared=49984)
        probe.check("launchable", resource["ctas_per_sm"] > 0, observed=resource, reason="ordinary independent G1 launch must fit; spills and occupancy are observations")
        args = tuple(sub._p(x) for x in (state["w13q"], state["w13s"], state["g13"], inp[0], floor_bufs["cnt"], floor_bufs["lst"])) + (sub._i(256), sub._i(512)) + tuple(sub._p(x) for x in (floor_bufs["inter"], floor_bufs["y"], floor_bufs["ss"], state["nw1"], ws, xs, decoded))
        def candidate():
            sub._launch_route(state, inp, floor_bufs)
            probe.launch(fn, (528,), (128,), args, shared_mem=49984)
        def control():
            sub._launch_route(state, inp, control_bufs)
            sub._launch_gemm(state, 1, ("b", 2, 1, 4), inp, control_bufs)
        with probe.phase("checking"):
            control(); candidate(); torch.cuda.synchronize()
            validate_hot(data, floor_bufs, ce, ws, xs)
            probe.check("decoded_exact", torch.equal(decoded.cpu(), packet_reference(state)), reason="first/last decoded four-tile packets exact")
            valid = ((data["topk_ids"] >= 0) & (data["topk_ids"] < 32)).flatten()
            cold = torch.tensor([c < 33 for c in ce], device="cuda")[data["topk_ids"].flatten().clamp(0, 31)] & valid
            probe.check("cold_g1_exact", torch.equal(floor_bufs["inter"][cold], control_bufs["inter"][cold]), reason="cold complete production G1 preserved")
            saved = ws.clone(); candidate(); torch.cuda.synchronize()
            validate_hot(data, floor_bufs, ce, ws, xs)
            probe.check("w_repeat", torch.equal(saved, ws), reason="all producer/consumer W handoffs repeat exactly")
        timing = probe.paired("hybrid_floor_vs_current_g1", candidate, control, reps=32)
        probe.result["work"] = {**counts, "floor_groups": groups, "floor_items": items, "cuda_sha256": hashlib.sha256(source().encode()).hexdigest(), "hot_core_omitted": "HMMA, accumulator rescale and SiLU; consumer shared reads and all cold G1 execute"}
        probe.save()
        probe.conclude("promising" if timing["speedup"] and timing["speedup"] > 1 else "diagnostic_complete", "interpret floor against optimized production G1 before exact hot core; no architecture-wide rejection or promotion")


if __name__ == "__main__":
    if sys.argv[1:] == ["--source-check"]:
        print("H44 CUDA assembled without compilation: " + hashlib.sha256(source().encode()).hexdigest())
    else:
        main()
