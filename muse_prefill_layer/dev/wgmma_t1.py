"""H17 step 1: wgmma m64nNk16 bf16 with A from registers (mma.m16n8k16 A-fragment layout per warp)
and B = x tile in shared memory (K-major, 128-byte swizzle), vs torch. One CTA = one warpgroup:
out[64, N] = W[64, K] @ X[N, K]^T. flock ... python wgmma_t1.py"""
import numpy as np, torch, cupy as cp

N = 64
def wgmma_asm(n):
    nacc = n // 2
    d = ",".join(f"%{i}" for i in range(nacc))
    a = ",".join(f"%{nacc + i}" for i in range(4))
    return (f'asm volatile("{{\\n.reg .pred p;\\nsetp.ne.b32 p, %{nacc + 5}, 0;\\n'
            f'wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 {{{d}}}, {{{a}}}, %{nacc + 4}, p, 1, 1, 0;\\n}}\\n"'
            f' : ' + ",".join(f'"+f"(acc[{i}])' for i in range(nacc)) +
            f' : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc), "r"(scale_d));')

SRC = r"""
typedef unsigned int u32; typedef unsigned long long u64; typedef unsigned short u16;
struct alignas(16) U4 { u32 x, y, z, w; };
extern __shared__ __align__(1024) unsigned char smem[];
__device__ __forceinline__ u32 smem_u32(const void* p) {
  u32 a; asm("{ .reg .u64 t; cvta.to.shared.u64 t, %1; cvt.u32.u64 %0, t; }" : "=r"(a) : "l"(p)); return a; }
__device__ __forceinline__ u64 desc_sw128(u32 saddr) {
  // start address, LBO = 1 (unused for swizzled K-major), SBO = 1024 B (8 rows x 128 B), 128-byte swizzle
  return (u64)((saddr & 0x3FFFF) >> 4) | ((u64)1 << 16) | ((u64)(1024 >> 4) << 32) | ((u64)1 << 62);
}
extern "C" __global__ void __launch_bounds__(128) t1(const u16* __restrict__ W, const u16* __restrict__ X,
                                                     float* __restrict__ out, int K) {
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
  float acc[NACC];
  #pragma unroll
  for (int i = 0; i < NACC; ++i) acc[i] = 0.f;
  for (int k0 = 0; k0 < K; k0 += 64) {
    // stage X[:, k0:k0+64] (N rows x 128 B) with the 128-byte swizzle: 16-byte chunk c of row r -> chunk c ^ (r & 7)
    for (int i = tid; i < NTOK * 8; i += 128) {
      const int r = i >> 3, c = i & 7;
      *(U4*)(smem + r * 128 + ((c ^ (r & 7)) << 4)) = *(const U4*)(X + (size_t)r * K + k0 + c * 8);
    }
    __syncthreads();
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int kk = k0 + 16 * j;
      const u16* w0 = W + (size_t)(16 * warp + g) * K + kk + 2 * t;
      const u16* w1 = W + (size_t)(16 * warp + g + 8) * K + kk + 2 * t;
      const u32 a0 = *(const u32*)w0, a1 = *(const u32*)w1, a2 = *(const u32*)(w0 + 8), a3 = *(const u32*)(w1 + 8);
      const u64 desc = desc_sw128(smem_u32(smem) + 32 * j);
      const u32 scale_d = 1;
      asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
      WGMMA
      asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
      asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
    }
    __syncthreads();
  }
  // D fragment: per warp rows 16w + g (+8), columns 8n + 2t (+1)
  #pragma unroll
  for (int n = 0; n < NTOK / 8; ++n) {
    out[(16 * warp + g) * NTOK + 8 * n + 2 * t] = acc[4 * n];
    out[(16 * warp + g) * NTOK + 8 * n + 2 * t + 1] = acc[4 * n + 1];
    out[(16 * warp + g + 8) * NTOK + 8 * n + 2 * t] = acc[4 * n + 2];
    out[(16 * warp + g + 8) * NTOK + 8 * n + 2 * t + 1] = acc[4 * n + 3];
  }
}
"""
src = SRC.replace("WGMMA", wgmma_asm(N)).replace("NACC", str(N // 2)).replace("NTOK", str(N))
mod = cp.RawModule(code=src, options=("--std=c++17", "-arch=sm_90a"))
fn = mod.get_function("t1")
K = 256
W = (torch.randn(64, K, device="cuda") / 8).to(torch.bfloat16)
X = (torch.randn(N, K, device="cuda") / 8).to(torch.bfloat16)
out = torch.zeros(64, N, device="cuda")
with cp.cuda.ExternalStream(torch.cuda.current_stream().cuda_stream):
    fn((1,), (128,), (np.uint64(W.data_ptr()), np.uint64(X.data_ptr()), np.uint64(out.data_ptr()), np.int32(K)), shared_mem=N * 128)
torch.cuda.synchronize()
ref = W.float() @ X.float().T
err = ((out - ref).norm() / ref.norm()).item()
print(f"wgmma t1 N={N} K={K}: rel err {err:.2e}  regs {fn.num_regs}")
if err > 1e-3:
    print("out[:2,:8]", out[:2, :8].tolist()); print("ref[:2,:8]", ref[:2, :8].tolist())
