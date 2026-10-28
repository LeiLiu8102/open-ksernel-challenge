// H45: one fixed native-NVFP4 collective adaptation with CUTLASS pipeline/CuTe MMA.
#include <cuda_bf16.h>
#include <cute/tensor.hpp>
#include <cute/arch/mma_sm90_gmma.hpp>
#include <cutlass/pipeline/sm90_pipeline.hpp>
using namespace cute;
using Element = cute::bfloat16_t;
using Pipeline = cutlass::PipelineAsync<2>;
using SmemLayout = decltype(tile_to_shape(GMMA::Layout_K_SW64_Atom<Element>{}, make_shape(Int<64>{},Int<64>{})));
struct alignas(128) Shared {
  Pipeline::SharedStorage pipe;
  alignas(128) Element a[2][4096];
  alignas(128) Element b[2][4096];
  alignas(128) float c[4096];
};
static_assert(sizeof(Shared)<=50*1024,"Shared reservation must cover aligned pipeline storage");
__device__ __forceinline__ float decode_scale(unsigned v) {
  unsigned exp=(v>>3)&15, man=v&7;
  float x=exp ? __uint_as_float(((exp+120)<<23)|(man<<20)) : float(man)*(1.0f/512.0f);
  return (v&128) ? -x:x;
}
__device__ __forceinline__ float decode_code(unsigned v) {
  unsigned exp=(v>>1)&3, man=v&1;
  unsigned bits=exp ? ((exp+126)<<23)|(man<<22) : (man ? 0x3f000000u:0u);
  return __uint_as_float(bits|((v&8)<<28));
}
extern "C" __global__ __launch_bounds__(256)
void native_g1(const Element* __restrict__ x, const unsigned char* __restrict__ q,
               const unsigned char* __restrict__ sf, const float* __restrict__ gs,
               Element* __restrict__ out, float* __restrict__ raw) {
  extern __shared__ __align__(128) unsigned char memory[];
  auto &shared=*reinterpret_cast<Shared*>(memory);
  int tid=threadIdx.x, lane=tid&127;
  Pipeline::Params params;
  params.role = tid<128 ? Pipeline::ThreadCategory::Producer : Pipeline::ThreadCategory::Consumer;
  params.producer_arv_count=128; params.consumer_arv_count=128;
  Pipeline pipe(shared.pipe,params);
  __syncthreads();
  if(tid<128) {
    auto write=cutlass::make_producer_start_state<Pipeline>();
    for(int stage=0;stage<64;++stage) {
      pipe.producer_acquire(write);
      auto sa=make_tensor(make_smem_ptr(shared.a[write.index()]),SmemLayout{});
      auto sb=make_tensor(make_smem_ptr(shared.b[write.index()]),SmemLayout{});
      for(int i=lane;i<4096;i+=128) {
        int row=i/64,k=i%64,kk=stage*64+k;
        sa(row,k)=row<48 ? x[row*4096+kk] : Element(0.f);
        int n=blockIdx.x*64+row;
        unsigned packed=q[n*2048+kk/2];
        unsigned code=(packed>>((kk&1)*4))&15;
        float scale=decode_scale(sf[n*256+kk/16])*(1.0f/4194304.0f);
        sb(row,k)=Element(decode_code(code)*scale);
      }
      cutlass::arch::fence_view_async_shared();
      pipe.producer_commit(write);
      ++write;
    }
    pipe.producer_tail(write);
  } else {
    auto mma=make_tiled_mma(SM90_64x64x16_F32BF16BF16_SS<GMMA::Major::K,GMMA::Major::K>{});
    auto thread_mma=mma.get_slice(lane);
    auto accum=partition_fragment_C(mma,make_shape(Int<64>{},Int<64>{}));
    clear(accum);
    Pipeline::PipelineState read;
    for(int stage=0;stage<64;++stage) {
      pipe.consumer_wait(read);
      auto sa=make_tensor(make_smem_ptr(shared.a[read.index()]),SmemLayout{});
      auto sb=make_tensor(make_smem_ptr(shared.b[read.index()]),SmemLayout{});
      auto part_a=thread_mma.partition_A(sa);
      auto part_b=thread_mma.partition_B(sb);
      auto frag_a=thread_mma.make_fragment_A(part_a);
      auto frag_b=thread_mma.make_fragment_B(part_b);
      mma.accumulate_ = stage==0 ? GMMA::ScaleOut::Zero : GMMA::ScaleOut::One;
      warpgroup_fence_operand(accum);
      warpgroup_arrive();
      CUTE_UNROLL
      for(int k_block=0;k_block<size<2>(frag_a);++k_block) {
        gemm(mma,frag_a(_,_,k_block),frag_b(_,_,k_block),accum);
        mma.accumulate_=GMMA::ScaleOut::One;
      }
      warpgroup_commit_batch();
      warpgroup_wait<0>();
      warpgroup_fence_operand(accum);
      pipe.consumer_release(read);
      ++read;
    }
    auto identity=make_identity_tensor(make_shape(Int<64>{},Int<64>{}));
    auto coords=thread_mma.partition_C(identity);
    for(int i=0;i<size(accum);++i) {
      auto coord=coords(i);
      int m=get<0>(coord),n=get<1>(coord);
      float value=accum(i)*(gs[0]*4194304.0f);
      shared.c[m*64+n]=value;
      if(raw && m<48) {
        int col=blockIdx.x*32+(n%32)+(n>=32 ? 4096:0);
        raw[m*8192+col]=value;
      }
    }
    asm volatile("bar.sync 2, 128;" ::: "memory");
    for(int i=lane;i<48*32;i+=128) {
      int m=i/32,n=i%32;
      float gate=shared.c[m*64+n],up=shared.c[m*64+n+32];
      out[m*4096+blockIdx.x*32+n]=Element((gate/(1.f+expf(-gate)))*up);
    }
  }
}

extern "C" __global__ void cublas_swiglu(const Element* h,Element* out) {
 int j=blockIdx.x*blockDim.x+threadIdx.x;
 if(j>=48*4096)return;
 int r=j/4096,c=j%4096;
 float g=float(h[r*8192+c]),u=float(h[r*8192+4096+c]);
 out[j]=Element((g/(1.f+expf(-g)))*u);
}
