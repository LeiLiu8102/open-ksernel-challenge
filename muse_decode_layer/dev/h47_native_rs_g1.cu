// H47: native K16 adapter of the production CUTLASS Hopper RS mixed-input kernel.
#include <cuda_runtime.h>
#include <cutlass/cutlass.h>
#include <cutlass/float_subbyte.h>
#include <cutlass/epilogue/collective/collective_builder.hpp>
#include <cutlass/gemm/collective/collective_builder.hpp>
#include <cutlass/gemm/device/gemm_universal_adapter.h>
#include <cutlass/gemm/kernel/gemm_universal.hpp>
#include <cutlass/epilogue/thread/linear_combination.h>
#include <cute/tensor.hpp>
using namespace cute;
using NativeTileShape=Shape<_64,_64,_64>;
using NativeClusterShape=Shape<_1,_1,_1>;
using LayoutA=cutlass::layout::RowMajor;
using LayoutB=cutlass::layout::ColumnMajor;
using LayoutC=cutlass::layout::RowMajor;
using CollectiveEpilogue=typename cutlass::epilogue::collective::CollectiveBuilder<
 cutlass::arch::Sm90,cutlass::arch::OpClassTensorOp,NativeTileShape,NativeClusterShape,
 cutlass::epilogue::collective::EpilogueTileAuto,float,float,
 void,LayoutC,4,float,LayoutC,4,
 cutlass::epilogue::TmaWarpSpecialized>::CollectiveOp;
using CollectiveMainloop=typename cutlass::gemm::collective::CollectiveBuilder<
 cutlass::arch::Sm90,cutlass::arch::OpClassTensorOp,
 cute::tuple<cutlass::float_e2m1_t,cutlass::float_e4m3_t>,LayoutA,32,
 cutlass::bfloat16_t,LayoutB,8,float,NativeTileShape,NativeClusterShape,
 cutlass::gemm::collective::StageCount<2>,
 cutlass::gemm::KernelTmaWarpSpecialized>::CollectiveOp;
using GemmKernel=cutlass::gemm::kernel::GemmUniversal<Shape<int,int,int,int>,CollectiveMainloop,CollectiveEpilogue>;
using Gemm=cutlass::gemm::device::GemmUniversalAdapter<GemmKernel>;
struct Handle { Gemm gemm; void* workspace=nullptr; };
extern "C" int h46_shared_bytes() { return sizeof(typename GemmKernel::SharedStorage); }
extern "C" int h46_threads() { return GemmKernel::MaxThreadsPerBlock; }
extern "C" int h46_resources(int* out) {
 int active=Gemm::maximum_active_blocks();
 cudaFuncAttributes attr{};
 auto error=cudaFuncGetAttributes(&attr,cutlass::device_kernel<GemmKernel>);
 out[0]=attr.numRegs;out[1]=int(attr.localSizeBytes);out[2]=int(attr.sharedSizeBytes);
 out[3]=attr.maxDynamicSharedSizeBytes;out[4]=active;
 out[5]=GemmKernel::SharedStorageSize;out[6]=GemmKernel::MaxThreadsPerBlock;
 return int(error);
}
extern "C" void* h46_create(void* q,void* sf,void* x,void* raw,void* stream,int* status) {
 auto* h=new Handle;
 typename Gemm::Arguments args{};
 args.mode=cutlass::gemm::GemmUniversalMode::kGemm;
 args.problem_shape=make_shape(8192,48,4096,1);
 args.mainloop.ptr_A=reinterpret_cast<cutlass::float_e2m1_t const*>(q);
 args.mainloop.dA=make_stride(int64_t(4096),_1{},int64_t(8192*4096));
 args.mainloop.ptr_B=reinterpret_cast<cutlass::bfloat16_t const*>(x);
 args.mainloop.dB=make_stride(int64_t(4096),_1{},int64_t(48*4096));
 args.mainloop.ptr_S=reinterpret_cast<cutlass::float_e4m3_t const*>(sf);
 args.mainloop.dS=make_stride(_1{},int64_t(8192),int64_t(8192*256));
 args.mainloop.group_size=16;
 args.epilogue.thread={1.f,0.f};
 args.epilogue.ptr_D=reinterpret_cast<float*>(raw);
 args.epilogue.dD=make_stride(int64_t(48),_1{},int64_t(8192*48));
 args.hw_info.device_id=0; args.hw_info.sm_count=132;
 auto s=Gemm::can_implement(args);
 if(s!=cutlass::Status::kSuccess) { *status=int(s);delete h;return nullptr; }
 size_t bytes=Gemm::get_workspace_size(args);
 if(bytes) { auto e=cudaMalloc(&h->workspace,bytes);if(e!=cudaSuccess){*status=1000+int(e);delete h;return nullptr;} }
 s=h->gemm.initialize(args,h->workspace,reinterpret_cast<cudaStream_t>(stream));
 *status=int(s);
 if(s!=cutlass::Status::kSuccess) { if(h->workspace)cudaFree(h->workspace);delete h;return nullptr; }
 return h;
}
extern "C" int h46_run(void* ptr,void* stream) {
 return int(reinterpret_cast<Handle*>(ptr)->gemm.run(reinterpret_cast<cudaStream_t>(stream)));
}
extern "C" void h46_destroy(void* ptr) {
 auto* h=reinterpret_cast<Handle*>(ptr);
 if(h) {if(h->workspace)cudaFree(h->workspace);delete h;}
}
__global__ void swiglu_kernel(float const* raw,float const* gs,cutlass::bfloat16_t* out,float* logical_raw) {
 int i=blockIdx.x*blockDim.x+threadIdx.x;
 if(i>=48*4096)return;
 int token=i/4096,col=i%4096,tile=col/32,n=col%32;
 float global=gs[0]*4194304.f;
 float gate=raw[(tile*64+n)*48+token]*global;
 float up=raw[(tile*64+n+32)*48+token]*global;
 out[i]=cutlass::bfloat16_t((gate/(1.f+expf(-gate)))*up);
 if(logical_raw) { logical_raw[token*8192+col]=gate;logical_raw[token*8192+4096+col]=up; }
}
extern "C" int h46_swiglu(void* raw,void* gs,void* out,void* logical,void* stream) {
 swiglu_kernel<<<(48*4096+255)/256,256,0,reinterpret_cast<cudaStream_t>(stream)>>>(
  reinterpret_cast<float*>(raw),reinterpret_cast<float*>(gs),reinterpret_cast<cutlass::bfloat16_t*>(out),reinterpret_cast<float*>(logical));
 return int(cudaGetLastError());
}
