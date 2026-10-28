// H47: native K16 adapter of the production CUTLASS Hopper RS mixed-input kernel.
#include <cuda_runtime.h>
#include <type_traits>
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
// H49: compile-time layout query only; no device kernel instantiation or launch.
extern "C" int h49_layout(int* out) {
 using ML=CollectiveMainloop;
 auto smem=make_tensor(make_smem_ptr(static_cast<typename ML::RealSwappedElementA*>(nullptr)),typename ML::SmemLayoutA{});
 auto mma=typename ML::TiledMma{}.get_thread_slice(0);
 auto dst_all=mma.partition_fragment_A(smem(_,_,Int<0>{}));
 auto src_all=make_fragment_like<typename ML::RealSwappedElementA>(dst_all);
 auto src=src_all(_,_,0);auto dst=dst_all(_,_,0);
 constexpr int count=cute::min(decltype(size(src(_,0)))::value,ceil_div(32,sizeof_bits_v<typename ML::RealSwappedElementA>));
 auto src_vm=group_modes<1,-1>(zipped_divide(src,Int<count>{}));
 auto dst_vm=group_modes<1,-1>(zipped_divide(dst,Int<count>{}));
 using SourceLayout=std::decay_t<decltype(src_vm(_,0).layout())>;
 using DestLayout=std::decay_t<decltype(dst_vm(_,0).layout())>;
 out[0]=count;out[1]=max_common_vector(SourceLayout{},DestLayout{});out[2]=size(SourceLayout{});
 out[3]=size<2>(src_all);out[4]=sizeof_bits_v<typename ML::RealSwappedElementA>;
 for(int i=0;i<16;++i) {out[5+i]=i<size(SourceLayout{})?SourceLayout{}(i):-1;out[21+i]=i<size(DestLayout{})?DestLayout{}(i):-1;}
 return 0;
}
