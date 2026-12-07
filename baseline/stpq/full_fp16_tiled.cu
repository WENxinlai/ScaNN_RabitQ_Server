// Decoupled residual-head scan, derived from query_kernels/twowarp_v9.cu.
// Two warps share 32 queries and 16 candidates; candidate K-tiles are 64D.
#include <torch/extension.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_fp16.h>
#include <mma.h>
using namespace nvcuda;

__global__ void expand_full_tiles(const int* ptr,const int* prefix,int* tasks,int* bases,int nc){
 int c=blockIdx.x;int n=(ptr[c+1]-ptr[c]+31)/32;
 for(int j=threadIdx.x;j<n;j+=blockDim.x){tasks[prefix[c]+j]=c;bases[prefix[c]+j]=j*32;}
}
template<int LK> __global__ void full_scan(const half* head,const half* q,int d,const int* offsets,
 const int* qids,const int* ranks,const int* ptr,const float* coarse,const int* tasks,const int* bases,
 const int* prefix,int nc,int tc,float* os,int* oi){
 if(blockIdx.x>=prefix[nc])return;
 int c=tasks[blockIdx.x],begin=offsets[c],end=offsets[c+1];
 int qb=ptr[c]+bases[blockIdx.x],nq=min(32,ptr[c+1]-qb);
 if(begin==end||nq<=0)return;
 int tid=threadIdx.x,warp=tid/32,lane=tid%32,owned=warp*16+lane;
 extern __shared__ __align__(16) unsigned char shared[];
 half* sq=reinterpret_cast<half*>(shared);half* sv=sq+32*64;
 float* sr=reinterpret_cast<float*>(sv);
 float bs[LK];int bi[LK];
 #pragma unroll
 for(int j=0;j<LK;++j){bs[j]=-INFINITY;bi[j]=-1;}
 __syncthreads();
 for(int cb=begin;cb<end;cb+=16){
  wmma::fragment<wmma::matrix_a,16,16,16,half,wmma::row_major>a;
  wmma::fragment<wmma::matrix_b,16,16,16,half,wmma::col_major>b;
  wmma::fragment<wmma::accumulator,16,16,16,float>acc;wmma::fill_fragment(acc,0.f);
  for(int kd=0;kd<d;kd+=64){
   for(int i=tid;i<32*8;i+=64){
    int row=i/8,col=(i%8)*8,dst=(col/16)*32*16+row*16+col%16;
    uint4 v=make_uint4(0,0,0,0);
    if(row<nq&&kd+col<d)v=*reinterpret_cast<const uint4*>(q+qids[qb+row]*d+kd+col);
    *reinterpret_cast<uint4*>(sq+dst)=v;
   }
   for(int i=tid;i<16*8;i+=64){
    int row=i/8,col=(i%8)*8;int dst=(col/16)*256+row*16+col%16;
    uint4 v=make_uint4(0,0,0,0);
    if(cb+row<end&&kd+col<d)v=*reinterpret_cast<const uint4*>(head+static_cast<size_t>(cb+row)*d+kd+col);
    *reinterpret_cast<uint4*>(sv+dst)=v;
   }
   __syncthreads();
   if(warp*16<nq){
    for(int kk=0;kk<64&&kd+kk<d;kk+=16){
     wmma::load_matrix_sync(a,sq+kk*32+warp*256,16);
     wmma::load_matrix_sync(b,sv+kk*16,16);wmma::mma_sync(acc,a,b,acc);
    }
   }
   __syncthreads();
  }
  if(warp*16<nq)wmma::store_matrix_sync(sr+warp*256,acc,16,wmma::mem_row_major);
  __syncwarp();
  if(lane<16&&owned<nq){
   for(int j=0;j<16&&cb+j<end;++j){
    float score=sr[owned*16+j];int idx=cb+j;
    if(score>bs[LK-1]){
     #pragma unroll
     for(int l=LK-1;l>=0;--l){if(score>bs[l]){if(l<LK-1){bs[l+1]=bs[l];bi[l+1]=bi[l];}bs[l]=score;bi[l]=idx;}}
    }
   }
  }
  __syncthreads();
 }
 if(lane<16&&owned<nq){
  int task=qb+owned;long long o=((long long)qids[task]*tc+ranks[task])*LK;
  #pragma unroll
  for(int j=0;j<LK;++j){os[o+j]=bs[j];oi[o+j]=bi[j];}
 }
}
std::vector<torch::Tensor> full_tiled(torch::Tensor h,torch::Tensor q,torch::Tensor offsets,torch::Tensor qids,torch::Tensor ranks,torch::Tensor ptr,int64_t tc){
 TORCH_CHECK(h.is_cuda()&&h.scalar_type()==torch::kFloat16&&h.is_contiguous()&&h.dim()==2,"FP16 vectors");
 TORCH_CHECK(q.device()==h.device()&&q.scalar_type()==torch::kFloat16&&q.is_contiguous()&&q.dim()==2&&q.size(1)==h.size(1),"query");
 for(auto t:{offsets,qids,ranks,ptr})TORCH_CHECK(t.device()==h.device()&&t.scalar_type()==torch::kInt32&&t.is_contiguous()&&t.dim()==1,"routing");
 int d=h.size(1),nc=offsets.numel()-1;
 TORCH_CHECK(d>0&&d<=1536&&d%16==0&&tc>0&&tc<=nc&&ptr.numel()==nc+1&&qids.numel()==q.size(0)*tc&&ranks.numel()==qids.numel(),"sizes");
 c10::cuda::CUDAGuard guard(h.device());auto stream=c10::cuda::getCurrentCUDAStream();
 auto oi=h.options().dtype(torch::kInt32),of=h.options().dtype(torch::kFloat32);
 auto counts=torch::floor_divide(ptr.slice(0,1,nc+1)-ptr.slice(0,0,nc)+31,32);
 auto prefix=torch::cat({torch::zeros({1},oi),counts.cumsum(0,torch::kInt32)});
 int blocks=qids.numel()/32+nc;auto tasks=torch::empty({blocks},oi),bases=torch::empty({blocks},oi);
 auto scores=torch::full({q.size(0),tc*10},-INFINITY,of),ids=torch::full({q.size(0),tc*10},-1,oi);
 expand_full_tiles<<<nc,128,0,stream>>>(ptr.data_ptr<int>(),prefix.data_ptr<int>(),tasks.data_ptr<int>(),bases.data_ptr<int>(),nc);
 full_scan<10><<<blocks,64,48*64*sizeof(half),stream>>>((half*)h.data_ptr(),(half*)q.data_ptr(),d,offsets.data_ptr<int>(),qids.data_ptr<int>(),ranks.data_ptr<int>(),ptr.data_ptr<int>(),nullptr,tasks.data_ptr<int>(),bases.data_ptr<int>(),prefix.data_ptr<int>(),nc,tc,scores.data_ptr<float>(),ids.data_ptr<int>());
 C10_CUDA_KERNEL_LAUNCH_CHECK();return {scores,ids};
}
