// Calibration-only shared prefix scan. Production query kernels are unchanged.
// WMMA accumulation and local insertion ordering follow frozen Stage1.
#include <torch/extension.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_fp16.h>
#include <mma.h>
using namespace nvcuda;
using T=torch::Tensor;
__global__ void tasks_kernel(const int* ptr,const int* prefix,int* tasks,int* bases,int nc){
 int c=blockIdx.x,n=(ptr[c+1]-ptr[c]+31)/32;
 for(int j=threadIdx.x;j<n;j+=blockDim.x){tasks[prefix[c]+j]=c;bases[prefix[c]+j]=j*32;}
}
template<int LK> __global__ void scan(const half* head,const half* q,const half* beta,int d,int n,int nqall,
 const int* offsets,const int* qids,const int* ranks,const int* ptr,const float* coarse,
 const int* tasks,const int* bases,const int* prefix,int nc,int tc,const int* exclude,float* os,int* oi){
 if(blockIdx.x>=prefix[nc])return;
 int c=tasks[blockIdx.x],begin=offsets[c],end=offsets[c+1],qb=ptr[c]+bases[blockIdx.x],nq=min(32,ptr[c+1]-qb);
 if(begin==end||nq<=0)return;
 int tid=threadIdx.x,warp=tid/32,lane=tid%32,owned=warp*16+lane,nh=d/32;
 extern __shared__ __align__(16) unsigned char sm[];
 half* sq=(half*)sm;half* sv=sq+32*d;float* sr=(float*)(sv+256);
 for(int i=tid;i<32*(d/8);i+=64){
  int row=i/(d/8),col=(i%(d/8))*8,dst=(col/16)*512+row*16+col%16;
  uint4 v=make_uint4(0,0,0,0);if(row<nq)v=*(const uint4*)(q+qids[qb+row]*d+col);
  *(uint4*)(sq+dst)=v;
 }
 float bs[8][LK];int bi[8][LK];
 for(int h=0;h<nh;++h)for(int j=0;j<LK;++j){bs[h][j]=-INFINITY;bi[h][j]=-1;}
 __syncthreads();
 for(int cb=begin;cb<end;cb+=16){
  wmma::fragment<wmma::matrix_a,16,16,16,half,wmma::row_major>a;
  wmma::fragment<wmma::matrix_b,16,16,16,half,wmma::col_major>b;
  wmma::fragment<wmma::accumulator,16,16,16,float>acc;wmma::fill_fragment(acc,0.f);
  for(int kd=0;kd<d;kd+=16){
   for(int i=tid;i<32;i+=64){
    int row=i/2,col=(i%2)*8;uint4 v=make_uint4(0,0,0,0);
    if(cb+row<end)v=*(const uint4*)(head+(cb+row)*d+kd+col);
    *(uint4*)(sv+row*16+col)=v;
   }
   __syncthreads();
   if(warp*16<nq){wmma::load_matrix_sync(a,sq+kd*32+warp*256,16);wmma::load_matrix_sync(b,sv,16);wmma::mma_sync(acc,a,b,acc);}
   __syncthreads();
   if(kd%32==16){
    int h=kd/32;
    if(warp*16<nq)wmma::store_matrix_sync(sr+warp*256,acc,16,wmma::mem_row_major);
    __syncwarp();
    if(lane<16&&owned<nq){
     for(int j=0;j<16&&cb+j<end;++j){
      int idx=cb+j;if(idx==exclude[qids[qb+owned]])continue;
      float score=sr[owned*16+j]+coarse[qb+owned];score+=__half2float(beta[(long long)h*n+idx]);
      if(score>bs[h][LK-1])for(int l=LK-1;l>=0;--l)if(score>bs[h][l]){
       if(l<LK-1){bs[h][l+1]=bs[h][l];bi[h][l+1]=bi[h][l];}bs[h][l]=score;bi[h][l]=idx;
      }
     }
    }
    __syncthreads();
   }
  }
 }
 if(lane<16&&owned<nq){
  int task=qb+owned;long long base=((long long)qids[task]*tc+ranks[task])*LK;
  for(int h=0;h<nh;++h)for(int j=0;j<LK;++j){long long pos=(long long)h*nqall*tc*LK+base+j;os[pos]=bs[h][j];oi[pos]=bi[h][j];}
 }
}
std::vector<T> prefix_scan(T h,T q,T offsets,T qids,T ranks,T ptr,T coarse,T beta,int64_t tc,int64_t lk,T exclude){
 TORCH_CHECK(h.is_cuda()&&h.is_contiguous()&&h.scalar_type()==torch::kFloat16,"head");
 int d=h.size(1),n=h.size(0),nc=offsets.numel()-1,nq=q.size(0);
 TORCH_CHECK(d%32==0&&d<=256&&d>0&&q.is_contiguous()&&q.size(1)==d,"shape");
 TORCH_CHECK(beta.is_contiguous()&&beta.size(0)==d/32&&beta.size(1)==n,"beta");
 TORCH_CHECK(lk==16||lk==32,"local_k");
 TORCH_CHECK(exclude.scalar_type()==torch::kInt32&&exclude.numel()==nq,"exclude");
 c10::cuda::CUDAGuard guard(h.device());auto stream=c10::cuda::getCurrentCUDAStream();
 auto oi=h.options().dtype(torch::kInt32),of=h.options().dtype(torch::kFloat32);
 auto counts=torch::floor_divide(ptr.slice(0,1,nc+1)-ptr.slice(0,0,nc)+31,32);
 auto prefix=torch::cat({torch::zeros({1},oi),counts.cumsum(0,torch::kInt32)});
 int blocks=qids.numel()/32+nc;auto tasks=torch::empty({blocks},oi),bases=torch::empty({blocks},oi);
 auto scores=torch::full({d/32,nq,tc*lk},-INFINITY,of),ids=torch::full({d/32,nq,tc*lk},-1,oi);
 tasks_kernel<<<nc,128,0,stream>>>(ptr.data_ptr<int>(),prefix.data_ptr<int>(),tasks.data_ptr<int>(),bases.data_ptr<int>(),nc);
 #define RUN(L) scan<L><<<blocks,64,(32*d+256)*2+512*4,stream>>>((half*)h.data_ptr(),(half*)q.data_ptr(),(half*)beta.data_ptr(),d,n,nq,offsets.data_ptr<int>(),qids.data_ptr<int>(),ranks.data_ptr<int>(),ptr.data_ptr<int>(),coarse.data_ptr<float>(),tasks.data_ptr<int>(),bases.data_ptr<int>(),prefix.data_ptr<int>(),nc,tc,exclude.data_ptr<int>(),scores.data_ptr<float>(),ids.data_ptr<int>())
 if(lk==16){RUN(16);}else{RUN(32);}
 #undef RUN
 C10_CUDA_KERNEL_LAUNCH_CHECK();return {scores,ids};
}
