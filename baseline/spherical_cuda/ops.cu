#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_fp16.h>
#include <math_constants.h>
#include <mma.h>
#include <cublas_v2.h>
#include <vector>
#include <limits>

using torch::Tensor;
using namespace nvcuda;

static void check_matrix(const Tensor& x, at::ScalarType dtype) {
  TORCH_CHECK(x.is_cuda() && x.is_contiguous() && x.dim()==2 && x.scalar_type()==dtype,
              "Expected contiguous CUDA matrix with declared dtype");
  TORCH_CHECK(x.size(0)>0 && x.size(1)>0 && x.size(0)<=INT_MAX && x.size(1)<=INT_MAX,
              "Unsupported matrix dimensions");
}

// Explicit half-input / float-output and float accumulation cuBLAS operation.
Tensor gemm(Tensor x, Tensor c) {
  check_matrix(x,at::kHalf);check_matrix(c,at::kHalf);
  TORCH_CHECK(x.size(1)==c.size(1) && x.device()==c.device(),"GEMM shape/device mismatch");
  c10::cuda::CUDAGuard guard(x.device());
  auto y=torch::empty({x.size(0),c.size(0)},x.options().dtype(at::kFloat));
  const float alpha=1.f,beta=0.f;
  auto handle=at::cuda::getCurrentCUDABlasHandle();
  auto status=cublasGemmEx(handle,CUBLAS_OP_T,CUBLAS_OP_N,
      c.size(0),x.size(0),x.size(1),&alpha,
      c.data_ptr<at::Half>(),CUDA_R_16F,c.size(1),
      x.data_ptr<at::Half>(),CUDA_R_16F,x.size(1),&beta,
      y.data_ptr<float>(),CUDA_R_32F,c.size(0),CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT_TENSOR_OP);
  TORCH_CHECK(status==CUBLAS_STATUS_SUCCESS,"cublasGemmEx failed: ",int(status));
  return y;
}

// One CTA owns 32 samples and visits all centers in 128-center tiles.
// Scores exist only in WMMA registers and a reused 32x128 shared-memory tile.
// No global [B,K] score tensor, partial-max tensor, or score spill is allocated.
__global__ void fused_assign_kernel(const half* __restrict__ x,const half* __restrict__ c,
                                    int64_t* labels,float* values,int n,int k,int d) {
  constexpr int M=32,C=128,T=64;
  __shared__ __align__(32) half sx[M*T];
  __shared__ __align__(32) half sc[C*T];
  __shared__ __align__(32) float score[M*C];
  const int tid=threadIdx.x,warp=tid/32,lane=tid%32;
  const int first=blockIdx.x*M,wm=warp/4,wn=(warp%4)*32;
  float best[4]={-CUDART_INF_F,-CUDART_INF_F,-CUDART_INF_F,-CUDART_INF_F};
  int bid[4]={0,0,0,0};
  for(int cb=0;cb<k;cb+=C) {
    wmma::fragment<wmma::accumulator,16,16,16,float> a0,a1;
    wmma::fill_fragment(a0,0.f);wmma::fill_fragment(a1,0.f);
    for(int db=0;db<d;db+=T) {
      for(int i=tid;i<M*T;i+=blockDim.x) {
        int row=first+i/T,col=db+i%T;
        sx[i]=(row<n && col<d)?x[(int64_t)row*d+col]:__float2half(0.f);
      }
      for(int i=tid;i<C*T;i+=blockDim.x) {
        int row=cb+i/T,col=db+i%T;
        sc[i]=(row<k && col<d)?c[(int64_t)row*d+col]:__float2half(0.f);
      }
      __syncthreads();
      #pragma unroll
      for(int dd=0;dd<T;dd+=16) {
        wmma::fragment<wmma::matrix_a,16,16,16,half,wmma::row_major> aa;
        wmma::fragment<wmma::matrix_b,16,16,16,half,wmma::col_major> bb;
        wmma::load_matrix_sync(aa,sx+wm*16*T+dd,T);
        wmma::load_matrix_sync(bb,sc+wn*T+dd,T);
        wmma::mma_sync(a0,aa,bb,a0);
        wmma::load_matrix_sync(bb,sc+(wn+16)*T+dd,T);
        wmma::mma_sync(a1,aa,bb,a1);
      }
      __syncthreads();
    }
    wmma::store_matrix_sync(score+wm*16*C+wn,a0,C,wmma::mem_row_major);
    wmma::store_matrix_sync(score+wm*16*C+wn+16,a1,C,wmma::mem_row_major);
    __syncthreads();
    #pragma unroll
    for(int j=0;j<4;j++) {
      const int row=warp+j*8;
      float v=-CUDART_INF_F;int id=INT_MAX;
      #pragma unroll
      for(int off=0;off<C;off+=32) {
        const int col=lane+off,ci=cb+col;
        const float s=ci<k?score[row*C+col]:-CUDART_INF_F;
        if(s>v || (s==v && ci<id)){v=s;id=ci;}
      }
      #pragma unroll
      for(int delta=16;delta;delta/=2) {
        float ov=__shfl_down_sync(0xffffffff,v,delta);
        int oi=__shfl_down_sync(0xffffffff,id,delta);
        if(lane+delta<32 && (ov>v || (ov==v && oi<id))){v=ov;id=oi;}
      }
      if(lane==0 && (v>best[j] || (v==best[j] && id<bid[j]))) {best[j]=v;bid[j]=id;}
    }
    __syncthreads();
  }
  if(lane==0) {
    #pragma unroll
    for(int j=0;j<4;j++) {
      int row=first+warp+j*8;
      if(row<n){labels[row]=bid[j];values[row]=best[j];}
    }
  }
}

std::vector<Tensor> assign(Tensor x,Tensor c) {
  check_matrix(x,at::kHalf);check_matrix(c,at::kHalf);
  TORCH_CHECK(x.size(1)==c.size(1) && x.device()==c.device(),"Assign shape/device mismatch");
  c10::cuda::CUDAGuard guard(x.device());
  auto labels=torch::empty({x.size(0)},x.options().dtype(at::kLong));
  auto values=torch::empty({x.size(0)},x.options().dtype(at::kFloat));
  fused_assign_kernel<<<(x.size(0)+31)/32,256,0,at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<half*>(x.data_ptr<at::Half>()),reinterpret_cast<half*>(c.data_ptr<at::Half>()),
      labels.data_ptr<int64_t>(),values.data_ptr<float>(),x.size(0),c.size(0),x.size(1));
  C10_CUDA_KERNEL_LAUNCH_CHECK();return {labels,values};
}

__global__ void count_kernel(const int64_t* labels,int64_t* counts,int n,int k) {
  for(int i=blockIdx.x*blockDim.x+threadIdx.x;i<n;i+=gridDim.x*blockDim.x) {
    int64_t c=labels[i];
    if(c>=0 && c<k)atomicAdd(reinterpret_cast<unsigned long long*>(counts+c),1ULL);
  }
}
Tensor counts(Tensor labels,int64_t k) {
  TORCH_CHECK(labels.is_cuda() && labels.is_contiguous() && labels.dim()==1 && labels.scalar_type()==at::kLong,"Invalid labels");
  TORCH_CHECK(k>0 && k<=INT_MAX && labels.numel()<=INT_MAX,"Invalid histogram size");
  c10::cuda::CUDAGuard guard(labels.device());
  auto out=torch::zeros({k},labels.options());
  if(labels.numel())count_kernel<<<std::min<int64_t>((labels.numel()+255)/256,4096),256,0,at::cuda::getCurrentCUDAStream()>>>(labels.data_ptr<int64_t>(),out.data_ptr<int64_t>(),labels.numel(),k);
  C10_CUDA_KERNEL_LAUNCH_CHECK();return out;
}

// Each (cluster,split) block reduces its disjoint row segment without atomics.
// Only 8*K*D FP32 partials; the final block fuses sum/mean/norm/half projection.
__global__ void partial_kernel(const float* x,const int64_t* order,const int64_t* offsets,
                               float* partial,int d,int splits) {
  int c=blockIdx.x,s=blockIdx.y;
  int64_t lo=offsets[c],count=offsets[c+1]-lo;
  int64_t begin=lo+count*s/splits,end=lo+count*(s+1)/splits;
  for(int dim=threadIdx.x;dim<d;dim+=blockDim.x) {
    float v=0.f;
    for(int64_t i=begin;i<end;i++)v+=x[order[i]*d+dim];
    partial[((int64_t)c*splits+s)*d+dim]=v;
  }
}
__global__ void finish_kernel(const float* partial,const int64_t* offsets,const float* old,
                              float* centers,half* ch,int d,int splits) {
  extern __shared__ float scratch[];
  float* means=scratch;float* norm=scratch+d;
  int c=blockIdx.x,tid=threadIdx.x;
  int64_t count=offsets[c+1]-offsets[c];
  float squared=0.f;
  for(int dim=tid;dim<d;dim+=blockDim.x) {
    float v=0.f;
    for(int s=0;s<splits;s++)v+=partial[((int64_t)c*splits+s)*d+dim];
    v/=float(count>0?count:1);means[dim]=v;squared+=v*v;
  }
  norm[tid]=squared;__syncthreads();
  for(int offset=blockDim.x/2;offset;offset/=2) {
    if(tid<offset)norm[tid]+=norm[tid+offset];__syncthreads();
  }
  float length=sqrtf(norm[0]);
  for(int dim=tid;dim<d;dim+=blockDim.x) {
    int64_t pos=(int64_t)c*d+dim;
    float v=(count>0 && length>0.f)?means[dim]/fmaxf(length,1e-20f):old[pos];
    centers[pos]=v;ch[pos]=__float2half_rn(v);
  }
}
std::vector<Tensor> update(Tensor x,Tensor order,Tensor offsets,Tensor old,int64_t splits) {
  check_matrix(x,at::kFloat);check_matrix(old,at::kFloat);
  TORCH_CHECK(x.size(1)==old.size(1) && x.device()==old.device(),"Update shape/device mismatch");
  TORCH_CHECK(order.is_cuda() && offsets.is_cuda() && order.device()==x.device() && offsets.device()==x.device(),"CSR device mismatch");
  TORCH_CHECK(order.is_contiguous() && offsets.is_contiguous() && order.scalar_type()==at::kLong && offsets.scalar_type()==at::kLong,"CSR must be contiguous int64");
  TORCH_CHECK(order.numel()==x.size(0) && offsets.numel()==old.size(0)+1 && splits>0 && splits<=64,"CSR shape or split mismatch");
  c10::cuda::CUDAGuard guard(x.device());
  auto partial=torch::empty({old.size(0),splits,x.size(1)},x.options());
  auto centers=torch::empty_like(old),ch=torch::empty_like(old,old.options().dtype(at::kHalf));
  auto stream=at::cuda::getCurrentCUDAStream();
  partial_kernel<<<dim3(old.size(0),splits),256,0,stream>>>(x.data_ptr<float>(),order.data_ptr<int64_t>(),offsets.data_ptr<int64_t>(),partial.data_ptr<float>(),x.size(1),splits);
  finish_kernel<<<old.size(0),256,(x.size(1)+256)*sizeof(float),stream>>>(partial.data_ptr<float>(),offsets.data_ptr<int64_t>(),old.data_ptr<float>(),centers.data_ptr<float>(),reinterpret_cast<half*>(ch.data_ptr<at::Half>()),x.size(1),splits);
  C10_CUDA_KERNEL_LAUNCH_CHECK();return {centers,ch};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME,m) {
  m.def("gemm",&gemm);m.def("assign",&assign);m.def("counts",&counts);m.def("update",&update);
}
