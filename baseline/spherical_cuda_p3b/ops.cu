#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_fp16.h>
#include <math_constants.h>
#include <cublas_v2.h>
#include <vector>
#include <limits>

using torch::Tensor;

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


void gemm_out(Tensor x,Tensor c,Tensor y) {
  check_matrix(x,at::kHalf);check_matrix(c,at::kHalf);check_matrix(y,at::kFloat);
  TORCH_CHECK(x.device()==c.device() && x.device()==y.device() && x.size(1)==c.size(1));
  TORCH_CHECK(y.size(0)==x.size(0) && y.size(1)==c.size(0));
  c10::cuda::CUDAGuard guard(x.device());
  const float alpha=1.f,beta=0.f;
  auto handle=at::cuda::getCurrentCUDABlasHandle();
  auto status=cublasGemmEx(handle,CUBLAS_OP_T,CUBLAS_OP_N,c.size(0),x.size(0),x.size(1),&alpha,
      c.data_ptr<at::Half>(),CUDA_R_16F,c.size(1),x.data_ptr<at::Half>(),CUDA_R_16F,x.size(1),&beta,
      y.data_ptr<float>(),CUDA_R_32F,c.size(0),CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT_TENSOR_OP);
  TORCH_CHECK(status==CUBLAS_STATUS_SUCCESS,"cublasGemmEx out failed: ",int(status));
}

__device__ __forceinline__ bool better(float v,int id,float best,int bid) {
  if(id==INT_MAX)return false;
  if(bid==INT_MAX)return true;
  if(isnan(v))return !isnan(best) || id<bid;
  if(isnan(best))return false;
  return v>best || (v==best && id<bid);
}

// Eight independent row reductions per CTA. No inter-warp shared state/barrier.
// K=2000 is float4-aligned; scalar edge fallback supports arbitrary K in tests.
__global__ void argmax_float4(const float* scores,int64_t* labels,float* values,int n,int k,int64_t offset) {
  int lane=threadIdx.x&31,row=blockIdx.x*8+threadIdx.x/32;
  if(row>=n)return;
  const float* src=scores+(int64_t)row*k;
  float best=-CUDART_INF_F;int bid=INT_MAX;
  for(int col=lane*4;col<k;col+=128) {
    float v[4];int count=min(4,k-col);
    if(count==4 && (reinterpret_cast<uintptr_t>(src+col)&15)==0) {
      float4 z=*reinterpret_cast<const float4*>(src+col);
      v[0]=z.x;v[1]=z.y;v[2]=z.z;v[3]=z.w;
    } else {for(int j=0;j<count;j++)v[j]=src[col+j];}
    #pragma unroll
    for(int j=0;j<4;j++)if(j<count && better(v[j],col+j,best,bid)){best=v[j];bid=col+j;}
  }
  #pragma unroll
  for(int shift=16;shift;shift>>=1) {
    float v=__shfl_down_sync(0xffffffff,best,shift);
    int id=__shfl_down_sync(0xffffffff,bid,shift);
    if(lane+shift<32 && better(v,id,best,bid)){best=v;bid=id;}
  }
  if(lane==0){labels[offset+row]=bid;values[offset+row]=best;}
}
void argmax_out(Tensor scores,Tensor labels,Tensor values,int64_t offset) {
  check_matrix(scores,at::kFloat);
  TORCH_CHECK(labels.device()==scores.device() && values.device()==scores.device());
  TORCH_CHECK(labels.is_contiguous() && labels.dim()==1 && labels.scalar_type()==at::kLong);
  TORCH_CHECK(values.is_contiguous() && values.dim()==1 && values.scalar_type()==at::kFloat);
  TORCH_CHECK(offset>=0 && offset+scores.size(0)<=labels.numel() && values.numel()==labels.numel());
  c10::cuda::CUDAGuard guard(scores.device());
  argmax_float4<<<(scores.size(0)+7)/8,256,0,at::cuda::getCurrentCUDAStream()>>>(scores.data_ptr<float>(),labels.data_ptr<int64_t>(),values.data_ptr<float>(),scores.size(0),scores.size(1),offset);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m) {
  m.def("gemm",&gemm);m.def("gemm_out",&gemm_out);m.def("argmax_out",&argmax_out);
  m.def("counts",&counts);m.def("update",&update);
}
