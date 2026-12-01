#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>

// Same expression order as fused.cu; caller owns and reuses output storage.
__global__ void prepare_into_kernel(const int64_t* ks, const float* g, const float* v,
    const float* s, const float* eta, float* matrix, float* rhs, int b, int d) {
  int64_t i=(int64_t)blockIdx.x*blockDim.x+threadIdx.x;
  if(i<(int64_t)b*d*d) {
    int slot=i/(d*d),ij=i%(d*d);float eye=(ij/d==ij%d)?1.f:0.f;
    float first=__fmul_rn(s[ks[slot]],eye);
    float second=__fmul_rn(__fsub_rn(eta[0],1.f),g[ks[slot]*d*d+ij]);
    matrix[i]=__fadd_rn(__fadd_rn(first,second),__fmul_rn(1.e-8f,eye));
  }
  if(i<(int64_t)b*d)rhs[i]=v[ks[i/d]*d+i%d];
}

void prepare_into(torch::Tensor ks,torch::Tensor g,torch::Tensor v,torch::Tensor s,
    torch::Tensor eta,torch::Tensor matrix,torch::Tensor rhs) {
  TORCH_CHECK(ks.is_cuda() && ks.scalar_type()==torch::kInt64 && ks.dim()==1 && ks.is_contiguous());
  for(const auto& t:{g,v,s,eta,matrix,rhs})
    TORCH_CHECK(t.device()==ks.device() && t.scalar_type()==torch::kFloat32 && t.is_contiguous());
  TORCH_CHECK(v.dim()==2 && v.size(1)>0);
  int b=ks.numel(),d=v.size(1);
  TORCH_CHECK(g.dim()==3 && g.size(0)==v.size(0) && g.size(1)==d && g.size(2)==d);
  TORCH_CHECK(s.numel()==v.size(0) && eta.numel()>0);
  TORCH_CHECK(matrix.sizes()==torch::IntArrayRef({b,d,d}) && rhs.sizes()==torch::IntArrayRef({b,d,1}));
  c10::cuda::CUDAGuard guard(ks.device());if(!b)return;
  prepare_into_kernel<<<((int64_t)b*d*d+255)/256,256,0,at::cuda::getCurrentCUDAStream()>>>(
    ks.data_ptr<int64_t>(),g.data_ptr<float>(),v.data_ptr<float>(),s.data_ptr<float>(),
    eta.data_ptr<float>(),matrix.data_ptr<float>(),rhs.data_ptr<float>(),b,d);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME,m){m.def("prepare_into",&prepare_into);}
