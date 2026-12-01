#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>

// Cluster IDs are unique within each batch, so each output has one writer.
__global__ void stats_write(const int64_t* ks, const float* dg, const float* dv,
    const float* ds, float* g, float* v, float* s, int b, int d, bool replace) {
  int64_t i=(int64_t)blockIdx.x*blockDim.x+threadIdx.x;
  if(i<(int64_t)b*d*d) {
    int slot=i/(d*d); int64_t dst=ks[slot]*d*d+i%(d*d);
    g[dst]=replace?dg[i]:__fadd_rn(g[dst],dg[i]);
  }
  if(i<(int64_t)b*d) {
    int slot=i/d; int64_t dst=ks[slot]*d+i%d;
    v[dst]=replace?dv[i]:__fadd_rn(v[dst],dv[i]);
  }
  if(i<b) {int64_t dst=ks[i];s[dst]=replace?ds[i]:__fadd_rn(s[dst],ds[i]);}
}

__global__ void system_prepare(const int64_t* ks, const float* g, const float* v,
    const float* s, const float* eta, float* matrix, float* rhs, int b, int d) {
  int64_t i=(int64_t)blockIdx.x*blockDim.x+threadIdx.x;
  if(i<(int64_t)b*d*d) {
    int slot=i/(d*d), ij=i%(d*d); float eye=(ij/d==ij%d)?1.f:0.f;
    float first=__fmul_rn(s[ks[slot]],eye);
    float second=__fmul_rn(__fsub_rn(eta[0],1.f),g[ks[slot]*d*d+ij]);
    matrix[i]=__fadd_rn(__fadd_rn(first,second),__fmul_rn(1.e-8f,eye));
  }
  if(i<(int64_t)b*d) rhs[i]=v[ks[i/d]*d+i%d];
}

__global__ void center_store(const int64_t* ks, const float* answer, const float* eta,
    float* centers, int64_t elements, int d) {
  int64_t i=(int64_t)blockIdx.x*blockDim.x+threadIdx.x;
  if(i<elements) centers[ks[i/d]*d+i%d]=__fmul_rn(eta[0],answer[i]);
}

void check(torch::Tensor ks, std::initializer_list<torch::Tensor> tensors) {
  TORCH_CHECK(ks.is_cuda() && ks.scalar_type()==torch::kInt64 && ks.is_contiguous() && ks.dim()==1);
  for(const auto& t:tensors) TORCH_CHECK(t.device()==ks.device() && t.scalar_type()==torch::kFloat32 && t.is_contiguous());
}

void write_stats(torch::Tensor ks,torch::Tensor dg,torch::Tensor dv,torch::Tensor ds,
    torch::Tensor g,torch::Tensor v,torch::Tensor s,bool replace) {
  check(ks,{dg,dv,ds,g,v,s});int b=ks.numel(),d=v.size(1);
  TORCH_CHECK(g.dim()==3 && g.size(0)==v.size(0) && g.size(1)==d && g.size(2)==d);
  TORCH_CHECK(dg.numel()==(int64_t)b*d*d && dv.numel()==(int64_t)b*d && ds.numel()==b && s.numel()==v.size(0));
  c10::cuda::CUDAGuard guard(ks.device());if(!b)return;
  stats_write<<<((int64_t)b*d*d+255)/256,256,0,at::cuda::getCurrentCUDAStream()>>>(
    ks.data_ptr<int64_t>(),dg.data_ptr<float>(),dv.data_ptr<float>(),ds.data_ptr<float>(),
    g.data_ptr<float>(),v.data_ptr<float>(),s.data_ptr<float>(),b,d,replace);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

std::vector<torch::Tensor> prepare(torch::Tensor ks,torch::Tensor g,torch::Tensor v,
    torch::Tensor s,torch::Tensor eta) {
  check(ks,{g,v,s,eta});int b=ks.numel(),d=v.size(1);
  TORCH_CHECK(g.dim()==3 && g.size(0)==v.size(0) && g.size(1)==d && g.size(2)==d && s.numel()==v.size(0) && eta.numel()>0);
  c10::cuda::CUDAGuard guard(ks.device());
  auto matrix=torch::empty({b,d,d},g.options());auto rhs=torch::empty({b,d,1},v.options());
  if(b) {
    system_prepare<<<((int64_t)b*d*d+255)/256,256,0,at::cuda::getCurrentCUDAStream()>>>(
      ks.data_ptr<int64_t>(),g.data_ptr<float>(),v.data_ptr<float>(),s.data_ptr<float>(),
      eta.data_ptr<float>(),matrix.data_ptr<float>(),rhs.data_ptr<float>(),b,d);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  return {matrix,rhs};
}

void scatter(torch::Tensor ks,torch::Tensor answer,torch::Tensor eta,torch::Tensor centers) {
  check(ks,{answer,eta,centers});int d=centers.size(1);int64_t n=ks.numel()*d;
  TORCH_CHECK(answer.numel()==n && eta.numel()>0);
  c10::cuda::CUDAGuard guard(ks.device());if(!n)return;
  center_store<<<(n+255)/256,256,0,at::cuda::getCurrentCUDAStream()>>>(
    ks.data_ptr<int64_t>(),answer.data_ptr<float>(),eta.data_ptr<float>(),centers.data_ptr<float>(),n,d);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME,m) {
 m.def("write_stats",&write_stats);m.def("prepare",&prepare);m.def("scatter",&scatter);
}
