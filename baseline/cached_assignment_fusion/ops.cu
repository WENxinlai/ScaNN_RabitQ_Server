#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <climits>

// Each row keeps all K losses. Updated entries flow directly into argmin;
// unchanged entries are read from cache. Arithmetic matches store_losses.
__global__ void update_min(const float* dots,const float* xn,const float* cn,
 const float* eta,const int64_t* inverse,float* cache,int64_t* labels,float* losses,
 int k,int changed) {
 int row=blockIdx.x,t=threadIdx.x;float best=INFINITY;int id=INT_MAX,nan=0;
 for(int j=t;j<k;j+=256){
   int p=inverse[j];float v;
   if(p>=0){
     float s=xn[row],z=dots[(int64_t)row*changed+p];
     float r=__fsub_rn(__fadd_rn(s,cn[p]),__fmul_rn(2.f,z));
     float diff=__fsub_rn(s,z);
     float parallel=__fdiv_rn(__fmul_rn(diff,diff),fmaxf(s,1.e-8f));
     v=__fadd_rn(__fmul_rn(eta[row],parallel),__fsub_rn(r,parallel));
     cache[(int64_t)row*k+j]=v;
   }else v=cache[(int64_t)row*k+j];
   nan|=isnan(v);
   if(v<best||(v==best&&j<id)){best=v;id=j;}
 }
 __shared__ float bv[256];__shared__ int bi[256],bn[256];
 bv[t]=best;bi[t]=id;bn[t]=nan;__syncthreads();
 for(int stride=128;stride;stride>>=1){
   if(t<stride){float v=bv[t+stride];int j=bi[t+stride];
     if(v<bv[t]||(v==bv[t]&&j<bi[t])){bv[t]=v;bi[t]=j;}
     bn[t]|=bn[t+stride];}
   __syncthreads();
 }
 if(!t){bool invalid=bn[0]||bv[0]==INFINITY;labels[row]=invalid?-1:bi[0];losses[row]=invalid?INFINITY:bv[0];}
}
void run(torch::Tensor dots,torch::Tensor xn,torch::Tensor cn,torch::Tensor eta,
 torch::Tensor inverse,torch::Tensor cache,torch::Tensor labels,torch::Tensor losses){
 TORCH_CHECK(dots.is_cuda()&&dots.dim()==2&&cache.dim()==2);
 for(const auto& a:{dots,xn,cn,eta,cache,losses})
   TORCH_CHECK(a.device()==dots.device()&&a.scalar_type()==torch::kFloat32&&a.is_contiguous());
 for(const auto& a:{inverse,labels})
   TORCH_CHECK(a.device()==dots.device()&&a.scalar_type()==torch::kInt64&&a.is_contiguous());
 int64_t n=cache.size(0),k=cache.size(1),w=dots.size(1);
 TORCH_CHECK(n<=INT_MAX&&k>0&&k<INT_MAX&&w<=k&&dots.size(0)==n);
 TORCH_CHECK(xn.numel()==n&&eta.numel()==n&&labels.numel()==n&&losses.numel()==n);
 TORCH_CHECK(inverse.numel()==k&&cn.numel()==w);
 c10::cuda::CUDAGuard guard(dots.device());if(!n)return;
 update_min<<<n,256,0,at::cuda::getCurrentCUDAStream()>>>(dots.data_ptr<float>(),xn.data_ptr<float>(),cn.data_ptr<float>(),
 eta.data_ptr<float>(),inverse.data_ptr<int64_t>(),cache.data_ptr<float>(),labels.data_ptr<int64_t>(),losses.data_ptr<float>(),k,w);
 C10_CUDA_KERNEL_LAUNCH_CHECK();
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m){m.def("run",&run);}
