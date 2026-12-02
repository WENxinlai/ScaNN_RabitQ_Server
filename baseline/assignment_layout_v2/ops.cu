#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <climits>

// Same FP32 expression and rounding as the reference store_losses kernel.
__device__ __forceinline__ float loss(float s,float z,float cn,float eta) {
 float r=__fsub_rn(__fadd_rn(s,cn),__fmul_rn(2.f,z));
 float diff=__fsub_rn(s,z);
 float p=__fdiv_rn(__fmul_rn(diff,diff),fmaxf(s,1.e-8f));
 return __fadd_rn(__fmul_rn(eta,p),__fsub_rn(r,p));
}
__global__ void store_2d(const float* dots,const float* xn,const float* cn,
 const float* eta,const int64_t* columns,float* cache,int k,int w) {
 int row=blockIdx.y,j=blockIdx.x*256+threadIdx.x;
 if(j<w) cache[(int64_t)row*k+columns[j]]=loss(xn[row],dots[(int64_t)row*w+j],cn[j],eta[row]);
}
// Four independent rows per block. Each warp reduces its own row, with no
// cross-warp synchronization. Ties retain the value at the smallest ID.
__global__ void warp_update_min(const float* dots,const float* xn,const float* cn,
 const float* eta,const int64_t* inverse,float* cache,int64_t* labels,float* losses,
 int n,int k,int w) {
 int row=blockIdx.x*4+threadIdx.x/32,lane=threadIdx.x%32;
 if(row>=n)return;
 float best=INFINITY;int id=INT_MAX,nan=0;
 for(int j=lane;j<k;j+=32){
  int p=inverse[j];float v;
  if(p>=0){v=loss(xn[row],dots[(int64_t)row*w+p],cn[p],eta[row]);cache[(int64_t)row*k+j]=v;}
  else v=cache[(int64_t)row*k+j];
  nan|=isnan(v);
  if(v<best||(v==best&&j<id)){best=v;id=j;}
 }
 for(int offset=16;offset;offset>>=1){
  float v=__shfl_down_sync(0xffffffff,best,offset);
  int j=__shfl_down_sync(0xffffffff,id,offset);
  int bad=__shfl_down_sync(0xffffffff,nan,offset);
  if(lane+offset<32){
   if(v<best||(v==best&&j<id)){best=v;id=j;}
   nan|=bad;
  }
 }
 if(!lane){bool invalid=nan||best==INFINITY;labels[row]=invalid?-1:id;losses[row]=invalid?INFINITY:best;}
}
void check(torch::Tensor dots,torch::Tensor xn,torch::Tensor cn,torch::Tensor eta,
 torch::Tensor map,torch::Tensor cache){
 TORCH_CHECK(dots.is_cuda()&&dots.dim()==2&&cache.dim()==2);
 for(const auto& a:{dots,xn,cn,eta,cache})
  TORCH_CHECK(a.device()==dots.device()&&a.scalar_type()==torch::kFloat32&&a.is_contiguous());
 TORCH_CHECK(map.device()==dots.device()&&map.scalar_type()==torch::kInt64&&map.is_contiguous());
 int64_t n=cache.size(0),k=cache.size(1),w=dots.size(1);
 TORCH_CHECK(n<=INT_MAX&&k>0&&k<INT_MAX&&w<=k&&dots.size(0)==n);
 TORCH_CHECK(xn.numel()==n&&eta.numel()==n&&cn.numel()==w);
}
void store(torch::Tensor dots,torch::Tensor xn,torch::Tensor cn,torch::Tensor eta,
 torch::Tensor columns,torch::Tensor cache){
 check(dots,xn,cn,eta,columns,cache);
 TORCH_CHECK(columns.numel()==dots.size(1)&&cache.size(0)<=65535);
 c10::cuda::CUDAGuard guard(dots.device());
 int n=cache.size(0),k=cache.size(1),w=dots.size(1);if(!n||!w)return;
 store_2d<<<dim3((w+255)/256,n),256,0,at::cuda::getCurrentCUDAStream()>>>(dots.data_ptr<float>(),xn.data_ptr<float>(),cn.data_ptr<float>(),eta.data_ptr<float>(),columns.data_ptr<int64_t>(),cache.data_ptr<float>(),k,w);
 C10_CUDA_KERNEL_LAUNCH_CHECK();
}
void run(torch::Tensor dots,torch::Tensor xn,torch::Tensor cn,torch::Tensor eta,
 torch::Tensor inverse,torch::Tensor cache,torch::Tensor labels,torch::Tensor losses){
 check(dots,xn,cn,eta,inverse,cache);
 int n=cache.size(0),k=cache.size(1),w=dots.size(1);
 TORCH_CHECK(inverse.numel()==k&&labels.numel()==n&&losses.numel()==n);
 TORCH_CHECK(labels.device()==dots.device()&&labels.scalar_type()==torch::kInt64&&labels.is_contiguous());
 TORCH_CHECK(losses.device()==dots.device()&&losses.scalar_type()==torch::kFloat32&&losses.is_contiguous());
 c10::cuda::CUDAGuard guard(dots.device());if(!n)return;
 warp_update_min<<<(n+3)/4,128,0,at::cuda::getCurrentCUDAStream()>>>(dots.data_ptr<float>(),xn.data_ptr<float>(),cn.data_ptr<float>(),eta.data_ptr<float>(),inverse.data_ptr<int64_t>(),cache.data_ptr<float>(),labels.data_ptr<int64_t>(),losses.data_ptr<float>(),n,k,w);
 C10_CUDA_KERNEL_LAUNCH_CHECK();
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m){m.def("run",&run);m.def("store",&store);}
