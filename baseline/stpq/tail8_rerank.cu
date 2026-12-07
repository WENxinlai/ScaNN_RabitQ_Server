#include <torch/extension.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_fp16.h>
// Four warps per query. Each warp scores one candidate at a time.
__global__ void tail_rank(const int8_t* tail,const half* scale,const half* q,const int* cand,const float* head,
 const int* original,int d,int dh,int r,int* out,float* out_s){
 int qi=blockIdx.x,tid=threadIdx.x,lane=tid%32,warp=tid/32,dt=d-dh,ng=dt/32;
 __shared__ float scores[128];__shared__ int ids[128];
 for(int j=warp;j<r;j+=4){
  int row=cand[qi*r+j];float sum=0.f;
  if(row>=0){
   for(int col=lane*4;col<dt;col+=128){
    unsigned v=*reinterpret_cast<const unsigned*>(tail+static_cast<size_t>(row)*dt+col);
    float sc=__half2float(scale[static_cast<size_t>(row)*ng+col/32]);
    #pragma unroll
    for(int t=0;t<4;++t){int value=static_cast<int>(static_cast<signed char>((v>>(8*t))&255));
     float decoded=__half2float(__float2half_rn(value*sc));
     sum+=decoded*__half2float(q[qi*d+dh+col+t]);
    }
   }
  }
  for(int offset=16;offset;offset/=2)sum+=__shfl_down_sync(0xffffffff,sum,offset);
  if(lane==0){scores[j]=row>=0?head[qi*r+j]+sum:-INFINITY;ids[j]=row>=0?original[row]:-1;}
 }
 __syncthreads();
 if(tid==0){
  for(int k=0;k<10;++k){int best=-1;float bs=-INFINITY;int bi=INT_MAX;
   for(int j=0;j<r;++j)if(ids[j]>=0&&(scores[j]>bs||(scores[j]==bs&&ids[j]<bi))){bs=scores[j];bi=ids[j];best=j;}
   out[qi*10+k]=best>=0?bi:-1;out_s[qi*10+k]=bs;if(best>=0)ids[best]=-1;
  }
 }
}
std::vector<torch::Tensor> stage2(torch::Tensor tail,torch::Tensor scales,torch::Tensor q,torch::Tensor ids,torch::Tensor scores,torch::Tensor original,int64_t dh){
 TORCH_CHECK(tail.is_cuda()&&tail.scalar_type()==torch::kInt8&&tail.is_contiguous()&&tail.dim()==2,"tail int8 matrix");
 for(auto t:{scales,q})TORCH_CHECK(t.device()==tail.device()&&t.scalar_type()==torch::kFloat16&&t.is_contiguous()&&t.dim()==2,"FP16 matrix");
 TORCH_CHECK(ids.device()==tail.device()&&ids.scalar_type()==torch::kInt32&&ids.is_contiguous()&&ids.dim()==2,"candidate IDs");
 TORCH_CHECK(scores.device()==tail.device()&&scores.scalar_type()==torch::kFloat32&&scores.is_contiguous()&&scores.sizes()==ids.sizes(),"candidate scores");
 TORCH_CHECK(original.device()==tail.device()&&original.scalar_type()==torch::kInt32&&original.is_contiguous()&&original.numel()==tail.size(0),"original IDs");
 int d=q.size(1),dt=d-dh,r=ids.size(1);
 TORCH_CHECK(dt>0&&dt%32==0&&tail.size(1)==dt&&scales.size(0)==tail.size(0)&&scales.size(1)==dt/32&&q.size(0)==ids.size(0)&&r>=10&&r<=128,"rerank shapes");
 c10::cuda::CUDAGuard guard(tail.device());auto oi=torch::empty({q.size(0),10},ids.options());auto os=torch::empty({q.size(0),10},scores.options());
 tail_rank<<<q.size(0),128,0,c10::cuda::getCurrentCUDAStream()>>>(tail.data_ptr<int8_t>(),(half*)scales.data_ptr(),(half*)q.data_ptr(),ids.data_ptr<int>(),scores.data_ptr<float>(),original.data_ptr<int>(),d,dh,r,oi.data_ptr<int>(),os.data_ptr<float>());
 C10_CUDA_KERNEL_LAUNCH_CHECK();return {oi,os};
}
