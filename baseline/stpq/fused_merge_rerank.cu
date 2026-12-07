// Merge already-sorted per-cluster lists with a shared-memory heap, then rerank.
// One block/query; no global Top-R materialization in the production path.
#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_fp16.h>
__device__ bool ahead(float a,int ia,float b,int ib){return a>b||(a==b&&ia<ib);}
__global__ void fused_rank(const float* local_s,const int* local_i,const int8_t* tail,
 const half* scales,const half* q,const int* original,int tc,int lk,int r,int d,int dh,
 int* out,float* out_s,int* debug_i,float* debug_s){
 int qi=blockIdx.x,tid=threadIdx.x,lane=tid%32,warp=tid/32,dt=d-dh,ng=dt/32;
 extern __shared__ int tc_workspace[];
 int* heap=tc_workspace;int* pos=heap+tc;int* best_ids=pos+tc;
 float* best_scores=reinterpret_cast<float*>(best_ids+tc);
 __shared__ int rows[128],final_ids[128];
 __shared__ float head[128],scores[128];
 long long base=(long long)qi*tc*lk;
 for(int i=tid;i<tc;i+=blockDim.x){int row=local_i[base+i*lk];pos[i]=0;heap[i]=i;
  best_scores[i]=row>=0?local_s[base+i*lk]:-INFINITY;best_ids[i]=row>=0?original[row]:INT_MAX;}
 __syncthreads();
 if(tid==0){
  // Build max heap of list heads. Each list is sorted by score, then original ID.
  for(int root=tc/2-1;root>=0;--root){int at=root,key=heap[at];
   while(at*2+1<tc){int child=at*2+1;
    if(child+1<tc&&ahead(best_scores[heap[child+1]],best_ids[heap[child+1]],best_scores[heap[child]],best_ids[heap[child]]))++child;
    if(!ahead(best_scores[heap[child]],best_ids[heap[child]],best_scores[key],best_ids[key]))break;
    heap[at]=heap[child];at=child;}heap[at]=key;
  }
  for(int j=0;j<r;++j){int key=heap[0],p=pos[key];int row=p<lk?local_i[base+key*lk+p]:-1;
   rows[j]=row;head[j]=row>=0?best_scores[key]:-INFINITY;
   ++pos[key];int next=pos[key]<lk?local_i[base+key*lk+pos[key]]:-1;
   best_scores[key]=next>=0?local_s[base+key*lk+pos[key]]:-INFINITY;best_ids[key]=next>=0?original[next]:INT_MAX;
   int at=0;while(at*2+1<tc){int child=at*2+1;
    if(child+1<tc&&ahead(best_scores[heap[child+1]],best_ids[heap[child+1]],best_scores[heap[child]],best_ids[heap[child]]))++child;
    if(!ahead(best_scores[heap[child]],best_ids[heap[child]],best_scores[key],best_ids[key]))break;
    heap[at]=heap[child];at=child;}heap[at]=key;
  }
 }
 __syncthreads();
 if(debug_i&&tid<r){debug_i[qi*r+tid]=rows[tid];debug_s[qi*r+tid]=head[tid];}
 for(int j=warp;j<r;j+=4){int row=rows[j];float sum=0.f;
  if(row>=0)for(int col=lane*4;col<dt;col+=128){unsigned v=*reinterpret_cast<const unsigned*>(tail+static_cast<size_t>(row)*dt+col);float sc=__half2float(scales[static_cast<size_t>(row)*ng+col/32]);
   #pragma unroll
   for(int t=0;t<4;++t){int value=static_cast<int>(static_cast<signed char>((v>>(8*t))&255));float decoded=__half2float(__float2half_rn(value*sc));sum+=decoded*__half2float(q[qi*d+dh+col+t]);}}
  for(int off=16;off;off/=2)sum+=__shfl_down_sync(0xffffffff,sum,off);
  if(lane==0){scores[j]=row>=0?head[j]+sum:-INFINITY;final_ids[j]=row>=0?original[row]:-1;}
 }
 __syncthreads();
 if(tid==0)for(int k=0;k<10;++k){int best=-1,bi=INT_MAX;float bs=-INFINITY;
  for(int j=0;j<r;++j)if(final_ids[j]>=0&&ahead(scores[j],final_ids[j],bs,bi)){bs=scores[j];bi=final_ids[j];best=j;}
  out[qi*10+k]=best>=0?bi:-1;out_s[qi*10+k]=bs;if(best>=0)final_ids[best]=-1;}
}
std::vector<torch::Tensor> fused_merge_rerank(torch::Tensor ls,torch::Tensor li,torch::Tensor tail,torch::Tensor scales,torch::Tensor q,torch::Tensor original,int64_t dh,int64_t lk,int64_t r,bool debug){
 TORCH_CHECK(ls.is_cuda()&&ls.scalar_type()==torch::kFloat32&&ls.is_contiguous()&&ls.dim()==2,"local scores");
 TORCH_CHECK(li.device()==ls.device()&&li.scalar_type()==torch::kInt32&&li.is_contiguous()&&li.sizes()==ls.sizes(),"local IDs");
 TORCH_CHECK(tail.device()==ls.device()&&tail.scalar_type()==torch::kInt8&&tail.is_contiguous()&&tail.dim()==2,"tail codes");
 for(auto t:{scales,q})TORCH_CHECK(t.device()==ls.device()&&t.scalar_type()==torch::kFloat16&&t.is_contiguous()&&t.dim()==2,"half matrices");
 TORCH_CHECK(original.device()==ls.device()&&original.scalar_type()==torch::kInt32&&original.is_contiguous()&&original.numel()==tail.size(0),"original IDs");
 TORCH_CHECK(lk>0&&ls.size(1)%lk==0&&ls.size(1)/lk>0&&ls.size(1)/lk<=1024&&r>=10&&r<=128&&ls.size(1)>=r,"candidate limits");
 int d=q.size(1),dt=d-dh,tc=ls.size(1)/lk;
 TORCH_CHECK(dt>0&&dt%32==0&&tail.size(1)==dt&&q.size(0)==ls.size(0)&&scales.size(0)==tail.size(0)&&scales.size(1)==dt/32,"rerank shapes");
 c10::cuda::CUDAGuard guard(ls.device());auto ids=torch::empty({q.size(0),10},li.options()),scores=torch::empty({q.size(0),10},ls.options());
 auto di=torch::empty({debug?q.size(0):0,r},li.options()),ds=torch::empty({debug?q.size(0):0,r},ls.options());
 const size_t smem_bytes=tc*(3*sizeof(int)+sizeof(float));
 fused_rank<<<q.size(0),128,smem_bytes,c10::cuda::getCurrentCUDAStream()>>>(ls.data_ptr<float>(),li.data_ptr<int>(),tail.data_ptr<int8_t>(),(half*)scales.data_ptr(),(half*)q.data_ptr(),original.data_ptr<int>(),tc,lk,r,d,dh,ids.data_ptr<int>(),scores.data_ptr<float>(),debug?di.data_ptr<int>():nullptr,debug?ds.data_ptr<float>():nullptr);
 C10_CUDA_KERNEL_LAUNCH_CHECK();return {ids,scores,di,ds};
}
