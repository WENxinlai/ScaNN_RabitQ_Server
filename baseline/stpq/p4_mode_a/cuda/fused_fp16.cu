// Isolated fused shared-heap merge plus three-tier midrise rerank.
#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_fp16.h>
__device__ bool ahead(float a,int ia,float b,int ib){return a>b||(a==b&&ia<ib);}
__global__ void fused_rank(const float* local_s,const int* local_i,const uint8_t* mid,const uint8_t* far,
 const float* sm,const float* sf,const float* q,const half* h,const half* bh,const half* ba,
 const int* original,int tc,int lk,int r,int d,int dh,int dm,int df,int mode,
 int* out,float* out_s,int* debug_i,float* debug_s,float* debug_final){
 int qi=blockIdx.x,tid=threadIdx.x,lane=tid%32,warp=tid/32;
 extern __shared__ int tc_workspace[];
 int* heap=tc_workspace;int* pos=heap+tc;int* best_ids=pos+tc;
 float* best_scores=reinterpret_cast<float*>(best_ids+tc);
 __shared__ int rows[256],final_ids[256];
 __shared__ float head[256],scores[256];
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
 if(debug_i)for(int j=tid;j<r;j+=blockDim.x){debug_i[qi*r+j]=rows[j];debug_s[qi*r+j]=head[j];}
 for(int j=warp;j<r;j+=4){int row=rows[j];float a=0.f,b=0.f,correction=0.f;
  if(row>=0){
   for(int col=lane*4;col<dm;col+=128){unsigned v=*reinterpret_cast<const unsigned*>(mid+static_cast<size_t>(row)*dm+col);
    #pragma unroll
    for(int t=0;t<4;++t)a+=(float((v>>(8*t))&255)-127.5f)*q[qi*d+dh+col+t];
   }
   for(int col=lane*4;col<df;col+=128){unsigned v=*reinterpret_cast<const uint16_t*>(far+static_cast<size_t>(row)*(df/2)+col/2);
    #pragma unroll
    for(int t=0;t<4;++t)b+=(float((v>>(4*t))&15)-7.5f)*q[qi*d+dh+dm+col+t];
   }
   if(mode==2)for(int col=lane;col<dh;col+=32){float qf=q[qi*d+col];
    correction+=(qf-__half2float(__float2half_rn(qf)))*__half2float(h[static_cast<size_t>(row)*dh+col]);
   }
  }
  for(int off=16;off;off/=2){a+=__shfl_down_sync(0xffffffff,a,off);b+=__shfl_down_sync(0xffffffff,b,off);correction+=__shfl_down_sync(0xffffffff,correction,off);}
  if(lane==0){
   float score=-INFINITY;
   if(row>=0){
    score=head[j];
    if(mode!=0)score-=__half2float(bh[row]);
    if(mode==2)score+=correction;
    score+=a*sm[row];score+=b*sf[row];score+=__half2float(ba[row]);
   }
   scores[j]=score;final_ids[j]=row>=0?original[row]:-1;
   if(debug_final)debug_final[qi*r+j]=score;
  }
 }
 __syncthreads();
 if(tid==0)for(int k=0;k<10;++k){int best=-1,bi=INT_MAX;float bs=-INFINITY;
  for(int j=0;j<r;++j)if(final_ids[j]>=0&&ahead(scores[j],final_ids[j],bs,bi)){bs=scores[j];bi=final_ids[j];best=j;}
  out[qi*10+k]=best>=0?bi:-1;out_s[qi*10+k]=bs;if(best>=0)final_ids[best]=-1;}
}
std::vector<torch::Tensor> fused_merge_rerank(torch::Tensor ls,torch::Tensor li,torch::Tensor mid,torch::Tensor far,
 torch::Tensor sm,torch::Tensor sf,torch::Tensor q,torch::Tensor h,torch::Tensor bh,torch::Tensor ba,torch::Tensor original,
 int64_t lk,int64_t r,int64_t mode,bool debug){
 TORCH_CHECK(ls.is_cuda()&&ls.scalar_type()==torch::kFloat32&&ls.is_contiguous()&&ls.dim()==2,"local scores");
 TORCH_CHECK(li.device()==ls.device()&&li.scalar_type()==torch::kInt32&&li.is_contiguous()&&li.sizes()==ls.sizes(),"local IDs");
 for(auto t:{mid,far})TORCH_CHECK(t.device()==ls.device()&&t.scalar_type()==torch::kUInt8&&t.is_contiguous()&&t.dim()==2,"packed codes");
 for(auto t:{sm,sf,q})TORCH_CHECK(t.device()==ls.device()&&t.scalar_type()==torch::kFloat32&&t.is_contiguous(),"FP32 scales/query");
 for(auto t:{h,bh,ba})TORCH_CHECK(t.device()==ls.device()&&t.scalar_type()==torch::kFloat16&&t.is_contiguous(),"FP16 head/bias");
 TORCH_CHECK(original.device()==ls.device()&&original.scalar_type()==torch::kInt32&&original.is_contiguous(),"original IDs");
 TORCH_CHECK(lk>0&&ls.size(1)%lk==0&&ls.size(1)/lk>0&&ls.size(1)/lk<=2000&&r>=10&&r<=256&&ls.size(1)>=r,"candidate limits");
 int dh=h.size(1),dm=mid.size(1),df=far.size(1)*2,d=q.size(1),tc=ls.size(1)/lk;auto n=h.size(0);
 TORCH_CHECK(d==dh+dm+df&&dm>=0&&df>=0&&dm%4==0&&df%4==0&&q.dim()==2&&q.size(0)==ls.size(0)&&h.dim()==2,"dimensions");
 TORCH_CHECK(mid.size(0)==n&&far.size(0)==n&&sm.numel()==n&&sf.numel()==n&&bh.numel()==n&&ba.numel()==n&&original.numel()==n,"row sizes");
 TORCH_CHECK(mode>=0&&mode<=2,"bias/correction mode");
 c10::cuda::CUDAGuard guard(ls.device());auto ids=torch::empty({q.size(0),10},li.options()),scores=torch::empty({q.size(0),10},ls.options());
 auto di=torch::empty({debug?q.size(0):0,r},li.options()),ds=torch::empty({debug?q.size(0):0,r},ls.options()),fs=torch::empty_like(ds);
 const size_t smem_bytes=tc*(3*sizeof(int)+sizeof(float));
 fused_rank<<<q.size(0),128,smem_bytes,c10::cuda::getCurrentCUDAStream()>>>(ls.data_ptr<float>(),li.data_ptr<int>(),mid.data_ptr<uint8_t>(),far.data_ptr<uint8_t>(),sm.data_ptr<float>(),sf.data_ptr<float>(),q.data_ptr<float>(),(half*)h.data_ptr(),(half*)bh.data_ptr(),(half*)ba.data_ptr(),original.data_ptr<int>(),tc,lk,r,d,dh,dm,df,mode,ids.data_ptr<int>(),scores.data_ptr<float>(),debug?di.data_ptr<int>():nullptr,debug?ds.data_ptr<float>():nullptr,debug?fs.data_ptr<float>():nullptr);
 C10_CUDA_KERNEL_LAUNCH_CHECK();return {ids,scores,di,ds,fs};
}
