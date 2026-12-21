// Isolated fused shared-heap merge plus three-tier midrise rerank.
#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_fp16.h>
__device__ bool ahead(float a,int ia,float b,int ib){return a>b||(a==b&&ia<ib);}
__global__ void fused_rank(const float* local_s,const int* local_i,const uint8_t* h0,const uint8_t* mid,const uint8_t* far,
 const float* s0,const float* sm,const float* sf,const float* q,const half* bh,const half* ba,
 const int* original,int tc,int lk,int r,int d,int dh,int dm,int df,int mode,int d0,int b0,int b1,int bf,int stride0,int stride1,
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
   // 7-bit stream: each warp loads seven words per 32D tile.
   for(int basecol=0;basecol<df;basecol+=32){
    const unsigned* words=reinterpret_cast<const unsigned*>(far+size_t(row)*(df*bf/8)+basecol*bf/8);
    unsigned v=lane<bf?words[lane]:0;int bit=lane*bf,wi=bit/32,shift=bit%32;
    unsigned lo=__shfl_sync(0xffffffff,v,wi),hi=__shfl_sync(0xffffffff,v,min(wi+1,bf-1));
    unsigned u=lo>>shift;if(shift+bf>32)u|=hi<<(32-shift);
    b+=(float(u&((1u<<bf)-1))-(float((1<<bf)-1)*.5f))*q[qi*d+dh+basecol+lane];
   }
   if(mode==2)for(int col=lane;col<dh;col+=32){
    bool first=col<d0;int j=first?col:col-d0,bits=first?b0:b1,bit=j*bits,wi=bit/32,shift=bit%32;
    const unsigned* words=reinterpret_cast<const unsigned*>((first?h0:mid)+size_t(row)*(first?stride0:stride1));
    unsigned u=words[wi]>>shift;if(shift+bits>32)u|=words[wi+1]<<(32-shift);
    u&=(1u<<bits)-1;
    float hf=(float(u)-(float((1<<bits)-1)*.5f))*(first?s0[row]:sm[row]);
    float hh=__half2float(__float2half_rn(hf)),qf=q[qi*d+col],qh=__half2float(__float2half_rn(qf));
    // Correct BOTH query-half and decoded-head-half rounding.
    correction+=(qf-qh)*hh+qf*(hf-hh);
   }
  }
  for(int off=16;off;off/=2){a+=__shfl_down_sync(0xffffffff,a,off);b+=__shfl_down_sync(0xffffffff,b,off);correction+=__shfl_down_sync(0xffffffff,correction,off);}
  if(lane==0){
   float score=-INFINITY;
   if(row>=0){
    score=head[j];
    if(mode!=0)score-=__half2float(bh[row]);
    if(mode==2)score+=correction;
    score+=b*sf[row];score+=__half2float(ba[row]);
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
std::vector<torch::Tensor> fused_merge_rerank(torch::Tensor ls,torch::Tensor li,torch::Tensor h,torch::Tensor mid,torch::Tensor far,
 torch::Tensor s0,torch::Tensor sm,torch::Tensor sf,torch::Tensor q,torch::Tensor bh,torch::Tensor ba,torch::Tensor original,
 int64_t lk,int64_t r,int64_t mode,bool debug,int64_t d0,int64_t b0,int64_t b1,int64_t bf){
 TORCH_CHECK(ls.is_cuda()&&ls.scalar_type()==torch::kFloat32&&ls.is_contiguous()&&ls.dim()==2,"local scores");
 TORCH_CHECK(li.device()==ls.device()&&li.scalar_type()==torch::kInt32&&li.is_contiguous()&&li.sizes()==ls.sizes(),"local IDs");
 for(auto t:{h,mid,far})TORCH_CHECK(t.device()==ls.device()&&t.scalar_type()==torch::kUInt8&&t.is_contiguous()&&t.dim()==2,"packed codes");
 for(auto t:{s0,sm,sf,q})TORCH_CHECK(t.device()==ls.device()&&t.scalar_type()==torch::kFloat32&&t.is_contiguous(),"FP32 scales/query");
 for(auto t:{bh,ba})TORCH_CHECK(t.device()==ls.device()&&t.scalar_type()==torch::kFloat16&&t.is_contiguous(),"FP16 head/bias");
 TORCH_CHECK(original.device()==ls.device()&&original.scalar_type()==torch::kInt32&&original.is_contiguous(),"original IDs");
 TORCH_CHECK(lk>0&&ls.size(1)%lk==0&&ls.size(1)/lk>0&&ls.size(1)/lk<=2000&&r>=10&&r<=256,"candidate limits");
 int df=far.size(1)*8/bf,d=q.size(1),dh=d0+mid.size(1)*8/b1,dm=0,tc=ls.size(1)/lk;auto n=h.size(0);
 TORCH_CHECK(dh+df<=d&&dh>0&&dh<=512&&dh%32==0&&d0>0&&d0<=dh&&d0%32==0&&df>=0&&df%32==0&&h.size(1)==d0*b0/8&&mid.size(1)==(dh-d0)*b1/8&&far.size(1)==df*bf/8&&q.dim()==2&&q.size(0)==ls.size(0)&&h.dim()==2,"dimensions");
 TORCH_CHECK(mid.size(0)==n&&far.size(0)==n&&s0.numel()==n&&sm.numel()==n&&sf.numel()==n&&bh.numel()==n&&ba.numel()==n&&original.numel()==n,"row sizes");
 TORCH_CHECK(mode>=0&&mode<=2,"bias/correction mode");
 c10::cuda::CUDAGuard guard(ls.device());auto ids=torch::empty({q.size(0),10},li.options()),scores=torch::empty({q.size(0),10},ls.options());
 auto di=torch::empty({debug?q.size(0):0,r},li.options()),ds=torch::empty({debug?q.size(0):0,r},ls.options()),fs=torch::empty_like(ds);
 const size_t smem_bytes=tc*(3*sizeof(int)+sizeof(float));
 fused_rank<<<q.size(0),128,smem_bytes,c10::cuda::getCurrentCUDAStream()>>>(ls.data_ptr<float>(),li.data_ptr<int>(),h.data_ptr<uint8_t>(),mid.data_ptr<uint8_t>(),far.data_ptr<uint8_t>(),s0.data_ptr<float>(),sm.data_ptr<float>(),sf.data_ptr<float>(),q.data_ptr<float>(),(half*)bh.data_ptr(),(half*)ba.data_ptr(),original.data_ptr<int>(),tc,lk,r,d,dh,dm,df,mode,d0,b0,b1,bf,h.size(1),mid.size(1),ids.data_ptr<int>(),scores.data_ptr<float>(),debug?di.data_ptr<int>():nullptr,debug?ds.data_ptr<float>():nullptr,debug?fs.data_ptr<float>():nullptr);
 C10_CUDA_KERNEL_LAUNCH_CHECK();return {ids,scores,di,ds,fs};
}
