// P1 validation: 8/9/10-bit segments, dynamic 32-aligned boundaries, optional self exclusion.
// Decoupled residual-head scan, derived from query_kernels/twowarp_v9.cu.
// Two warps share 32 queries and 16 candidates; candidate K-tiles are 64D.
#include <torch/extension.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_fp16.h>
#include <mma.h>
using namespace nvcuda;

__global__ void expand_tiles(const int* ptr,const int* prefix,int* tasks,int* bases,int nc){
 int c=blockIdx.x;int n=(ptr[c+1]-ptr[c]+31)/32;
 for(int j=threadIdx.x;j<n;j+=blockDim.x){tasks[prefix[c]+j]=c;bases[prefix[c]+j]=j*32;}
}
template<int LK> __global__ void head_scan(const uint8_t* code0,const uint8_t* code1,const float* scale0,const float* scale1,const half* q,const half* beta,bool use_beta,int d,const int* offsets,
 const int* qids,const int* ranks,const int* ptr,const float* coarse,const int* tasks,const int* bases,
 const int* prefix,int nc,int tc,float* os,int* oi,int d0,int b0,int b1,int stride0,int stride1,const int* exclude){
 if(blockIdx.x>=prefix[nc])return;
 int c=tasks[blockIdx.x],begin=offsets[c],end=offsets[c+1];
 int qb=ptr[c]+bases[blockIdx.x],nq=min(32,ptr[c+1]-qb);
 if(begin==end||nq<=0)return;
 int tid=threadIdx.x,warp=tid/32,lane=tid%32,owned=warp*16+lane;
 extern __shared__ __align__(16) unsigned char shared[];
 half* sq=reinterpret_cast<half*>(shared);half* sv=sq+32*d;
 float* sr=reinterpret_cast<float*>(sv); // reuse candidate scratch after all MMA loads
 for(int i=tid;i<32*(d/8);i+=64){
  int row=i/(d/8),col=(i%(d/8))*8;int dst=(col/16)*32*16+row*16+col%16;
  uint4 v=make_uint4(0,0,0,0);if(row<nq)v=*reinterpret_cast<const uint4*>(q+qids[qb+row]*d+col);
  *reinterpret_cast<uint4*>(sq+dst)=v;
 }
 float bs[LK];int bi[LK];
 #pragma unroll
 for(int j=0;j<LK;++j){bs[j]=-INFINITY;bi[j]=-1;}
 __syncthreads();
 for(int cb=begin;cb<end;cb+=16){
  wmma::fragment<wmma::matrix_a,16,16,16,half,wmma::row_major>a;
  wmma::fragment<wmma::matrix_b,16,16,16,half,wmma::col_major>b;
  wmma::fragment<wmma::accumulator,16,16,16,float>acc;wmma::fill_fragment(acc,0.f);
  for(int kd=0;kd<d;kd+=64){
   // One thread decodes one 16D tile: five uint32 (10b) or four (8b).
   int row=tid/4,tile=tid%4;int dst=tile*256+row*16;
   if(cb+row<end){
    int col=kd+tile*16;
    if(col<d){
     bool first=col<d0;int bits=first?b0:b1;float scale=first?scale0[cb+row]:scale1[cb+row];
     int local=first?col:col-d0;
     const uint8_t* bytes=(first?code0:code1)+size_t(cb+row)*(first?stride0:stride1)+local*bits/8;
     // 9-bit /16D =18B: use aligned uint16 loads, never misaligned uint32.
     unsigned v[5];unsigned short z[9];
     if(bits==9){const unsigned short* p=reinterpret_cast<const unsigned short*>(bytes);
      #pragma unroll
      for(int t=0;t<9;++t)z[t]=p[t];
     }else{const unsigned* p=reinterpret_cast<const unsigned*>(bytes);v[0]=p[0];v[1]=p[1];v[2]=p[2];v[3]=p[3];v[4]=bits==10?p[4]:0;}
     #pragma unroll
     for(int j=0;j<16;++j){int bit=j*bits;unsigned u;
      if(bits==9){int w=bit/16,shift=bit%16;u=unsigned(z[w])>>shift;if(shift+bits>16)u|=unsigned(z[w+1])<<(16-shift);}
      else{int w=bit/32,shift=bit%32;u=v[w]>>shift;if(shift+bits>32)u|=v[w+1]<<(32-shift);}
      u&=(1u<<bits)-1;sv[dst+j]=__float2half_rn((float(u)-float((1<<bits)-1)*.5f)*scale);
     }
    }else{
     #pragma unroll
     for(int j=0;j<16;++j)sv[dst+j]=__float2half_rn(0.f);
    }
   }else{
    #pragma unroll
    for(int j=0;j<16;++j)sv[dst+j]=__float2half_rn(0.f);
   }
   __syncthreads();
   if(warp*16<nq){
    for(int kk=0;kk<64&&kd+kk<d;kk+=16){
     wmma::load_matrix_sync(a,sq+(kd+kk)*32+warp*256,16);
     wmma::load_matrix_sync(b,sv+kk*16,16);wmma::mma_sync(acc,a,b,acc);
    }
   }
   __syncthreads();
  }
  if(warp*16<nq)wmma::store_matrix_sync(sr+warp*256,acc,16,wmma::mem_row_major);
  __syncwarp();
  if(lane<16&&owned<nq){
   for(int j=0;j<16&&cb+j<end;++j){
    float score=sr[owned*16+j]+coarse[qb+owned];int idx=cb+j;
    if(use_beta)score+=__half2float(beta[idx]);
    if(exclude&&idx==exclude[qids[qb+owned]])continue;
    if(score>bs[LK-1]){
     #pragma unroll
     for(int l=LK-1;l>=0;--l){if(score>bs[l]){if(l<LK-1){bs[l+1]=bs[l];bi[l+1]=bi[l];}bs[l]=score;bi[l]=idx;}}
    }
   }
  }
  __syncthreads();
 }
 if(lane<16&&owned<nq){
  int task=qb+owned;long long o=((long long)qids[task]*tc+ranks[task])*LK;
  #pragma unroll
  for(int j=0;j<LK;++j){os[o+j]=bs[j];oi[o+j]=bi[j];}
 }
}
__global__ void score_keys(const float* s,const int* ids,const int* originals,int64_t* keys,int n){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
 int row=ids[i];if(row<0){keys[i]=INT64_MIN;return;}
 unsigned u=__float_as_uint(s[i]);unsigned ordered=(u&0x80000000u)?~u:(u^0x80000000u);
 unsigned long long key=(static_cast<unsigned long long>(ordered^0x80000000u)<<32)|(0xffffffffu-static_cast<unsigned>(originals[row]));
 keys[i]=static_cast<int64_t>(key);
}
std::vector<torch::Tensor> stage1(torch::Tensor h,torch::Tensor code1,torch::Tensor scale0,torch::Tensor scale1,torch::Tensor q,torch::Tensor offsets,torch::Tensor qids,
 torch::Tensor ranks,torch::Tensor ptr,torch::Tensor coarse,torch::Tensor beta,int64_t tc,int64_t lk,bool use_beta,int64_t d0,int64_t b0,int64_t b1,torch::Tensor exclude){
 TORCH_CHECK(h.is_cuda()&&h.scalar_type()==torch::kUInt8&&h.is_contiguous()&&h.dim()==2,"packed 10-bit head matrix");
 TORCH_CHECK(q.device()==h.device()&&q.scalar_type()==torch::kFloat16&&q.is_contiguous()&&q.dim()==2&&q.size(1)>0&&q.size(1)<=256&&q.size(1)%32==0,"query head shape");
 TORCH_CHECK(beta.device()==h.device()&&beta.scalar_type()==torch::kFloat16&&beta.is_contiguous()&&beta.numel()==h.size(0),"FP16 beta head");
 TORCH_CHECK(h.size(1)==d0*b0/8&&code1.device()==h.device()&&code1.scalar_type()==torch::kUInt8&&code1.is_contiguous()&&code1.dim()==2&&code1.size(0)==h.size(0)&&code1.size(1)==(q.size(1)-d0)*b1/8,"packed head shapes");
 for(auto t:{scale0,scale1})TORCH_CHECK(t.device()==h.device()&&t.scalar_type()==torch::kFloat32&&t.is_contiguous()&&t.numel()==h.size(0),"head scales");
 int d=q.size(1),nc=offsets.numel()-1;
 TORCH_CHECK(d0>0&&d0<=d&&d0%32==0&&(b0==8||b0==9||b0==10)&&(b1==8||b1==9||b1==10),"head segment rules");
 TORCH_CHECK(exclude.is_cuda()&&exclude.scalar_type()==torch::kInt32&&exclude.is_contiguous()&&(exclude.numel()==0||exclude.numel()==q.size(0)),"exclude rows");
 TORCH_CHECK(d>0&&d<=256&&d%16==0&&tc>0&&tc<=nc,"invalid d or top_c");
 for(auto t:{offsets,qids,ranks,ptr})TORCH_CHECK(t.device()==h.device()&&t.scalar_type()==torch::kInt32&&t.is_contiguous()&&t.dim()==1,"int32 metadata");
 TORCH_CHECK(ptr.numel()==nc+1&&qids.numel()==q.size(0)*tc&&ranks.numel()==qids.numel(),"routing sizes");
 TORCH_CHECK(coarse.device()==h.device()&&coarse.scalar_type()==torch::kFloat32&&coarse.is_contiguous()&&coarse.numel()==qids.numel(),"coarse scores");
 TORCH_CHECK(lk==12||lk==16||lk==32||lk==64||lk==128,"unsupported LOCAL_K");
 c10::cuda::CUDAGuard guard(h.device());auto stream=c10::cuda::getCurrentCUDAStream();
 auto oi=h.options().dtype(torch::kInt32),of=h.options().dtype(torch::kFloat32);
 auto counts=torch::floor_divide(ptr.slice(0,1,nc+1)-ptr.slice(0,0,nc)+31,32);
 auto prefix=torch::cat({torch::zeros({1},oi),counts.cumsum(0,torch::kInt32)});
 int blocks=qids.numel()/32+nc;auto tasks=torch::empty({blocks},oi),bases=torch::empty({blocks},oi);
 auto scores=torch::full({q.size(0),tc*lk},-INFINITY,of),ids=torch::full({q.size(0),tc*lk},-1,oi);
 expand_tiles<<<nc,128,0,stream>>>(ptr.data_ptr<int>(),prefix.data_ptr<int>(),tasks.data_ptr<int>(),bases.data_ptr<int>(),nc);
 #define RUN(L) head_scan<L><<<blocks,64,(32*d+1024)*sizeof(half),stream>>>(h.data_ptr<uint8_t>(),code1.data_ptr<uint8_t>(),scale0.data_ptr<float>(),scale1.data_ptr<float>(),(half*)q.data_ptr(),(half*)beta.data_ptr(),use_beta,d,offsets.data_ptr<int>(),qids.data_ptr<int>(),ranks.data_ptr<int>(),ptr.data_ptr<int>(),coarse.data_ptr<float>(),tasks.data_ptr<int>(),bases.data_ptr<int>(),prefix.data_ptr<int>(),nc,tc,scores.data_ptr<float>(),ids.data_ptr<int>(),d0,b0,b1,h.size(1),code1.size(1),exclude.numel()?exclude.data_ptr<int>():nullptr)
 if(lk==12){RUN(12);}else if(lk==16){RUN(16);}else if(lk==32){RUN(32);}else if(lk==64){RUN(64);}else{RUN(128);}
 #undef RUN
 C10_CUDA_KERNEL_LAUNCH_CHECK();return {scores,ids};
}
torch::Tensor merge_keys(torch::Tensor s,torch::Tensor ids,torch::Tensor originals){
 TORCH_CHECK(s.is_cuda()&&s.scalar_type()==torch::kFloat32&&s.is_contiguous(),"scores float32");
 TORCH_CHECK(ids.device()==s.device()&&ids.scalar_type()==torch::kInt32&&ids.is_contiguous()&&ids.sizes()==s.sizes(),"ids shape");
 TORCH_CHECK(originals.device()==s.device()&&originals.scalar_type()==torch::kInt32&&originals.is_contiguous(),"original IDs");
 c10::cuda::CUDAGuard guard(s.device());auto keys=torch::empty_like(s,s.options().dtype(torch::kInt64));
 score_keys<<<(s.numel()+255)/256,256,0,c10::cuda::getCurrentCUDAStream()>>>(s.data_ptr<float>(),ids.data_ptr<int>(),originals.data_ptr<int>(),keys.data_ptr<int64_t>(),s.numel());
 C10_CUDA_KERNEL_LAUNCH_CHECK();return keys;
}
