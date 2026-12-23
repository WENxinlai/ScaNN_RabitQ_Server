// SM70. No fast math, no FP contraction. One row per warp or cooperating pair.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>
#include <math.h>
using I = int64_t;
struct Args {
 const float *x, *cp, *rho;
 const I *labels, *order, *inv;
 void *codes;
 float *scale,*term;
 unsigned char *winner;
 int *error;
 int n,layout,policy,packed;
};
__device__ inline float reduce32(float x, bool maximum=false) {
 #pragma unroll
 for(int i=1;i<32;i*=2) {
   float y=__shfl_down_sync(0xffffffff,x,i);
   x=maximum?fmaxf(x,y):x+y;
 }
 return __shfl_sync(0xffffffff,x,0);
}
// For long segments split the four accumulators of the ATen vectorized
// reduction between two warps. Reassemble in the original linear order.
template<int W> __device__ inline float fold(float *v,float *sm,bool maximum=false) {
 int t=threadIdx.x;
 if(W==2){
   sm[t]=v[0]; sm[t+64]=v[1];
   __syncthreads();
   int l=t&31;
   float a=sm[l],b=sm[l+64],c=sm[l+32],d=sm[l+96];
   v[0]=maximum?fmaxf(fmaxf(a,b),fmaxf(c,d)):((a+b)+c)+d;
   __syncthreads();
 }else{
   #pragma unroll
   for(int k=1;k<4;k++)v[0]=maximum?fmaxf(v[0],v[k]):v[0]+v[k];
 }
 return reduce32(v[0],maximum);
}
template<int D,int W> __device__ inline int col(int j,int lane,int warp){
 return D>128 ? lane*4+warp*(4/W)+j%(4/W)+(j/(4/W))*128 : lane+j*32;
}
template<int D,int W> __device__ inline int slot(int j){return D>128?j%(4/W):j;}
__device__ inline int quant(float x,float step,int L){
 return (int)fminf(2*L-1.f,fmaxf(0.f,floorf(x/(step>0?step:1.f))+L));
}
template<int D,int B,int W,int Policy> __global__ void segment(Args a){
 constexpr int N=D>128?((D+127)/128)*(4/W):D/32;
 constexpr int L=1<<(B-1);
 __shared__ float sm[W==2?128:1];
 int lane=threadIdx.x%32,warp=W==2?threadIdx.x/32:0;
 int row=(blockIdx.x*blockDim.x+threadIdx.x)/(W*32);
 if(row>=a.n)return;
 int src=a.layout==2?a.order[row]:row;
 int dst=a.layout==1?a.inv[row]:row;
 float values[N],v[4]={},sq[4]={};
 #pragma unroll
 for(int j=0;j<N;j++){
   int i=col<D,W>(j,lane,warp),k=slot<D,W>(j);
   float x=i<D?a.x[src*D+i]:0;
   values[j]=x;
   if(!isfinite(x))atomicOr(a.error,1);
   v[k]=fmaxf(v[k],fabsf(x));sq[k]+=x*x;
 }
 float maximum=fold<W>(v,sm,true);
 float rms=Policy>=2?sqrtf(fold<W>(sq,sm)*(1.f/D)):0;
 int rounds=Policy==1?41:(B==8?1:(Policy==0?13:(Policy==2?3:1)));
 float best=-1,scale=0,step=0;
 int win=99,coarse=0;
 #pragma unroll 1
 for(int z=0;z<rounds;z++){
   if(z==9)coarse=win;
   int p=Policy==1?z:(B==8?40:(Policy>=2?z:(z<9?5*z:coarse+(z<11?z-11:z-10))));
   if(p<0||p>40)continue;
   float delta=Policy>=2?((z==0?2.6f:(z==1?2.8f:3.f))*rms)/L:maximum*(a.rho[p]/L);
   float u[4]={},n[4]={};
   #pragma unroll
   for(int j=0;j<N;j++){
     int i=col<D,W>(j,lane,warp),k=slot<D,W>(j);
     float w=i<D?quant(values[j],delta,L)-(L-.5f):0;
     u[k]+=w*values[j]; n[k]+=w*w;
   }
   float dot=fold<W>(u,sm);
   float norm=fold<W>(n,sm);
   float score=(dot*dot)/norm;
   if(score>best || (score==best&&p<win)){
     best=score;win=p;step=delta;scale=dot/norm;
   }
 }
 float prod[4]={};
 int prev=0;
 #pragma unroll
 for(int j=0;j<N;j++){
   int i=col<D,W>(j,lane,warp);
   int code=quant(values[j],step,L);
   int pair=0;
   if(B==4 && D<=128)pair=__shfl_down_sync(0xffffffff,code,1);
   if(i<D){
     int off=dst*D+i;
     if(!a.packed) ((short*)a.codes)[off]=code;
     else if(B==8) ((unsigned char*)a.codes)[off]=code;
     else if(D<=128){
       if(!(i&1))((unsigned char*)a.codes)[off/2]=(code&15)|((pair&15)<<4);
     }else if(i&1)((unsigned char*)a.codes)[off/2]=(prev&15)|((code&15)<<4);
     if(a.term)prod[slot<D,W>(j)]+=a.cp[a.labels[src]*D+i]*(code-(L-.5f));
   }
   prev=code;
 }
 float cross=a.term?fold<W>(prod,sm)*scale:0;
 if(lane==0 && !warp){
   a.scale[dst]=scale;
   if(a.term)a.term[dst]=cross;
   if(a.winner)a.winner[dst]=win;
   if(!isfinite(scale)||!isfinite(cross)||win>40)atomicOr(a.error,2);
 }
}
template<int D> __global__ void head(Args a){
 int i=(blockIdx.x*blockDim.x+threadIdx.x)/32,l=threadIdx.x&31;
 if(i>=a.n)return;
 int s=a.layout==2?a.order[i]:i,d=a.layout==1?a.inv[i]:i;
 float v[4]={};
 #pragma unroll
 for(int j=0;j<(D>128?((D+127)/128)*4:D/32);j++){
   int k=col<D,1>(j,l,0);
   if(k<D){
     half h=__float2half_rn(a.x[s*D+k]);
     ((half*)a.codes)[d*D+k]=h;
     v[slot<D,1>(j)]+=a.cp[a.labels[s]*D+k]*__half2float(h);
   }
 }
 float dot=fold<1>(v,nullptr);
 if(!l)a.term[d]=dot;
}
__global__ void finish(int n,const I* order,const float* cr,const float* h,const float* m,const float* f,half* bh,half* bt,half* bd,int* error){
 int i=blockIdx.x*blockDim.x+threadIdx.x;
 if(i>=n)return;
 float v=cr[order?order[i]:i]-h[i];
 half a=__float2half_rn(v),b=__float2half_rn((v-m[i])-f[i]);
 bh[i]=a;bt[i]=b;bd[i]=__float2half_rn(__half2float(b)-__half2float(a));
 if(!isfinite(__half2float(a))||!isfinite(__half2float(b))||!isfinite(__half2float(bd[i])))atomicOr(error,4);
}
extern "C" int finalize(int n,I* order,float* cr,float* h,float* m,float* f,half* bh,half* bt,half* bd,int* error,cudaStream_t stream){
 finish<<<(n+255)/256,256,0,stream>>>(n,order,cr,h,m,f,bh,bt,bd,error);
 return cudaGetLastError();
}
template<class K> int resource(K fn,int bs,int *info){
 cudaFuncAttributes a{};
 cudaError_t e=cudaFuncGetAttributes(&a,fn);if(e)return e;
 int blocks=0;e=cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks,fn,bs,0);
 info[0]=a.numRegs;info[1]=a.localSizeBytes;info[2]=a.sharedSizeBytes;info[3]=blocks*bs;
 return e;
}
#define STRATEGY(D,B,W,S) if(a.policy==S){int bs=W==2?64:128; if(info)return resource(segment<D,B,W,S>,bs,info); segment<D,B,W,S><<<(a.n*32*W+bs-1)/bs,bs,0,st>>>(a);return cudaGetLastError();}
#define CASE(D,B,W) if(d==D && bits==B && w==W){STRATEGY(D,B,W,0) STRATEGY(D,B,W,1) if constexpr (B==4){STRATEGY(D,B,W,2) STRATEGY(D,B,W,3)}}
#define HEAD(D) if(d==D && bits==16){if(info)return resource(head<D>,128,info);head<D><<<(a.n+3)/4,128,0,st>>>(a);return cudaGetLastError();}
extern "C" int launch(Args *arg,int d,int bits,int w,cudaStream_t st,int* info){
 Args a=*arg;
 HEAD(64) HEAD(160) HEAD(192) HEAD(224)
 CASE(32,8,1) CASE(64,8,1) CASE(192,8,1) CASE(448,8,1) CASE(576,8,1)
 CASE(32,4,1) CASE(128,4,1) CASE(256,4,1) CASE(352,4,1) CASE(384,4,1) CASE(768,4,1)
 CASE(448,8,2) CASE(576,8,2) CASE(352,4,2) CASE(384,4,2) CASE(768,4,2)
 return -1;
}
