#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <climits>

// FP32 SIMT, no tensor-core conversion. Output tile64x64, depth tile8,
// 256 threads, each thread owns a 4x4 output fragment.
// FUSED=false isolates exactly the same dot-product accumulation from epilogue.
template<bool FUSED>
__global__ void gemm_loss(const float* x,const float* c,const float* xn,
 const float* cn,const float* eta,const int64_t* columns,float* output,
 int n,int w,int d,int out_stride) {
 __shared__ float a[8][65],b[8][65];
 int tid=threadIdx.x,tx=tid%16,ty=tid/16;
 int row0=blockIdx.y*64,col0=blockIdx.x*64;
 float acc[4][4]={};
 for(int base=0;base<d;base+=8){
  #pragma unroll
  for(int pass=0;pass<2;++pass){
   int idx=tid+pass*256,r=idx/8,dim=idx%8;
   a[dim][r]=(row0+r<n&&base+dim<d)?x[(int64_t)(row0+r)*d+base+dim]:0.f;
   b[dim][r]=(col0+r<w&&base+dim<d)?c[(int64_t)(col0+r)*d+base+dim]:0.f;
  }
  __syncthreads();
  #pragma unroll
  for(int z=0;z<8;++z){
   float av[4],bv[4];
   #pragma unroll
   for(int i=0;i<4;++i){av[i]=a[z][ty+i*16];bv[i]=b[z][tx+i*16];}
   #pragma unroll
   for(int i=0;i<4;++i){
    #pragma unroll
    for(int j=0;j<4;++j)acc[i][j]=__fmaf_rn(av[i],bv[j],acc[i][j]);
   }
  }
  __syncthreads();
 }
 #pragma unroll
 for(int i=0;i<4;++i){
  int row=row0+ty+i*16;
  #pragma unroll
  for(int j=0;j<4;++j){
   int col=col0+tx+j*16;
   if(row<n&&col<w){
    float v=acc[i][j];
    if(FUSED){
     float s=xn[row];
     float r=__fsub_rn(__fadd_rn(s,cn[col]),__fmul_rn(2.f,v));
     float diff=__fsub_rn(s,v);
     float p=__fdiv_rn(__fmul_rn(diff,diff),fmaxf(s,1.e-8f));
     v=__fadd_rn(__fmul_rn(eta[row],p),__fsub_rn(r,p));
     output[(int64_t)row*out_stride+columns[col]]=v;
    }else output[(int64_t)row*out_stride+col]=v;
   }
  }
 }
}
void run(torch::Tensor x,torch::Tensor c,torch::Tensor xn,torch::Tensor cn,
 torch::Tensor eta,torch::Tensor columns,torch::Tensor output,bool fused){
 TORCH_CHECK(x.is_cuda()&&x.dim()==2&&c.dim()==2&&output.dim()==2);
 for(const auto& a:{x,c,xn,cn,eta,output})
  TORCH_CHECK(a.device()==x.device()&&a.scalar_type()==torch::kFloat32&&a.is_contiguous());
 TORCH_CHECK(columns.device()==x.device()&&columns.scalar_type()==torch::kInt64&&columns.is_contiguous());
 auto n=x.size(0),d=x.size(1),w=c.size(0),stride=output.size(1);
 TORCH_CHECK(n<=INT_MAX&&w<=INT_MAX&&d>0&&d<=INT_MAX&&stride<=INT_MAX);
 TORCH_CHECK(c.size(1)==d&&output.size(0)==n&&xn.numel()==n&&eta.numel()==n&&cn.numel()==w&&columns.numel()==w);
 TORCH_CHECK(fused?stride>=w:stride==w);
 c10::cuda::CUDAGuard guard(x.device());if(!n||!w)return;
 auto stream=at::cuda::getCurrentCUDAStream();dim3 grid((w+63)/64,(n+63)/64);
 TORCH_CHECK(grid.y<=65535);
 if(fused)gemm_loss<true><<<grid,256,0,stream>>>(x.data_ptr<float>(),c.data_ptr<float>(),xn.data_ptr<float>(),cn.data_ptr<float>(),eta.data_ptr<float>(),columns.data_ptr<int64_t>(),output.data_ptr<float>(),n,w,d,stride);
 else gemm_loss<false><<<grid,256,0,stream>>>(x.data_ptr<float>(),c.data_ptr<float>(),xn.data_ptr<float>(),cn.data_ptr<float>(),eta.data_ptr<float>(),columns.data_ptr<int64_t>(),output.data_ptr<float>(),n,w,d,stride);
 C10_CUDA_KERNEL_LAUNCH_CHECK();
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m){m.def("run",&run);}
