#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_fp16.h>
__global__ void decode_kernel(const unsigned char* a,const unsigned char* b,const float* sa,const float* sb,half* out,int n,int d,int d0,int b0,int b1,int s0,int s1){
 long long i=(long long)blockIdx.x*blockDim.x+threadIdx.x;if(i>=(long long)n*d)return;int row=i/d,j=i%d;bool first=j<d0;int col=first?j:j-d0,bits=first?b0:b1,stride=first?s0:s1;const unsigned char* p=(first?a:b)+(long long)row*stride;int bit=col*bits,byte=bit/8;unsigned v=p[byte];if(byte+1<stride)v|=(unsigned)p[byte+1]<<8;if(byte+2<stride)v|=(unsigned)p[byte+2]<<16;unsigned u=(v>>(bit%8))&((1u<<bits)-1);float scale=first?sa[row]:sb[row];out[i]=__float2half_rn((float(u)-float((1<<bits)-1)*.5f)*scale);
}
torch::Tensor decode(torch::Tensor a,torch::Tensor b,torch::Tensor sa,torch::Tensor sb,int64_t d0,int64_t d,int64_t b0,int64_t b1){
 c10::cuda::CUDAGuard guard(a.device());auto out=torch::empty({a.size(0),d},sa.options().dtype(torch::kFloat16));long long count=a.size(0)*d;
 decode_kernel<<<(count+255)/256,256,0,c10::cuda::getCurrentCUDAStream()>>>(a.data_ptr<unsigned char>(),b.data_ptr<unsigned char>(),sa.data_ptr<float>(),sb.data_ptr<float>(),(half*)out.data_ptr(),a.size(0),d,d0,b0,b1,a.size(1),b.size(1));C10_CUDA_KERNEL_LAUNCH_CHECK();return out;
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m){m.def("decode",&decode);}
