// C ABI: borrow CUDA pointers, export into caller-owned buffers. No torch ABI.
#include "ivf_gpu.cuh"
#include <raft/core/device_resources.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <rmm/cuda_stream_pool.hpp>
#include <cuda_runtime.h>
#include <memory>
#include <string>
#include <stdexcept>
using namespace cuvs::neighbors::ivf_rabitq::detail;
static thread_local std::string error;
static void check(cudaError_t e) { if(e!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(e)); }

__global__ void unpack(const uint32_t* s,const uint8_t* l,const float* f,const uint32_t* ids,
                       uint8_t* out,float* factors,size_t n,int D) {
  size_t pos=blockIdx.x; if(pos>=n)return;
  size_t id=ids[pos],stride=size_t(D)*7/8;
  for(int j=threadIdx.x;j<D;j+=blockDim.x) {
    unsigned sign=(s[pos*(D/32)+j/32]>>(31-j%32))&1u;
    size_t bit=j*7,byte=bit/8,b=bit%8;
    unsigned v=unsigned(l[pos*stride+byte])<<8;
    if(b+7>8)v|=l[pos*stride+byte+1];
    out[id*D+j]=uint8_t((sign<<7)|((v>>(16-b-7))&127));
  }
  if(threadIdx.x<2)factors[id*2+threadIdx.x]=f[pos*2+threadIdx.x];
}
extern "C" const char* bridge_error(){return error.c_str();}
extern "C" int encode(const float* x,const float* c,const uint32_t* labels,
                       int n,int d,int k,int fast,uint8_t* codes,float* factors,
                       const float* identity,float* rotation,float* rotated_x) {
  try {
    error.clear();check(cudaDeviceSynchronize());
    raft::device_resources handle;
    raft::resource::set_cuda_stream_pool(handle,std::make_shared<rmm::cuda_stream_pool>(1));
    IVFGPU index(handle,n,d,k,8);
    index.construct_on_gpu(x,c,labels,fast!=0);
    check(cudaDeviceSynchronize());
    int D=((d+63)/64)*64;
    unpack<<<n,256>>>(index.get_short_data_device(),index.get_long_code_device(),
      reinterpret_cast<const float*>(index.get_ex_factor_device()),index.get_ids_device(),codes,factors,n,D);
    check(cudaGetLastError());check(cudaDeviceSynchronize());
    // The public rotator has no matrix pointer getter. I @ P exposes its exact
    // convention entirely on device; this adapter cost belongs to preparation.
    index.rotator().rotate(identity,rotation,D);
    // Small correctness inputs are already padded and may request native rotation.
    if(rotated_x) index.rotator().rotate(x,rotated_x,n);
    check(cudaDeviceSynchronize());return 0;
  }catch(const std::exception& e){error=e.what();return 1;}
}
