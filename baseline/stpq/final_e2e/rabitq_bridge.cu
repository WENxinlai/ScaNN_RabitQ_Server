// C ABI over the existing local cuVS archive; no upstream source edits.
#include <cuvs/neighbors/ivf_rabitq.hpp>
#include "/home/lwx/cuvs_rabitq/cpp/src/neighbors/ivf_rabitq/gpu_index/ivf_gpu.cuh"
#include <raft/core/device_resources.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <rmm/cuda_stream_pool.hpp>
#include <cuda_runtime.h>
#include <memory>
#include <string>
using namespace cuvs::neighbors;
struct State {
  raft::device_resources handle;
  std::unique_ptr<ivf_rabitq::index<int64_t>> idx;
};
static thread_local std::string error;
// Match IVFGPU::load_transposed, without serialization or host roundtrip.
__global__ void transpose_short(const uint32_t* src,uint32_t* dst,
    const ivf_rabitq::detail::IVFGPU::GPUClusterMeta* metas,int words){
  auto m=metas[blockIdx.x];
  for(size_t i=threadIdx.x;i<m.num*words;i+=blockDim.x){
    size_t v=i/words,w=i%words;
    dst[m.start_index*words+w*m.num+v]=src[m.start_index*words+i];
  }
}
extern "C" const char* rb_error(){return error.c_str();}
extern "C" void* rb_build(const float* x,int64_t n,int64_t d,int k,int fast,void* stream){
  try {
    auto s=std::make_unique<State>();
    raft::resource::set_cuda_stream(s->handle,rmm::cuda_stream_view((cudaStream_t)stream));
    raft::resource::set_cuda_stream_pool(s->handle,std::make_shared<rmm::cuda_stream_pool>(1));
    ivf_rabitq::index_params p;p.n_lists=k;p.kmeans_n_iters=20;p.bits_per_dim=8;
    p.max_train_points_per_cluster=256;p.fast_quantize_flag=fast;
    s->idx=std::make_unique<ivf_rabitq::index<int64_t>>(ivf_rabitq::build(s->handle,p,raft::make_device_matrix_view<const float,int64_t>(x,n,d)));
    if(s->idx->size()!=n || s->idx->dim()!=d)throw std::runtime_error("index size/dim mismatch");
    auto& raw=s->idx->rabitq_index();
    uint32_t* tmp=nullptr;auto st=(cudaStream_t)stream;
    size_t bytes=raw.get_num_vectors()*raw.quantizer().short_code_length()*sizeof(uint32_t);
    RAFT_CUDA_TRY(cudaMallocAsync(&tmp,bytes,st));
    transpose_short<<<k,256,0,st>>>(raw.get_short_data_device(),tmp,
      raw.get_cluster_meta().data_handle(),raw.quantizer().short_code_length());
    RAFT_CUDA_TRY(cudaPeekAtLastError());
    RAFT_CUDA_TRY(cudaMemcpyAsync(raw.get_short_data_device(),tmp,bytes,cudaMemcpyDeviceToDevice,st));
    RAFT_CUDA_TRY(cudaFreeAsync(tmp,st));
    return s.release();
  }catch(const std::exception& e){error=e.what();return nullptr;}
}
extern "C" int rb_search(void* state,const float* q,int64_t nq,int64_t d,int probes,int64_t* ids,float* dist){
  try{
    auto& s=*static_cast<State*>(state);ivf_rabitq::search_params p;p.n_probes=probes;p.mode=ivf_rabitq::search_mode::LUT16;
    ivf_rabitq::search(s.handle,p,*s.idx,raft::make_device_matrix_view<const float,int64_t>(q,nq,d),raft::make_device_matrix_view<int64_t,int64_t>(ids,nq,10),raft::make_device_matrix_view<float,int64_t>(dist,nq,10));
    return 0;
  }catch(const std::exception& e){error=e.what();return -1;}
}
extern "C" void rb_free(void* state){delete static_cast<State*>(state);}
