#include <cuvs/neighbors/ivf_rabitq.hpp>
#include "ivf_rabitq/gpu_index/ivf_gpu.cuh"
#include <raft/core/device_resources.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <rmm/cuda_stream_pool.hpp>
#include <cuda_runtime.h>
#include <memory>
#include <string>
namespace rb=cuvs::neighbors::ivf_rabitq;
namespace cuvs::neighbors::ivf_rabitq::detail {
extern thread_local float* fixed_centers_out;
extern thread_local uint32_t* fixed_labels_out;
extern thread_local double fixed_encode_seconds;
extern thread_local int* fixed_route_out;
}
struct State {raft::device_resources handle;std::unique_ptr<rb::index<int64_t>> idx;};
static thread_local std::string error;
__global__ void transpose_short(const uint32_t* src,uint32_t* dst,const rb::detail::IVFGPU::GPUClusterMeta* meta,int words){
  auto m=meta[blockIdx.x];for(size_t i=threadIdx.x;i<m.num*words;i+=blockDim.x)
    dst[m.start_index*words+(i%words)*m.num+i/words]=src[m.start_index*words+i];
}
__global__ void export_labels(const uint32_t* ids,const rb::detail::IVFGPU::GPUClusterMeta* meta,uint32_t* labels){
  auto m=meta[blockIdx.x];for(size_t i=threadIdx.x;i<m.num;i+=blockDim.x)labels[ids[m.start_index+i]]=blockIdx.x;
}
extern "C" const char* fx_error(){return error.c_str();}
extern "C" void* fx_build(const float* x,int64_t n,int d,int k,int fast,const float* c,const uint32_t* labels,float* cout,uint32_t* lout,void* stream){
  try{
    error.clear();auto s=std::make_unique<State>();
    raft::resource::set_cuda_stream(s->handle,rmm::cuda_stream_view((cudaStream_t)stream));
    raft::resource::set_cuda_stream_pool(s->handle,std::make_shared<rmm::cuda_stream_pool>(1));
    if(c){
      s->idx=std::make_unique<rb::index<int64_t>>(s->handle,n,d,k,8);
      s->idx->rabitq_index().construct_on_gpu(x,c,labels,fast);
    }else{
      rb::index_params p;p.n_lists=k;p.bits_per_dim=8;p.fast_quantize_flag=fast;
      rb::detail::fixed_centers_out=cout;rb::detail::fixed_labels_out=lout;
      s->idx=std::make_unique<rb::index<int64_t>>(rb::build(s->handle,p,raft::make_device_matrix_view<const float,int64_t>(x,n,d)));
      rb::detail::fixed_centers_out=nullptr;rb::detail::fixed_labels_out=nullptr;
    }
    auto& raw=s->idx->rabitq_index();auto st=(cudaStream_t)stream;
    uint32_t* tmp=nullptr;size_t bytes=n*raw.quantizer().short_code_length()*4;
    RAFT_CUDA_TRY(cudaMallocAsync(&tmp,bytes,st));
    transpose_short<<<k,256,0,st>>>(raw.get_short_data_device(),tmp,raw.get_cluster_meta().data_handle(),raw.quantizer().short_code_length());
    RAFT_CUDA_TRY(cudaPeekAtLastError());
    RAFT_CUDA_TRY(cudaMemcpyAsync(raw.get_short_data_device(),tmp,bytes,cudaMemcpyDeviceToDevice,st));
    RAFT_CUDA_TRY(cudaFreeAsync(tmp,st));return s.release();
  }catch(const std::exception& e){rb::detail::fixed_centers_out=nullptr;rb::detail::fixed_labels_out=nullptr;error=e.what();return nullptr;}
}
extern "C" double fx_encode_seconds(){return rb::detail::fixed_encode_seconds;}
extern "C" int fx_search(void* state,const float* q,int64_t nq,int d,int probes,int64_t* ids,float* dist,int* route){
  try{auto& s=*static_cast<State*>(state);rb::search_params p;p.n_probes=probes;p.mode=rb::search_mode::LUT16;
    rb::detail::fixed_route_out=route;
    rb::search(s.handle,p,*s.idx,raft::make_device_matrix_view<const float,int64_t>(q,nq,d),raft::make_device_matrix_view<int64_t,int64_t>(ids,nq,10),raft::make_device_matrix_view<float,int64_t>(dist,nq,10));
    rb::detail::fixed_route_out=nullptr;return 0;
  }catch(const std::exception& e){rb::detail::fixed_route_out=nullptr;error=e.what();return -1;}
}
extern "C" int fx_labels(void* state,uint32_t* labels){
  try{auto& s=*static_cast<State*>(state);auto& r=s.idx->rabitq_index();
    export_labels<<<r.get_num_centroids(),256,0,raft::resource::get_cuda_stream(s.handle)>>>(r.get_ids_device(),r.get_cluster_meta().data_handle(),labels);
    RAFT_CUDA_TRY(cudaPeekAtLastError());return 0;
  }catch(const std::exception& e){error=e.what();return -1;}
}
extern "C" int fx_inventory(void* state,uint64_t* out){
  try{static_cast<State*>(state)->idx->rabitq_index().fixed_inventory(out);return 0;}
  catch(const std::exception& e){error=e.what();return -1;}
}
extern "C" void fx_free(void* state){delete static_cast<State*>(state);}
