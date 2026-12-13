// Public cuVS operations matching native IVF-RaBitQ's default fit/predict path.
// No cuVS source or algorithm modifications.
#include <cuvs/cluster/kmeans.hpp>
#include <raft/core/device_resources.hpp>
#include <raft/core/device_mdarray.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/matrix/sample_rows.cuh>
#include <rmm/cuda_stream_pool.hpp>
#include <string>
#include <memory>
static thread_local std::string error;
extern "C" const char* partition_error(){return error.c_str();}
extern "C" int partition_fit(const float* x,int64_t n,int64_t d,int64_t k,float* c,uint32_t* l,void* stream){
 try {
  raft::device_resources h;
  raft::resource::set_cuda_stream(h,rmm::cuda_stream_view((cudaStream_t)stream));
  raft::resource::set_cuda_stream_pool(h,std::make_shared<rmm::cuda_stream_pool>(1));
  auto data=raft::make_device_matrix_view<const float,int64_t>(x,n,d);
  auto train=raft::make_device_matrix<float,int64_t>(h,std::min(n,256*k),d);
  raft::random::RngState rng{137};
  raft::matrix::sample_rows<float,int64_t>(h,rng,data,train.view());
  cuvs::cluster::kmeans::balanced_params params;
  params.n_iters=20;params.metric=cuvs::distance::DistanceType::L2Expanded;
  cuvs::cluster::kmeans::fit(h,params,raft::make_const_mdspan(train.view()),raft::make_device_matrix_view<float,int64_t>(c,k,d));
  cuvs::cluster::kmeans::predict(h,params,data,raft::make_device_matrix_view<const float,int64_t>(c,k,d),raft::make_device_vector_view<uint32_t,int64_t>(l,n));
  raft::resource::sync_stream(h);return 0;
 } catch(const std::exception& e){error=e.what();return -1;}
}
