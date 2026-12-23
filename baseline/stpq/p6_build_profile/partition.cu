// SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION.
// SPDX-License-Identifier: Apache-2.0
// Preparation-only diagnostic. Same sampling/fit/predict calls and defaults as
// the frozen cuVS IVF-RaBitQ builder, stopping before all quantization.
#include <cuvs/cluster/kmeans.hpp>
#include <cuvs/neighbors/ivf_rabitq.hpp>
#include <raft/core/device_resources.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resource/device_memory_resource.hpp>
#include <raft/matrix/sample_rows.cuh>
#include <rmm/cuda_stream_pool.hpp>
#include <rmm/device_uvector.hpp>
#include <algorithm>
#include <memory>
#include <string>
static thread_local std::string message;
extern "C" const char* p6_partition_error(){return message.c_str();}
extern "C" int p6_partition(const float* x,int64_t n,int d,int k,float* cout,uint32_t* lout,void* raw_stream,double* times){
 try {
  raft::device_resources handle;
  auto stream=rmm::cuda_stream_view((cudaStream_t)raw_stream);
  raft::resource::set_cuda_stream(handle,stream);
  raft::resource::set_cuda_stream_pool(handle,std::make_shared<rmm::cuda_stream_pool>(1));
  cuvs::neighbors::ivf_rabitq::index_params params;params.n_lists=k;
  auto memory=raft::resource::get_workspace_resource_ref(handle);
  auto big=raft::resource::get_large_workspace_resource_ref(handle);
  if(sizeof(float)*size_t(n)*d*4<raft::resource::get_workspace_free_bytes(handle))big=memory;
  rmm::device_uvector<float> centers(size_t(k)*d,stream,memory);
  rmm::device_uvector<uint32_t> labels(n,stream,big);
  auto dataset=raft::make_device_matrix_view<const float,int64_t>(x,n,d);
  {
   raft::random::RngState rng{137};
   auto nt=std::min(size_t(n),size_t(params.max_train_points_per_cluster)*k);
   auto train=raft::make_device_mdarray<float>(handle,big,raft::make_extents<int64_t>(nt,d));
   raft::matrix::sample_rows<float,int64_t>(handle,rng,dataset,train.view());
   auto cv=raft::make_device_matrix_view<float,int64_t>(centers.data(),k,d);
   auto cc=raft::make_device_matrix_view<const float,int64_t>(centers.data(),k,d);
   auto lv=raft::make_device_vector_view<uint32_t,int64_t>(labels.data(),n);
   cuvs::cluster::kmeans::balanced_params kp;
   kp.n_iters=params.kmeans_n_iters;kp.metric=cuvs::distance::DistanceType::L2Expanded;
   cudaEvent_t e0,e1,e2; if(times){cudaEventCreate(&e0);cudaEventCreate(&e1);cudaEventCreate(&e2);cudaEventRecord(e0,stream);}
  cuvs::cluster::kmeans::fit(handle,kp,raft::make_const_mdspan(train.view()),cv);
  if(times)cudaEventRecord(e1,stream);
   cuvs::cluster::kmeans::predict(handle,kp,dataset,cc,lv);
  if(times){cudaEventRecord(e2,stream);cudaEventSynchronize(e2);float a,b;cudaEventElapsedTime(&a,e0,e1);cudaEventElapsedTime(&b,e1,e2);times[0]=a/1000.;times[1]=b/1000.;cudaEventDestroy(e0);cudaEventDestroy(e1);cudaEventDestroy(e2);}
  }
  raft::copy(cout,centers.data(),size_t(k)*d,stream);
  raft::copy(lout,labels.data(),n,stream);
  raft::resource::sync_stream(handle);
  return 0;
 }catch(const std::exception& e){message=e.what();return -1;}
}
