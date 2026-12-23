// Isolated ABI adapter; includes frozen unmodified native bridge and core.
#include "/home/lwx/baseline/stpq/fixed_cuvs_partition/bridge.cu"
extern "C" void* p6_prepare(const float* x,int64_t n,int d,int k,const uint32_t* labels,void* stream){
 try{
  auto s=std::make_unique<State>();
  raft::resource::set_cuda_stream(s->handle,rmm::cuda_stream_view((cudaStream_t)stream));
  raft::resource::set_cuda_stream_pool(s->handle,std::make_shared<rmm::cuda_stream_pool>(1));
  s->idx=std::make_unique<rb::index<int64_t>>(s->handle,n,d,k,8);
  s->idx->rabitq_index().prepare_quantization_on_gpu(labels,false);
  return s.release();
 }catch(const std::exception& e){error=e.what();return nullptr;}
}
extern "C" int p6_encode(void* state,const float* x,const float* c){
 try{static_cast<State*>(state)->idx->rabitq_index().quantize_on_gpu_only(x,c);return 0;}
 catch(const std::exception& e){error=e.what();return -1;}
}
extern "C" int p6_finish(void* state,int64_t n,int k,void* stream){
 try{
  auto& s=*static_cast<State*>(state);auto& raw=s.idx->rabitq_index();auto st=(cudaStream_t)stream;
  uint64_t inv[26]={0};raw.fixed_inventory(inv);
  RAFT_CUDA_TRY(cudaMemcpyAsync((void*)inv[12],(void*)inv[16],inv[13],cudaMemcpyDeviceToDevice,st));
  uint32_t* tmp=nullptr;size_t bytes=n*raw.quantizer().short_code_length()*4;
  RAFT_CUDA_TRY(cudaMallocAsync(&tmp,bytes,st));
  transpose_short<<<k,256,0,st>>>(raw.get_short_data_device(),tmp,raw.get_cluster_meta().data_handle(),raw.quantizer().short_code_length());
  RAFT_CUDA_TRY(cudaMemcpyAsync(raw.get_short_data_device(),tmp,bytes,cudaMemcpyDeviceToDevice,st));
  RAFT_CUDA_TRY(cudaFreeAsync(tmp,st));raft::resource::sync_stream(s.handle);return 0;
 }catch(const std::exception& e){error=e.what();return -1;}
}
