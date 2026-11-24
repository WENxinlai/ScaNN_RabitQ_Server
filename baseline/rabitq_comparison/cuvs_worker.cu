// Measurement adapter only: links the installed local archive, no algorithm edits.
#include "ivf_gpu.cuh"
#include <raft/core/device_resources.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <rmm/cuda_stream_pool.hpp>
#include <cuda_runtime.h>
#include <chrono>
#include <fstream>
#include <iostream>
#include <iomanip>
#include <vector>
#include <cmath>
#include <stdexcept>
#include <memory>
#include <algorithm>
using namespace cuvs::neighbors::ivf_rabitq::detail;
using Clock=std::chrono::steady_clock;
double seconds(Clock::time_point a) {return std::chrono::duration<double>(Clock::now()-a).count();}
double epoch() {return std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count();}
void check(cudaError_t e) {if(e!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));}
template<class T> std::vector<T> read(const std::string& path, size_t skip=0) {
  std::ifstream f(path,std::ios::binary|std::ios::ate);
  if(!f) throw std::runtime_error("Cannot open "+path);
  auto bytes=size_t(f.tellg());
  if(bytes<skip || (bytes-skip)%sizeof(T)) throw std::runtime_error("Invalid file "+path);
  std::vector<T> v((bytes-skip)/sizeof(T)); f.seekg(skip);
  f.read(reinterpret_cast<char*>(v.data()),bytes-skip);
  if(!f) throw std::runtime_error("Truncated file "+path); return v;
}
template<class T> void write(const std::string& path,const std::vector<T>& v) {
  std::ofstream f(path,std::ios::binary); f.write(reinterpret_cast<const char*>(v.data()),v.size()*sizeof(T));
  if(!f) throw std::runtime_error("Cannot write "+path);
}
template<class T> T* upload(const std::vector<T>& v) {
  T* p; check(cudaMalloc(&p,v.size()*sizeof(T)));
  check(cudaMemcpy(p,v.data(),v.size()*sizeof(T),cudaMemcpyHostToDevice)); return p;
}
template<class T> std::vector<T> copy(const T* p,size_t n) {
  std::vector<T> v(n); check(cudaMemcpy(v.data(),p,n*sizeof(T),cudaMemcpyDeviceToHost)); return v;
}
int main(int argc,char** argv) {
  try {
    if(argc!=7) throw std::runtime_error("Usage: worker base.fbin centers.f32 labels.u32 sample.u32 output_prefix fast");
    int32_t dims[2]; std::ifstream header(argv[1],std::ios::binary);
    header.read(reinterpret_cast<char*>(dims),sizeof(dims));
    if(!header || dims[0]<=0 || dims[1]<=0) throw std::runtime_error("Invalid base header");
    const size_t n=dims[0],d=dims[1];
    auto x=read<float>(argv[1],8), c=read<float>(argv[2]); auto labels=read<uint32_t>(argv[3]);
    auto samples=read<uint32_t>(argv[4]); std::string prefix=argv[5]; bool fast=std::stoi(argv[6])!=0;
    size_t k=c.size()/d, D=((d+63)/64)*64;
    if(x.size()!=n*d || c.size()!=k*d || labels.size()!=n || samples.empty()) throw std::runtime_error("Shape mismatch");
    for(auto id:labels) if(id>=k) throw std::runtime_error("Invalid assignment");
    for(auto id:samples) if(id>=n) throw std::runtime_error("Invalid audit ID");
    raft::device_resources handle;
    raft::resource::set_cuda_stream_pool(handle,std::make_shared<rmm::cuda_stream_pool>(1));
    check(cudaFree(nullptr));
    // Initialize QR/library handles outside formal measurement, retaining no index.
    {IVFGPU warm(handle,1,d,1,8); check(cudaDeviceSynchronize());}
    float* dx=upload(x); float* dc=upload(c); uint32_t* dl=upload(labels);
    check(cudaDeviceSynchronize());
    size_t free_before,total; check(cudaMemGetInfo(&free_before,&total));
    double start_epoch=epoch(); auto start=Clock::now();
    auto index=std::make_unique<IVFGPU>(handle,n,d,k,8);
    check(cudaDeviceSynchronize()); double init_s=seconds(start);
    auto core_start=Clock::now();
    index->construct_on_gpu(dx,dc,dl,fast);
    check(cudaDeviceSynchronize()); double core_s=seconds(core_start), total_s=seconds(start), end_epoch=epoch();
    size_t free_after; check(cudaMemGetInfo(&free_after,&total));
    cudaMemPool_t pool; check(cudaDeviceGetDefaultMemPool(&pool,0));
    uint64_t used_high=0,reserved_high=0;
    check(cudaMemPoolGetAttribute(pool,cudaMemPoolAttrUsedMemHigh,&used_high));
    check(cudaMemPoolGetAttribute(pool,cudaMemPoolAttrReservedMemHigh,&reserved_high));
    // Everything below is untimed output auditing. Full-copy buffers are host-only.
    auto pids=copy(index->get_ids_device(),n);
    std::vector<size_t> inverse(n,n),counts(k,0),offset(k+1,0);
    for(size_t pos=0;pos<n;++pos) {
      if(pids[pos]>=n || inverse[pids[pos]]!=n) throw std::runtime_error("Invalid PID permutation");
      inverse[pids[pos]]=pos; counts[labels[pids[pos]]]++;
    }
    for(size_t j=0;j<k;++j) offset[j+1]=offset[j]+counts[j];
    for(size_t pos=0;pos<n;++pos) {
      auto cid=labels[pids[pos]]; if(pos<offset[cid] || pos>=offset[cid+1]) throw std::runtime_error("Wrong cluster layout");
    }
    auto short_codes=copy(index->get_short_data_device(),n*(D/32));
    const size_t long_stride=D*7/8;
    auto long_codes=copy(index->get_long_code_device(),n*long_stride);
    auto factors=copy(reinterpret_cast<const float*>(index->get_ex_factor_device()),n*2);
    auto short_factors=copy(index->get_short_factors_batch_device(),n*3);
    for(float v:factors) if(!std::isfinite(v)) throw std::runtime_error("Nonfinite full-code factor");
    for(float v:short_factors) if(!std::isfinite(v)) throw std::runtime_error("Nonfinite short-code factor");
    std::vector<uint8_t> codes(samples.size()*D);
    std::vector<float> sampled_factors(samples.size()*2), padded(samples.size()*D,0);
    for(size_t i=0;i<samples.size();++i) {
      auto id=samples[i]; auto pos=inverse[id]; auto cid=labels[id]; auto local=pos-offset[cid];
      for(size_t j=0;j<d;++j) padded[i*D+j]=x[id*d+j];
      for(size_t j=0;j<D;++j) {
        // Fresh construct_on_gpu writes row-major words. Only load_transposed
        // changes saved indices to the alternative cluster-transposed layout.
        auto word=short_codes[pos*(D/32)+j/32];
        auto sign=(word>>(31-j%32))&1u;
        size_t bit=j*7, byte=bit/8, b=bit%8;
        unsigned v=unsigned(long_codes[pos*long_stride+byte])<<8;
        if(b+7>8) v|=long_codes[pos*long_stride+byte+1];
        codes[i*D+j]=uint8_t((sign<<7)|((v>>(16-b-7))&127));
      }
      sampled_factors[2*i]=factors[2*pos]; sampled_factors[2*i+1]=factors[2*pos+1];
    }
    write(prefix+".codes.u8",codes); write(prefix+".factors.f32",sampled_factors);
    {std::ofstream out(prefix+".rotation.f32",std::ios::binary); index->rotator().save(out);}
    auto* dp=upload(padded); float* dr; check(cudaMalloc(&dr,padded.size()*4));
    index->rotator().rotate(dp,dr,samples.size());
    write(prefix+".rotated.f32",copy(dr,padded.size()));
    check(cudaFree(dp));check(cudaFree(dr));
    std::ofstream out(prefix+".json"); out<<std::setprecision(17)
      <<"{\"status\":\"complete\",\"method\":\""<<(fast?"cuvs_fast":"cuvs_slow")
      <<"\",\"total_s\":"<<total_s<<",\"init_s\":"<<init_s<<",\"encode_layout_s\":"<<core_s
      <<",\"build_start_epoch\":"<<start_epoch<<",\"build_end_epoch\":"<<end_epoch
      <<",\"device_used_before\":"<<(total-free_before)<<",\"device_used_after\":"<<(total-free_after)
      <<",\"async_pool_used_high\":"<<used_high<<",\"async_pool_reserved_high\":"<<reserved_high
      <<",\"all_factors_finite\":true,\"id_mapping_valid\":true,\"n\":"<<n<<",\"d\":"<<d<<",\"D\":"<<D
      <<",\"k\":"<<k<<",\"sample_count\":"<<samples.size()<<"}\n";
    if(!out) throw std::runtime_error("Cannot save JSON");
    check(cudaFree(dx));check(cudaFree(dc));check(cudaFree(dl));
  } catch(const std::exception& e) {std::cerr<<e.what()<<'\n';return 1;}
}
