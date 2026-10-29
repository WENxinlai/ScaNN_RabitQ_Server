// Correctness-only bridge to the pinned official Hitcher implementation.
#include <faiss/IndexFlat.h>
#include <faiss/IndexIVFFlat.h>
#include <faiss/index_io.h>
#include <faiss/hitcher/storage.h>
#include <faiss/hitcher/scheduler.h>
#include <faiss/hitcher/reducer.h>
#include <faiss/gpu/hitcher/gpu_worker.cuh>
#include <faiss/utils/Heap.h>
#include <fstream>
#include <chrono>
#include <numeric>
#include <stdexcept>
#include <thread>
#include <iomanip>

using faiss::idx_t;
using namespace faiss::hitcher;
void require(bool ok,const char* msg){if(!ok)throw std::runtime_error(msg);}
template<class T>void binary(std::string name,const std::vector<T>& v){
 std::ofstream f(name,std::ios::binary);require(bool(f),"Output open failed");
 f.write(reinterpret_cast<const char*>(v.data()),v.size()*sizeof(T));require(bool(f),"Output write failed");
}
int main(int argc,char** argv){try{
 omp_set_num_threads(8);
 if(argc==5 && std::string(argv[1])=="prepare"){
  std::ifstream f(argv[2],std::ios::binary);int32_t shape[2];f.read((char*)shape,8);
  require(bool(f)&&shape[0]>0&&shape[1]>0,"Bad fbin header");int n=shape[0],d=shape[1],nlist=std::stoi(argv[4]);
  std::vector<float>x(size_t(n)*d);f.read((char*)x.data(),x.size()*4);require(bool(f),"Truncated fbin");
  faiss::IndexFlatL2 coarse(d);faiss::IndexIVFFlat index(&coarse,d,nlist,faiss::METRIC_L2);
  index.cp.seed=100;index.cp.niter=20;index.train(n,x.data());
  std::string prefix=argv[3];faiss::write_index(&index,(prefix+".index").c_str());
  std::vector<idx_t>labels(n);coarse.assign(n,x.data(),labels.data());
  std::vector<std::vector<idx_t>> lists(nlist);
  for(int i=0;i<n;++i)lists.at(labels[i]).push_back(i);
  std::vector<idx_t> packed;packed.push_back(n);std::vector<float> vec;
  for(auto& l:lists){packed.push_back(l.size());for(auto id:l){packed.push_back(id);vec.insert(vec.end(),x.begin()+id*d,x.begin()+(id+1)*d);}}
  binary(prefix+".id",packed);binary(prefix+".vec",vec);return 0;
 }
 require(argc==5 && std::string(argv[1])=="check","Usage: prepare BASE PREFIX NLIST | check CONFIG OUTPUT_PREFIX REPEATS");
 Configure cfg(argv[2]);require(cfg.num_gpu==1&&cfg.dtype=="float32"&&cfg.kernel_mode=="cc","Only single GPU FP32 CC audited");
 const int repeats=std::stoi(argv[4]);auto storage=std::make_shared<Storage>(cfg);
 require(storage->index->metric_type==faiss::METRIC_L2,"This test uses normalized L2 (cosine ranking)");
 require(cfg.num_queries==storage->nq&&cfg.nprobe>0&&cfg.nprobe<=storage->index->nlist,"Invalid query/nprobe config");
 std::vector<WorkerPtr> gpus;
 gpus.push_back(std::make_shared<GPUWorker>(storage,cfg.topk,0,cfg.batch_size,cfg.max_bottom_batch_size,cfg.max_pack_num,0.01,cfg.kernel_mode,cfg.max_transfering_batch_size));
 gpus[0]->launchWorker();
 auto cpu=std::make_shared<CPUWorker>(storage,cfg.topk,cfg.num_cpu_threads,cfg.cpu_offload,gpus);
 Reducer reducer(storage,cfg.topk,2,false);Scheduler scheduler(storage,cpu,gpus,false);
 for(int rep=0;rep<repeats;++rep){
  for(auto* q:storage->queries){
   q->tasks.clear();q->cids.clear();q->remain_cluster=0;
   faiss::maxheap_heapify(cfg.topk,q->distances.data(),q->result_indices.data());
  }
  storage->num_finished_queries=0;
  for(int i=0;i<storage->nq;++i)storage->addQuery(i);
  auto deadline=std::chrono::steady_clock::now()+std::chrono::seconds(120);
  while(storage->num_finished_queries.load()<storage->nq){
   if(std::chrono::steady_clock::now()>deadline){std::cerr<<"TIMEOUT "<<storage->num_finished_queries<<std::endl;std::_Exit(3);}
   std::this_thread::yield();
  }
  require(cudaDeviceSynchronize()==cudaSuccess,"CUDA failure");
  std::vector<idx_t> ids;std::vector<float> scores;std::vector<idx_t> probes;
  for(auto* q:storage->queries){
   std::vector<int> order(cfg.topk);std::iota(order.begin(),order.end(),0);
   std::sort(order.begin(),order.end(),[&](int a,int b){return q->distances[a]!=q->distances[b]?q->distances[a]<q->distances[b]:q->result_indices[a]<q->result_indices[b];});
   for(int i:order){ids.push_back(q->result_indices[i]);scores.push_back(q->distances[i]);}
   require(q->cids.size()==size_t(cfg.nprobe),"Incomplete routing");probes.insert(probes.end(),q->cids.begin(),q->cids.end());
  }
  std::string prefix=std::string(argv[3])+"_"+std::to_string(rep);
  binary(prefix+".ids",ids);binary(prefix+".scores",scores);binary(prefix+".probes",probes);
  std::cout<<"CHECK_OUTPUT rep="<<rep<<" rows="<<storage->nq<<std::endl;
 }
 return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<std::endl;return 2;}}
