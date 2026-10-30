// Host-to-host measurement bridge; official scan/scheduling are in the pinned library.
#include <faiss/IndexFlat.h>
#include <faiss/IndexIVFFlat.h>
#include <faiss/index_io.h>
#include <faiss/hitcher/storage.h>
#include <faiss/hitcher/scheduler.h>
#include <faiss/hitcher/reducer.h>
#include <faiss/gpu/hitcher/gpu_worker.cuh>
#include <faiss/utils/Heap.h>
#include <chrono>
#include <fstream>
#include <numeric>
#include <stdexcept>
#include <thread>
#include <iomanip>
using faiss::idx_t;
using namespace faiss::hitcher;
using Clock=std::chrono::steady_clock;
#ifndef HITCHER_FORMAL_REPEATS
#define HITCHER_FORMAL_REPEATS 5
#endif
#ifndef HITCHER_SAVE_WARMUP_OUTPUTS
#define HITCHER_SAVE_WARMUP_OUTPUTS 1
#endif
double seconds(Clock::time_point t){return std::chrono::duration<double>(Clock::now()-t).count();}
void require(bool v,const char* m){if(!v)throw std::runtime_error(m);}
template<class T>void save(const std::string& p,const std::vector<T>& v){std::ofstream f(p,std::ios::binary);require(bool(f),"Cannot open output");f.write((const char*)v.data(),v.size()*sizeof(T));require(bool(f),"Cannot write output");}
std::vector<float> readfbin(const std::string& p,int& n,int& d){std::ifstream f(p,std::ios::binary);int32_t s[2];f.read((char*)s,8);require(bool(f)&&s[0]>0&&s[1]>0,"Bad fbin");n=s[0];d=s[1];std::vector<float>x(size_t(n)*d);f.read((char*)x.data(),x.size()*4);require(bool(f),"Truncated fbin");return x;}
int main(int argc,char**argv){try{
 if(argc==7&&std::string(argv[1])=="prepare"){
  omp_set_num_threads(std::stoi(argv[6]));int n,d;auto x=readfbin(argv[2],n,d);int nlist=std::stoi(argv[4]);
  std::ifstream f(argv[5],std::ios::binary|std::ios::ate);require(bool(f),"Training IDs missing");size_t ns=size_t(f.tellg())/8;f.seekg(0);std::vector<idx_t>sample(ns);f.read((char*)sample.data(),ns*8);require(bool(f)&&ns>=size_t(nlist),"Bad training sample");
  auto total=Clock::now();std::vector<float>train(ns*d);
  for(size_t i=0;i<ns;++i){require(sample[i]>=0&&sample[i]<n,"Bad sample ID");std::copy_n(x.data()+sample[i]*d,d,train.data()+i*d);}
  faiss::IndexFlatL2 coarse(d);faiss::IndexIVFFlat index(&coarse,d,nlist,faiss::METRIC_L2);index.cp.seed=100;index.cp.niter=20;
  auto t=Clock::now();index.train(ns,train.data());double train_s=seconds(t);t=Clock::now();
  std::vector<idx_t>labels(n);coarse.assign(n,x.data(),labels.data());double assign_s=seconds(t);t=Clock::now();
  std::vector<std::vector<idx_t>>lists(nlist);for(int i=0;i<n;++i)lists.at(labels[i]).push_back(i);
  std::vector<idx_t>packed;packed.reserve(n+nlist+1);packed.push_back(n);std::vector<float>vec;vec.reserve(x.size());
  for(auto&l:lists){packed.push_back(l.size());for(auto id:l){packed.push_back(id);vec.insert(vec.end(),x.begin()+id*d,x.begin()+(id+1)*d);}}
  double layout_s=seconds(t);t=Clock::now();std::string prefix=argv[3];faiss::write_index(&index,(prefix+".index").c_str());save(prefix+".id",packed);save(prefix+".vec",vec);
  double write_s=seconds(t),total_s=seconds(total);std::ofstream out(prefix+".build.json");
  out<<std::setprecision(17)<<"{\"n\":"<<n<<",\"dim\":"<<d<<",\"nlist\":"<<nlist<<",\"train_rows\":"<<ns<<",\"seed\":100,\"iterations\":20,\"train_s\":"<<train_s<<",\"assignment_s\":"<<assign_s<<",\"layout_s\":"<<layout_s<<",\"serialization_s\":"<<write_s<<",\"total_prepare_s\":"<<total_s<<"}\n";return 0;
 }
 require(argc==4&&std::string(argv[1])=="query","Usage: prepare BASE PREFIX NLIST TRAIN_IDS THREADS | query CONFIG OUTPUT_PREFIX");
 Configure cfg(argv[2]);omp_set_num_threads(1);require(cfg.num_gpu==1&&cfg.dtype=="float32"&&cfg.kernel_mode=="cc"&&cfg.topk==10,"Unsupported query mode");
 auto load_start=Clock::now();auto storage=std::make_shared<Storage>(cfg);require(storage->index->metric_type==faiss::METRIC_L2&&storage->nq==cfg.num_queries,"Bad metric/query count");
 std::vector<WorkerPtr>gpus;gpus.push_back(std::make_shared<GPUWorker>(storage,10,0,cfg.batch_size,cfg.max_bottom_batch_size,cfg.max_pack_num,0.01,cfg.kernel_mode,cfg.max_transfering_batch_size));gpus[0]->launchWorker();
 auto cpu=std::make_shared<CPUWorker>(storage,10,cfg.num_cpu_threads,cfg.cpu_offload,gpus);Reducer reducer(storage,10,2,false);Scheduler scheduler(storage,cpu,gpus,false);
 require(cudaDeviceSynchronize()==cudaSuccess,"CUDA initialization failed");double load_s=seconds(load_start);
 std::string prefix=argv[3];std::ofstream log(prefix+".timings.jsonl");require(bool(log),"Cannot open timings");log<<std::setprecision(17)<<"{\"kind\":\"load\",\"seconds\":"<<load_s<<",\"split_clusters\":"<<storage->cluster_sizes.size()<<"}\n";log.flush();
 for(int rep=-2;rep<HITCHER_FORMAL_REPEATS;++rep){
  require(cudaDeviceSynchronize()==cudaSuccess,"CUDA pre-sync failed");auto start=Clock::now();
  for(auto*q:storage->queries){q->tasks.clear();q->cids.clear();q->remain_cluster=0;faiss::maxheap_heapify(10,q->distances.data(),q->result_indices.data());}
  storage->num_finished_queries=0;for(int i=0;i<storage->nq;++i)storage->addQuery(i);
  auto deadline=Clock::now()+std::chrono::seconds(600);
  while(storage->num_finished_queries.load()<storage->nq){if(Clock::now()>deadline){std::cerr<<"QUERY_TIMEOUT "<<storage->num_finished_queries<<std::endl;std::_Exit(3);}std::this_thread::yield();}
  require(cudaDeviceSynchronize()==cudaSuccess,"CUDA query failed");
  std::vector<idx_t>ids(size_t(storage->nq)*10);std::vector<float>scores(ids.size());
  for(int row=0;row<storage->nq;++row){auto*q=storage->queries[row];int order[10];std::iota(order,order+10,0);std::sort(order,order+10,[&](int a,int b){return q->distances[a]!=q->distances[b]?q->distances[a]<q->distances[b]:q->result_indices[a]<q->result_indices[b];});for(int j=0;j<10;++j){ids[row*10+j]=q->result_indices[order[j]];scores[row*10+j]=q->distances[order[j]];}}
  double elapsed=seconds(start);std::string stem=prefix+"_"+std::to_string(rep);
  if(rep>=0||HITCHER_SAVE_WARMUP_OUTPUTS){save(stem+".ids",ids);save(stem+".scores",scores);}
  std::vector<idx_t>probes;for(auto*q:storage->queries){require(q->cids.size()==size_t(cfg.nprobe),"Incomplete probes");probes.insert(probes.end(),q->cids.begin(),q->cids.end());}
  if(storage->nb<100000)save(stem+".probes",probes); // Small adapter oracle only; large outputs remain O(Qk).
  log<<"{\"kind\":\"query\",\"rep\":"<<rep<<",\"batch\":"<<storage->nq<<",\"nprobe\":"<<cfg.nprobe<<",\"seconds\":"<<elapsed<<"}\n";log.flush();std::cout<<"COMPLETE rep="<<rep<<" seconds="<<elapsed<<std::endl;
 }
 return 0;
}catch(const std::exception&e){std::cerr<<e.what()<<std::endl;return 2;}}
