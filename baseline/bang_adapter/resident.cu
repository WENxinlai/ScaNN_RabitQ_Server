// Host orchestration of unchanged upstream BANG-InMemory device kernels.
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <sstream>
#include <map>
#include <cassert>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>
#include "device.cuh"

static thread_local std::string last_error;
static void ck(cudaError_t code) { if(code!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(code)); }
struct Index {
  std::vector<void*> allocations;
  cudaStream_t stream=nullptr;
  int batch=0, n=0;
  unsigned medoid=0;
  uint8_t *codes=nullptr,*graph=nullptr;
  float *pivots=nullptr,*centroid=nullptr,*query=nullptr,*lookup=nullptr;
  unsigned *offsets=nullptr,*neighbors=nullptr,*neighbors_aux=nullptr,*num_neighbors=nullptr;
  float *neighbor_dist=nullptr,*neighbor_dist_aux=nullptr,*best_dist=nullptr;
  unsigned *best=nullptr,*best_count=nullptr,*parents=nullptr,*visited_ids=nullptr,*visited_aux=nullptr;
  unsigned *counts=nullptr,*num_queries=nullptr,*topk=nullptr,*ids=nullptr;
  float *dist=nullptr,*dist_aux=nullptr;
  bool *bloom=nullptr,*best_visited=nullptr,*next=nullptr;
  template<class T> void alloc(T*& p,size_t count) {ck(cudaMalloc(&p,count*sizeof(T)));allocations.push_back(p);}
  template<class T> void upload(T*& p,const T* src,size_t count) {alloc(p,count);ck(cudaMemcpy(p,src,count*sizeof(T),cudaMemcpyHostToDevice));}
  ~Index() { if(stream) cudaStreamSynchronize(stream); for(void* p:allocations) cudaFree(p); if(stream)cudaStreamDestroy(stream); }
};
__global__ void reset_counts(unsigned* counts,unsigned* ids,unsigned* parents,int batch,unsigned root) {
  int i=blockIdx.x*blockDim.x+threadIdx.x;
  if(i<batch) {counts[i]=1;ids[i]=root;parents[2*i]=0x01010101;parents[2*i+1]=0x01010101;}
}
extern "C" const char* bang_error() {return last_error.c_str();}
extern "C" void* bang_create(const void* graph,const uint8_t* codes,const float* pivots,
    const unsigned* offsets,const float* centroid,const float* query,int n,int batch,unsigned medoid) {
  Index* p=nullptr;
  try {
    if(n<=64||batch<=0||batch>10000||medoid>=unsigned(n))throw std::runtime_error("Invalid index shape");
    p=new Index; p->n=n;p->batch=batch;p->medoid=medoid;
    ck(cudaStreamCreate(&p->stream));ck(cudaMemcpyToSymbol(bang_medoid,&medoid,sizeof(unsigned)));
    p->upload(p->graph,(const uint8_t*)graph,size_t(n)*INDEX_ENTRY_LEN);
    p->upload(p->codes,codes,size_t(n)*CHUNKS);
    p->upload(p->pivots,pivots,size_t(256)*D);p->upload(p->centroid,centroid,D);
    p->upload(p->offsets,offsets,CHUNKS+1);
    if(query) p->upload(p->query,query,size_t(batch)*D); else p->alloc(p->query,size_t(batch)*D);
    unsigned b=batch,k=10;p->upload(p->num_queries,&b,1);p->upload(p->topk,&k,1);
    p->alloc(p->lookup,size_t(batch)*256*CHUNKS);p->alloc(p->bloom,size_t(batch)*BF_MEMORY);
    p->alloc(p->neighbors,size_t(batch)*65);p->alloc(p->neighbors_aux,size_t(batch)*65);p->alloc(p->num_neighbors,batch);
    p->alloc(p->neighbor_dist,size_t(batch)*65);p->alloc(p->neighbor_dist_aux,size_t(batch)*65);
    p->alloc(p->best,size_t(batch)*L);p->alloc(p->best_dist,size_t(batch)*L);p->alloc(p->best_visited,size_t(batch)*L);
    p->alloc(p->best_count,batch);p->alloc(p->parents,size_t(batch)*2);p->alloc(p->counts,batch);
    p->alloc(p->visited_ids,size_t(batch)*MAX_PARENTS_PERQUERY);p->alloc(p->visited_aux,size_t(batch)*MAX_PARENTS_PERQUERY);
    p->alloc(p->dist,size_t(batch)*MAX_PARENTS_PERQUERY);p->alloc(p->dist_aux,size_t(batch)*MAX_PARENTS_PERQUERY);
    p->alloc(p->ids,size_t(batch)*10);p->alloc(p->next,1);ck(cudaDeviceSynchronize());return p;
  } catch(const std::exception& e) {last_error=e.what();delete p;return nullptr;}
}
extern "C" int bang_search(void* handle) {
  try {
    auto& p=*static_cast<Index*>(handle);int b=p.batch; auto s=p.stream;
    ck(cudaMemsetAsync(p.lookup,0,size_t(b)*256*CHUNKS*sizeof(float),s));
    ck(cudaMemsetAsync(p.bloom,0,size_t(b)*BF_MEMORY,s));
    ck(cudaMemsetAsync(p.best_count,0,size_t(b)*sizeof(unsigned),s));
    reset_counts<<<(b+255)/256,256,0,s>>>(p.counts,p.visited_ids,p.parents,b,p.medoid);
    populate_pqDist_par<<<b,256,0,s>>>(p.pivots,p.lookup,p.query,p.offsets,p.centroid,CHUNKS);
    bool again=true;
    for(unsigned iter=1;again;++iter) {
      if(iter>=MAX_PARENTS_PERQUERY)throw std::runtime_error("Upstream candidate capacity exceeded; result rejected");
      ck(cudaMemsetAsync(p.num_neighbors,0,size_t(b)*sizeof(unsigned),s));
      ck(cudaMemsetAsync(p.next,0,sizeof(bool),s));
      neighbor_filtering_new<<<b,256,0,s>>>(p.neighbors,nullptr,p.num_neighbors,nullptr,p.bloom,p.parents,p.graph,iter,p.next);
      compute_neighborDist_par<<<b,512,0,s>>>(p.neighbors,p.num_neighbors,p.codes,p.lookup,p.neighbor_dist);
      compute_BestLSets_par_sort_msort<<<b,65,0,s>>>(p.neighbors,p.neighbors_aux,p.num_neighbors,p.neighbor_dist,p.neighbor_dist_aux,p.next);
      compute_BestLSets_par_merge<<<b,2*L,0,s>>>(p.neighbors,p.num_neighbors,p.neighbor_dist,p.best,p.best_dist,p.best_visited,p.parents,iter,p.next,p.best_count,p.visited_ids,p.counts,p.num_queries);
      // The official implementation also returns a device termination flag each iteration.
      ck(cudaGetLastError());ck(cudaMemcpyAsync(&again,p.next,sizeof(bool),cudaMemcpyDeviceToHost,s));ck(cudaStreamSynchronize(s));
    }
    compute_L2Dist<<<b,256,0,s>>>(nullptr,p.counts,p.query,p.visited_ids,p.dist,p.ids,p.num_queries,p.graph);
    compute_NearestNeighbours<<<b,MAX_PARENTS_PERQUERY,0,s>>>(p.visited_ids,p.visited_aux,p.counts,p.dist,p.dist_aux,p.ids,p.num_queries,p.topk);
    ck(cudaGetLastError());return 0;
  }catch(const std::exception& e){last_error=e.what();return -1;}
}
extern "C" int bang_set_query(void* h,const float* query) {try{auto& p=*static_cast<Index*>(h);ck(cudaMemcpy(p.query,query,size_t(p.batch)*D*sizeof(float),cudaMemcpyHostToDevice));return 0;}catch(const std::exception& e){last_error=e.what();return -1;}}
extern "C" int bang_sync(void* h) {try{ck(cudaStreamSynchronize(static_cast<Index*>(h)->stream));return 0;}catch(const std::exception& e){last_error=e.what();return -1;}}
extern "C" int bang_download(void* h,unsigned* ids) {try{auto& p=*static_cast<Index*>(h);ck(cudaMemcpy(ids,p.ids,size_t(p.batch)*10*sizeof(unsigned),cudaMemcpyDeviceToHost));return 0;}catch(const std::exception& e){last_error=e.what();return -1;}}
extern "C" void bang_destroy(void* h) {delete static_cast<Index*>(h);}
