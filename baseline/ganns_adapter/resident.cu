// Thin adapter over the pinned upstream NSW SearchK; no algorithm changes.
#include <iostream>
#include <vector>
#include <cmath>
#include <stdexcept>
#include <string>
using namespace std;  // Upstream nsw_op.h expects the includer's std namespace.
#include <cuda_runtime.h>
static void check(cudaError_t e);
#include "nsw.h"

static thread_local std::string error;
static void check(cudaError_t e) {
    if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}
struct Resident {
    float *base=nullptr, *query=nullptr;
    int *graph=nullptr, *out=nullptr;
    int n, nq, bits;
    ~Resident() { cudaFree(base); cudaFree(query); cudaFree(graph); cudaFree(out); }
};
extern "C" const char* ganns_error() { return error.c_str(); }
extern "C" void* ganns_create(const float* x, const float* q, const int* g,
                               int n, int nq, int bits) {
    Resident* p = new Resident();
    try {
        p->n=n; p->nq=nq; p->bits=bits;
        check(cudaMalloc(&p->base, size_t(n)*DIM*sizeof(float)));
        check(cudaMalloc(&p->query, size_t(nq)*DIM*sizeof(float)));
        if(g) check(cudaMalloc(&p->graph, (size_t(n)<<bits)*sizeof(int)));
        check(cudaMalloc(&p->out, size_t(nq)*10*sizeof(int)));
        check(cudaMemcpy(p->base,x,size_t(n)*DIM*sizeof(float),cudaMemcpyHostToDevice));
        check(cudaMemcpy(p->query,q,size_t(nq)*DIM*sizeof(float),cudaMemcpyHostToDevice));
        if(g) check(cudaMemcpy(p->graph,g,(size_t(n)<<bits)*sizeof(int),cudaMemcpyHostToDevice));
        return p;
    } catch(const std::exception& e) { error=e.what(); delete p; return nullptr; }
}
extern "C" int ganns_build(void* handle) {
    try {
        auto p=static_cast<Resident*>(handle);
        if(!p || p->graph || p->bits!=5) throw std::runtime_error("Expected empty NSW32 index");
        Data data(p->base,p->n,DIM);
        NSW graph(&data);
        graph.build(16,64);
        p->graph=graph.graph_;
        check(cudaGetLastError()); check(cudaDeviceSynchronize());
        return 0;
    } catch(const std::exception& ex) { error=ex.what(); return -1; }
}
extern "C" int ganns_release_graph(void* handle) {
    auto p=static_cast<Resident*>(handle);
    cudaError_t e=cudaFree(p->graph); p->graph=nullptr;
    if(e!=cudaSuccess) { error=cudaGetErrorString(e); return -1; } return 0;
}
extern "C" int ganns_graph_download(void* handle, int* out) {
    auto p=static_cast<Resident*>(handle);
    cudaError_t e=cudaMemcpy(out,p->graph,(size_t(p->n)<<p->bits)*sizeof(int),cudaMemcpyDeviceToHost);
    if(e!=cudaSuccess) { error=cudaGetErrorString(e); return -1; } return 0;
}
extern "C" int ganns_search(void* handle, int batch, int M, int e) {
    try {
        auto p=static_cast<Resident*>(handle);
        if (!p || !p->graph || batch<1 || batch>p->nq || M<10 || (M&(M-1)) || e<1 || e>M)
            throw std::runtime_error("Invalid batch/candidate capacity/exploration budget");
        size_t shared=((1<<p->bits)+M)*8*(sizeof(NBR)+sizeof(int));
        // Match upstream's 256-thread launch and default shared-memory limit.
        if (shared>48*1024) throw std::runtime_error("Budget exceeds upstream 48KiB shared-memory launch");
        SearchK<<<(batch+7)/8,256,shared>>>(p->base,p->query,p->out,p->graph,
                                         p->n,batch,p->bits,M,10,e);
        check(cudaGetLastError());
        return 0;
    } catch(const std::exception& ex) { error=ex.what(); return -1; }
}
extern "C" int ganns_sync() {
    try { check(cudaDeviceSynchronize()); return 0; }
    catch(const std::exception& e) { error=e.what(); return -1; }
}
extern "C" int ganns_download(void* handle, int* out, int batch) {
    try {
        auto p=static_cast<Resident*>(handle);
        if (!p || batch<1 || batch>p->nq) throw std::runtime_error("Invalid batch");
        check(cudaMemcpy(out,p->out,size_t(batch)*10*sizeof(int),cudaMemcpyDeviceToHost));
        return 0;
    } catch(const std::exception& e) { error=e.what(); return -1; }
}
extern "C" void ganns_destroy(void* handle) { delete static_cast<Resident*>(handle); }
// Correctness oracle: original host-copy Search entry, separate from timing.
extern "C" int ganns_original(float* x,float* q,int* g,int* out,int n,int nq,int bits,int M,int e) {
    try { NSWOp::Search(x,q,g,out,nq,n,DIM,bits,10,M,e); check(cudaGetLastError()); return 0; }
    catch(const std::exception& ex) { error=ex.what(); return -1; }
}
