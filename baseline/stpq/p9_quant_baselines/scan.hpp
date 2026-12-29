#pragma once
#include <vector>
#include <cmath>
#include <algorithm>
#include <stdexcept>
#include <stdint.h>
// Per thread, only read distances for requested rows. Nonzero local IDs are monotone in original ID.
template<class Scan>
void batch(int nq,int n, const int *lists,const int *need, const int *off,const int *bylist,
           const int *iq,const int *ix,float *out,int *top,Scan fn) {
#pragma omp parallel
 {
  std::vector<float> dist(n);
  std::vector<std::pair<float,int>> pool;
#pragma omp for schedule(dynamic,4)
  for(int j=0;j<nq;++j) {
   fn(j,need+j*2000,dist.data());
   for(int k=iq[j];k<iq[j+1];k++)out[k]=dist[ix[k]];
   pool.clear();
   for(int b=0;b<64;b++){
    int a=lists[j*64+b];
    for(int k=off[a];k<off[a+1];k++) {
      int r=bylist[k];pool.emplace_back(dist[r],r);
    }
   }
   std::partial_sort(pool.begin(),pool.begin()+256,pool.end());
   for(int k=0;k<256;k++)top[256*j+k]=pool[k].second;
  }
 }
}
#define SCANARGS int nq,int n,int *lists,int *need,int *off,int *bylist,int *iq,int *ix,float *out,int *top
#define SCANVARS nq,n,lists,need,off,bylist,iq,ix,out,top
