#define EIGEN_DONT_PARALLELIZE
#define USE_AVX2
#define FAST_SCAN
#include "scan.hpp"
static thread_local float *scores=nullptr;
static thread_local const int *allowed=nullptr;
#include "p9_mrq.h"
template<typename T> struct View:Matrix<T>{
 View(T*p,size_t n,size_t d){this->n=n;this->d=d;this->data=p;}
 ~View(){this->data=nullptr;}
};
struct API {
 virtual void run(float *q,float *rot,SCANARGS)=0;
 virtual float test(float *q,float *rot)=0;
 virtual ~API(){}
};
template<size_t D,size_t B>
struct Runner:API {
 IVFRES<D,B> index;
 Runner(int n,float *x,float *cent,float *dist,float *x0,uint64_t *label,uint64_t *bits,float *mv):
 index(View<float>(x,n,D),View<float>(cent,2000,B),View<float>(dist,n,1),View<float>(x0,n,1),
       View<uint64_t>(label,n,1),View<uint64_t>(bits,n,B/64),View<float>(mv,2,D)){
   numC=2000; index.ready();
 }
 ~Runner(){
   delete[] index.packed_start;free(index.packed_code);
#ifdef RESIDUAL_SPLIT
   delete[] index.res_data;
#endif
 }
 void run(float *q,float *rot,SCANARGS) override {
   batch(SCANVARS,[&](int j,const int *req,float *dst){
     scores=dst;allowed=req;
     index.search(q+D*j,rot+B*j,10,2000,-INFINITY);
     allowed=nullptr;scores=nullptr;
   });
 }
 float test(float *q,float *rot) override {
   std::vector<float>a(index.N,NAN),b(index.N,NAN);
   std::vector<int> all(2000,1);
   scores=a.data();allowed=nullptr;
   index.search(q,rot,10,2000);
   scores=b.data();allowed=all.data();
   index.search(q,rot,10,2000,-INFINITY);
   scores=nullptr;allowed=nullptr;
   float e=0;
   for(size_t i=0;i<index.N;i++){
     if(!std::isfinite(a[i])||!std::isfinite(b[i]))return -1;
     e=std::max(e,std::abs(a[i]-b[i]));
   }
   return e;
 }
};
extern "C" API *init_m(int n,int d,int b,float *x,float *c,float *dist,float *x0,uint64_t*l,uint64_t *bin,float*mv){
#define PICK(D,B) if(d==D&&b==B)return new Runner<D,B>(n,x,c,dist,x0,l,bin,mv);
 PICK(256,128) PICK(960,128) PICK(768,512) PICK(1536,512)
#ifndef RESIDUAL_SPLIT
 PICK(256,192) PICK(960,320) PICK(768,256) PICK(1536,256)
#endif
 return nullptr;
}
extern "C" void scan(API *a,float *q,float *rot,SCANARGS){a->run(q,rot,SCANVARS);}
extern "C" float test_m(API *a,float *q,float *rot){return a->test(q,rot);}
extern "C" void drop(API *a){delete a;}
