#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <mma.h>
#include <cstdio>
#include "wmma_layout.cuh"
using namespace nvcuda;
__global__ void test(float* result) {
    __shared__ __align__(32) half a[256], b[256];
    __shared__ __align__(32) float scratch[256];
    for(int i=threadIdx.x;i<256;i+=32) {
        int row=i/16,col=i%16;
        a[i]=__float2half(col==0?32.f*row:(col==1?1.f:0.f));
        b[i]=__float2half(row==0?1.f:(row==1?float(col):0.f));
    }
    __syncthreads();
    wmma::fragment<wmma::matrix_a,16,16,16,half,wmma::row_major> af;
    wmma::fragment<wmma::matrix_b,16,16,16,half,wmma::row_major> bf;
    wmma::fragment<wmma::accumulator,16,16,16,float> cf;
    wmma::load_matrix_sync(af,a,16); wmma::load_matrix_sync(bf,b,16);
    wmma::fill_fragment(cf,0.f); wmma::mma_sync(cf,af,bf,cf);
    for(int e=0;e<8;++e) result[threadIdx.x*8+e]=cf.x[e];
    tagore_canonical_fragment(cf,scratch);
    for(int e=0;e<8;++e) result[256+threadIdx.x*8+e]=cf.x[e];
}
int main() {
    float *p,h[512]; cudaMalloc(&p,sizeof(h)); test<<<1,32>>>(p);
    cudaMemcpy(h,p,sizeof(h),cudaMemcpyDeviceToHost);
    if(cudaDeviceSynchronize()!=cudaSuccess)return 2;
    int mismatches=0,corrected=0;
    for(int lane=0;lane<32;++lane)for(int e=0;e<8;++e){
        int row=lane/4+((e/2)%2)*8, col=(lane%4)*2+(e%2)+(e/4)*8;
        float expected=32*row+col;
        if(h[lane*8+e]!=expected)++mismatches;
        if(h[256+lane*8+e]!=expected)++corrected;
        if(lane<2)printf("lane=%d element=%d actual=%g expected=%g\n",lane,e,h[lane*8+e],expected);
    }
    printf("Tagore assumed fragment layout mismatches: %d / 256\n",mismatches);
    printf("Corrected layout mismatches: %d / 256\n",corrected);
    cudaFree(p); return corrected==0?0:1;
}
