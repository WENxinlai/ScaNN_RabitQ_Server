#pragma once
#include <mma.h>
// Upstream GNN-Descent manually indexes fragment.x as the sm75+ layout.
// sm70 has a different layout. Use the documented matrix-store interface to
// recover logical C[row,col], then populate the exact layout consumed upstream.
// scratch has 256 floats per warp, and aliases the no-longer-needed new_data.
template<class Fragment>
__device__ __forceinline__ void tagore_canonical_fragment(Fragment& f, float* scratch) {
#if __CUDA_ARCH__ == 700
    const int lane=threadIdx.x, warp=threadIdx.y;
    __syncthreads();
    float* matrix=scratch+warp*256;
    nvcuda::wmma::store_matrix_sync(matrix,f,16,nvcuda::wmma::mem_row_major);
    __syncthreads();
    #pragma unroll
    for(int e=0;e<8;++e) {
        const int row=lane/4+((e/2)%2)*8;
        const int col=(lane%4)*2+(e%2)+(e/4)*8;
        f.x[e]=matrix[row*16+col];
    }
    __syncthreads();
#endif
}
