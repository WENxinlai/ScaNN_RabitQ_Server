// Dense cluster routing; query-local candidate rank and score are preserved.
#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <cub/block/block_scan.cuh>
#include <cuda_runtime.h>
#include <cassert>
#include <climits>

__global__ void count_routes(const int* ids, int* counts, int n, int nc) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n) { int c=ids[i]; assert(c>=0 && c<nc); atomicAdd(counts+c,1); }
}
__global__ void prefix_routes(int* cursors, int* ptrs, int* clusters, int nc) {
    using Scan=cub::BlockScan<int,256>;
    __shared__ typename Scan::TempStorage storage;
    int in[8],out[8],total;
    #pragma unroll
    for(int j=0;j<8;++j) { int c=threadIdx.x*8+j; in[j]=c<nc ? cursors[c] : 0; }
    Scan(storage).ExclusiveSum(in,out,total);
    #pragma unroll
    for(int j=0;j<8;++j) { int c=threadIdx.x*8+j; if(c<nc) {ptrs[c]=out[j];cursors[c]=out[j];clusters[c]=c;} }
    if(threadIdx.x==0) ptrs[nc]=total;
}
__global__ void scatter_routes(const int* ids, const float* scores, int* cursors,
                               int* qids,int* ranks,float* sorted_scores,int n,int topc) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n) {
        int pos=atomicAdd(cursors+ids[i],1);
        qids[pos]=i/topc;ranks[pos]=i%topc;sorted_scores[pos]=scores[i];
    }
}
std::vector<torch::Tensor> route(torch::Tensor ids,torch::Tensor scores,int64_t nc) {
    TORCH_CHECK(ids.is_cuda() && ids.scalar_type()==torch::kInt32 && ids.dim()==2 && ids.is_contiguous(),"ids must be contiguous CUDA int32 matrix");
    TORCH_CHECK(scores.device()==ids.device() && scores.scalar_type()==torch::kFloat32 && scores.sizes()==ids.sizes() && scores.is_contiguous(),"scores must be matching contiguous CUDA float32 matrix");
    TORCH_CHECK(nc>0 && nc<=2048 && ids.size(1)>0 && ids.size(1)<=nc && ids.numel()<=INT_MAX,"routing supports 1..2048 clusters and int32 sized query tasks");
    c10::cuda::CUDAGuard guard(ids.device());
    auto stream=c10::cuda::getCurrentCUDAStream(ids.get_device());
    auto opts=ids.options();int n=ids.numel(),k=ids.size(1);
    auto cursors=torch::zeros({nc},opts);
    auto ptrs=torch::empty({nc+1},opts),clusters=torch::empty({nc},opts);
    auto qids=torch::empty({n},opts),ranks=torch::empty({n},opts);
    auto sorted_scores=torch::empty({n},scores.options());
    if(n) count_routes<<<(n+255)/256,256,0,stream>>>(ids.data_ptr<int>(),cursors.data_ptr<int>(),n,nc);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    prefix_routes<<<1,256,0,stream>>>(cursors.data_ptr<int>(),ptrs.data_ptr<int>(),clusters.data_ptr<int>(),nc);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    if(n) scatter_routes<<<(n+255)/256,256,0,stream>>>(ids.data_ptr<int>(),scores.data_ptr<float>(),cursors.data_ptr<int>(),qids.data_ptr<int>(),ranks.data_ptr<int>(),sorted_scores.data_ptr<float>(),n,k);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {qids,ranks,ptrs,clusters,sorted_scores};
}
