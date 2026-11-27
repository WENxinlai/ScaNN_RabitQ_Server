// Isolated FP64 centroid-sum ablation. Does not change production clustering.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>

__global__ void sample_sum(const float* x, const int64_t* labels, double* sums,
                           int64_t n, int d) {
  for (int64_t i = int64_t(blockIdx.x)*blockDim.x+threadIdx.x;
       i < n*d; i += int64_t(gridDim.x)*blockDim.x) {
    atomicAdd(sums + labels[i/d]*d+i%d, double(x[i]));
  }
}
__global__ void sample_count(const int64_t* labels, int64_t* counts, int64_t n) {
  for (int64_t i = int64_t(blockIdx.x)*blockDim.x+threadIdx.x;
       i < n; i += int64_t(gridDim.x)*blockDim.x)
    atomicAdd(reinterpret_cast<unsigned long long*>(counts+labels[i]), 1ULL);
}

// Each warp owns one sorted local run, not one whole CPU data block.
// Warp lanes cooperate across dimensions. There are many parallel warps;
// the CPU's serial traversal is NOT deliberately retained as a GPU bottleneck.
// Local accumulation and global atomic merge are fused; no S*D partial matrix.
__global__ void local_runs(const float* x, const int64_t* keys, const int64_t* ids,
                           const int64_t* starts, double* sums, int64_t* counts,
                           int64_t runs, int d, int tile) {
  int lane=threadIdx.x%32;
  int64_t run=int64_t(blockIdx.x)*4+threadIdx.x/32;
  if (run>=runs) return;
  int64_t lo=starts[run], hi=starts[run+1], cluster=keys[lo];
  int64_t base=(lo/tile)*tile;
  for (int dim=lane; dim<d; dim+=32) {
    double val=0;
    for (int64_t j=lo; j<hi; ++j) val+=double(x[(base+ids[j])*d+dim]);
    atomicAdd(sums+cluster*d+dim, val);
  }
  if (!lane) atomicAdd(reinterpret_cast<unsigned long long*>(counts+cluster),
                       static_cast<unsigned long long>(hi-lo));
}

// Global grouping: each block owns one cluster x 128-dimension tile.
// A cluster sum has a unique writer; no cross-block atomic sum is required.
__global__ void global_segments(const float* x, const int64_t* ids,
                                const int64_t* offsets, double* sums, int d) {
  int tiles=(d+127)/128, cluster=blockIdx.x/tiles;
  int dim=(blockIdx.x%tiles)*128+threadIdx.x;
  if (dim>=d) return;
  double val=0;
  for (int64_t j=offsets[cluster]; j<offsets[cluster+1]; ++j)
    val+=double(x[ids[j]*d+dim]);
  sums[int64_t(cluster)*d+dim]=val;
}

__global__ void means_kernel(const double* sums, const int64_t* counts,
                             double* means, int64_t size, int d) {
  for (int64_t j=int64_t(blockIdx.x)*blockDim.x+threadIdx.x;
       j<size; j+=int64_t(gridDim.x)*blockDim.x)
    means[j]=counts[j/d] ? sums[j]/double(counts[j/d]) : 0.0;
}

void check_x(torch::Tensor x, torch::Tensor sums, torch::Tensor counts) {
  TORCH_CHECK(x.is_cuda() && x.is_contiguous() && x.dim()==2 && x.size(0)>0);
  TORCH_CHECK(x.scalar_type()==torch::kFloat32);
  TORCH_CHECK(sums.device()==x.device() && sums.is_contiguous() && sums.dim()==2);
  TORCH_CHECK(sums.scalar_type()==torch::kFloat64 && sums.size(1)==x.size(1));
  TORCH_CHECK(counts.device()==x.device() && counts.is_contiguous());
  TORCH_CHECK(counts.scalar_type()==torch::kInt64 && counts.numel()==sums.size(0));
}
void check_i(torch::Tensor t, torch::Tensor x) {
  TORCH_CHECK(t.device()==x.device() && t.is_contiguous() && t.scalar_type()==torch::kInt64);
}
void atomic(torch::Tensor x, torch::Tensor labels, torch::Tensor sums, torch::Tensor counts) {
  check_x(x,sums,counts); check_i(labels,x); TORCH_CHECK(labels.numel()==x.size(0));
  c10::cuda::CUDAGuard guard(x.device()); auto st=at::cuda::getCurrentCUDAStream();
  sample_sum<<<4096,256,0,st>>>(x.data_ptr<float>(),labels.data_ptr<int64_t>(),
      sums.data_ptr<double>(),x.size(0),x.size(1));
  sample_count<<<256,256,0,st>>>(labels.data_ptr<int64_t>(),counts.data_ptr<int64_t>(),x.size(0));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
void local(torch::Tensor x, torch::Tensor keys, torch::Tensor ids, torch::Tensor starts,
           torch::Tensor sums, torch::Tensor counts, int64_t tile) {
  check_x(x,sums,counts); for(auto t:{keys,ids,starts}) check_i(t,x);
  TORCH_CHECK(tile>0 && keys.numel()==x.size(0) && ids.numel()==keys.numel());
  TORCH_CHECK(starts.numel()>=2);
  c10::cuda::CUDAGuard guard(x.device()); int64_t runs=starts.numel()-1;
  local_runs<<<(runs+3)/4,128,0,at::cuda::getCurrentCUDAStream()>>>(x.data_ptr<float>(),
    keys.data_ptr<int64_t>(),ids.data_ptr<int64_t>(),starts.data_ptr<int64_t>(),
    sums.data_ptr<double>(),counts.data_ptr<int64_t>(),runs,x.size(1),tile);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
void global(torch::Tensor x, torch::Tensor ids, torch::Tensor offsets,
            torch::Tensor sums, torch::Tensor counts) {
  check_x(x,sums,counts); check_i(ids,x); check_i(offsets,x);
  TORCH_CHECK(ids.numel()==x.size(0) && offsets.numel()==sums.size(0)+1);
  c10::cuda::CUDAGuard guard(x.device());
  global_segments<<<sums.size(0)*((x.size(1)+127)/128),128,0,at::cuda::getCurrentCUDAStream()>>>(
    x.data_ptr<float>(),ids.data_ptr<int64_t>(),offsets.data_ptr<int64_t>(),
    sums.data_ptr<double>(),x.size(1));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
torch::Tensor means(torch::Tensor sums, torch::Tensor counts) {
  c10::cuda::CUDAGuard guard(sums.device());
  auto out=torch::empty_like(sums);
  means_kernel<<<4096,256,0,at::cuda::getCurrentCUDAStream()>>>(sums.data_ptr<double>(),
     counts.data_ptr<int64_t>(),out.data_ptr<double>(),sums.numel(),sums.size(1));
  C10_CUDA_KERNEL_LAUNCH_CHECK(); return out;
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m) {
  m.def("atomic", &atomic); m.def("local", &local);
  m.def("global_sum", &global); m.def("means", &means);
}
