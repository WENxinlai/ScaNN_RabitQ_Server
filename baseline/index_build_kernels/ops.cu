#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <climits>

// One block per query row. Match the reference expression without FMA or
// approximate division. Equal finite losses select the smallest global ID.
__global__ void loss_argmin(const float* dots, const float* xn, const float* cn,
                            const float* eta, int64_t* labels, float* losses,
                            int rows, int cols, int offset) {
  int row = blockIdx.x, tid = threadIdx.x;
  float best = INFINITY;
  int id = INT_MAX;
  int nan_seen = 0;
  for (int j = tid; j < cols; j += blockDim.x) {
    float z = dots[(int64_t)row * cols + j];
    float s = xn[row];
    float r = __fsub_rn(__fadd_rn(s, cn[j]), __fmul_rn(2.f, z));
    float diff = __fsub_rn(s, z);
    float p = __fdiv_rn(__fmul_rn(diff, diff), fmaxf(s, 1.e-8f));
    float v = __fadd_rn(__fmul_rn(eta[row], p), __fsub_rn(r, p));
    nan_seen |= isnan(v);
    if (v < best || (v == best && j + offset < id)) { best = v; id = j + offset; }
  }
  __shared__ float bv[256];
  __shared__ int bi[256], bn[256];
  bv[tid] = best; bi[tid] = id; bn[tid] = nan_seen;
  __syncthreads();
  for (int stride = 128; stride; stride >>= 1) {
    if (tid < stride) {
      float v = bv[tid + stride]; int j = bi[tid + stride];
      if (v < bv[tid] || (v == bv[tid] && j < bi[tid])) { bv[tid] = v; bi[tid] = j; }
      bn[tid] |= bn[tid + stride];
    }
    __syncthreads();
  }
  // A reference chunk whose min is NaN never satisfies the strict update.
  if (tid == 0 && !bn[0] && bv[0] < losses[row]) {
    losses[row] = bv[0]; labels[row] = bi[0];
  }
}

void anisotropic_argmin(torch::Tensor dots, torch::Tensor xn, torch::Tensor cn,
                        torch::Tensor eta, torch::Tensor labels,
                        torch::Tensor losses, int64_t offset) {
  TORCH_CHECK(dots.is_cuda() && dots.scalar_type() == torch::kFloat32 && dots.is_contiguous());
  TORCH_CHECK(dots.dim() == 2 && dots.size(0) <= INT_MAX && dots.size(1) <= INT_MAX);
  TORCH_CHECK(offset >= 0 && offset + dots.size(1) < INT_MAX);
  for (const auto& t : {xn, cn, eta, losses}) {
    TORCH_CHECK(t.device() == dots.device() && t.scalar_type() == torch::kFloat32 && t.is_contiguous());
  }
  TORCH_CHECK(labels.device() == dots.device() && labels.scalar_type() == torch::kInt64 && labels.is_contiguous());
  TORCH_CHECK(xn.numel() == dots.size(0) && eta.numel() == dots.size(0));
  TORCH_CHECK(cn.numel() == dots.size(1) && labels.numel() == dots.size(0) && losses.numel() == dots.size(0));
  c10::cuda::CUDAGuard guard(dots.device());
  if (!dots.size(0)) return;
  loss_argmin<<<dots.size(0), 256, 0, at::cuda::getCurrentCUDAStream()>>>(
      dots.data_ptr<float>(), xn.data_ptr<float>(), cn.data_ptr<float>(), eta.data_ptr<float>(),
      labels.data_ptr<int64_t>(), losses.data_ptr<float>(), dots.size(0), dots.size(1), offset);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("anisotropic_argmin", &anisotropic_argmin);
}
