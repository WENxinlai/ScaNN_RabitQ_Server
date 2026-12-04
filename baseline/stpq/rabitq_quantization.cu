// Verbatim candidate scorer extracted from index_build_kernels/ops.cu.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
// One warp per (vector, candidate). Match ATen Reduce.cuh's four-accumulator
// FP32 sum and ascending shuffle order for contiguous rows of <=1024 values.
// D>128 uses input vectorization (four consecutive values per lane); smaller
// D uses lane-strided scalar loads. No B x candidates x D intermediates.
__global__ void candidate_scores(const float* x, const float* ts, float* out,
                                 int64_t count, int candidates, int d, float limit) {
  int lane = threadIdx.x % 32;
  int64_t job = (int64_t)blockIdx.x * 8 + threadIdx.x / 32;
  if (job >= count) return;
  const float* row = x + (job / candidates) * d;
  float t = ts[job];
  float num[4] = {0,0,0,0}, den[4] = {0,0,0,0};
  for (int base = 0; base < d; base += 128) {
    #pragma unroll
    for (int a=0; a<4; ++a) {
      int j = base + (d > 128 ? lane*4+a : lane+a*32);
      if (j < d) {
        float v = row[j];
        float k = fminf(fmaxf(floorf(__fadd_rn(__fmul_rn(v,t), 1.e-5f)), 0.f), limit);
        float h = __fadd_rn(k, .5f);
        num[a] = __fadd_rn(num[a], __fmul_rn(h,v));
        den[a] = __fadd_rn(den[a], __fmul_rn(h,h));
      }
    }
  }
  #pragma unroll
  for (int a=1; a<4; ++a) {num[0] = __fadd_rn(num[0],num[a]); den[0] = __fadd_rn(den[0],den[a]);}
  for (int offset=1; offset<32; offset*=2) {
    num[0] = __fadd_rn(num[0], __shfl_down_sync(0xffffffff, num[0], offset));
    den[0] = __fadd_rn(den[0], __shfl_down_sync(0xffffffff, den[0], offset));
  }
  if (!lane) out[job] = __fdiv_rn(num[0], __fsqrt_rn(__fadd_rn(den[0], 1.e-10f)));
}

torch::Tensor quantization_scores(torch::Tensor x, torch::Tensor ts, double limit) {
  TORCH_CHECK(x.is_cuda() && x.dim()==2 && x.scalar_type()==torch::kFloat32 && x.is_contiguous());
  TORCH_CHECK(ts.device()==x.device() && ts.dim()==2 && ts.size(0)==x.size(0));
  TORCH_CHECK(ts.scalar_type()==torch::kFloat32 && ts.is_contiguous() && ts.size(1)>0);
  TORCH_CHECK(x.size(1)>=64 && x.size(1)<=1024 && x.size(1)%64==0 && limit>=0);
  c10::cuda::CUDAGuard guard(x.device());
  auto out = torch::empty_like(ts);
  if (!ts.numel()) return out;
  candidate_scores<<<(ts.numel()+7)/8, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
      x.data_ptr<float>(), ts.data_ptr<float>(), out.data_ptr<float>(), ts.numel(),
      ts.size(1), x.size(1), (float)limit);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME,m){m.def("quantization_scores", &quantization_scores);}
