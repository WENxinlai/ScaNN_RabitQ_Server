// ATen dispatch in C++ preserves each reference cluster's GEMM/reduction shapes.
// This targets host dispatch overhead; it deliberately does not batch arithmetic.
#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <vector>

std::tuple<torch::Tensor, int64_t> update_centers(
    torch::Tensor data, torch::Tensor ids, torch::Tensor bounds,
    torch::Tensor weights_a, torch::Tensor weights_b, torch::Tensor eta,
    torch::Tensor eye, torch::Tensor centers) {
  torch::NoGradGuard no_grad;
  TORCH_CHECK(data.is_cuda() && data.scalar_type() == torch::kFloat32);
  c10::cuda::CUDAGuard device_guard(data.device());
  TORCH_CHECK(bounds.device().is_cpu() && bounds.scalar_type() == torch::kInt64 && bounds.is_contiguous());
  TORCH_CHECK(bounds.numel() == centers.size(0) + 1);
  const auto* offsets = bounds.data_ptr<int64_t>();
  auto eta0 = eta[0];
  auto beta = eta0 - 1;
  auto regularizer = 1.e-8 * eye;
  std::vector<torch::Tensor> infos;
  std::vector<int64_t> active;
  auto system = [&](int64_t k) {
    auto rows = ids.slice(0, offsets[k], offsets[k+1]);
    auto x = data.index({rows});
    auto a = weights_a.index({rows});
    auto b = weights_b.index({rows});
    auto y = x * a.view({-1,1});
    auto g = torch::mm(y.t(), y);
    auto v = (x * b.view({-1,1})).sum(0);
    auto matrix = b.sum() * eye + beta * g;
    matrix.add_(regularizer);
    return std::make_pair(matrix, v);
  };
  for (int64_t k = 0; k < centers.size(0); ++k) {
    if (offsets[k] == offsets[k+1]) continue;
    auto [matrix,v] = system(k);
    auto [factor,info] = at::linalg_cholesky_ex(matrix, false, false);
    centers[k].copy_(eta0 * torch::cholesky_solve(v.unsqueeze(1),factor).squeeze(1));
    infos.push_back(info); active.push_back(k);
  }
  int64_t fallbacks = 0;
  if (!infos.empty()) {
    auto statuses = torch::stack(infos).cpu();
    auto* values = statuses.data_ptr<int>();
    for (size_t i = 0; i < active.size(); ++i) {
      if (!values[i]) continue;
      auto [matrix,v] = system(active[i]);
      centers[active[i]].copy_(eta0 * at::linalg_solve(matrix,v));
      ++fallbacks;
    }
  }
  return {centers, fallbacks};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("update_centers", &update_centers, pybind11::call_guard<pybind11::gil_scoped_release>());
}
