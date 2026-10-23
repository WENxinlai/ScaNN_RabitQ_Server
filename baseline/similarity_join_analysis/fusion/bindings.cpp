#include <torch/extension.h>
#include <vector>
std::vector<torch::Tensor> launch_query_tiles(
    torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor,
    torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor,
    torch::Tensor, torch::Tensor, int64_t, int64_t, int64_t, int64_t, bool, bool, bool, int64_t, bool);
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m) { m.def("launch_query_tiles", &launch_query_tiles); }
