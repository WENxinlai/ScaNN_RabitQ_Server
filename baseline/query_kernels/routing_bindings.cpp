#include <torch/extension.h>
std::vector<torch::Tensor> route(torch::Tensor ids,torch::Tensor scores,int64_t nc);
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m) { m.def("route",&route,"GPU histogram query routing"); }
