#include <torch/extension.h>
std::vector<torch::Tensor> stage1(torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,int64_t,int64_t);
torch::Tensor merge_keys(torch::Tensor,torch::Tensor,torch::Tensor);
std::vector<torch::Tensor> stage2(torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,int64_t);
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m){m.def("stage1",&stage1);m.def("merge_keys",&merge_keys);m.def("stage2",&stage2);}
