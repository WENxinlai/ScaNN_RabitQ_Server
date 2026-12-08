#include <torch/extension.h>
using T=torch::Tensor;
std::vector<T> stage1(T,T,T,T,T,T,T,int64_t,int64_t);
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m){m.def("stage1",&stage1);}
