#include <torch/extension.h>
using T=torch::Tensor;
std::vector<T> prefix_scan(T,T,T,T,T,T,T,T,int64_t,int64_t,T);
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m){m.def("prefix_scan",&prefix_scan);}
