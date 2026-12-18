#include <torch/extension.h>
using T=torch::Tensor;
std::vector<T> fused_merge_rerank(T,T,T,T,T,T,T,T,T,T,T,int64_t,int64_t,int64_t,bool);
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m){m.def("fused",&fused_merge_rerank);}
