#include <torch/extension.h>
using T=torch::Tensor;
std::vector<T> stage1(T,T,T,T,T,T,T,T,T,T,T,int64_t,int64_t,bool,int64_t,int64_t,int64_t,T);
T merge_keys(T,T,T);
std::vector<T> fused_merge_rerank(T,T,T,T,T,T,T,T,T,T,T,T,int64_t,int64_t,int64_t,bool,int64_t,int64_t,int64_t,int64_t);
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m){m.def("stage1",&stage1);m.def("merge_keys",&merge_keys);m.def("fused",&fused_merge_rerank);}
