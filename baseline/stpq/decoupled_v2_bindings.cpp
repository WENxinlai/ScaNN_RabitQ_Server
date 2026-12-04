#include <torch/extension.h>
using T=torch::Tensor;
std::vector<T> stage1(T,T,T,T,T,T,T,int64_t,int64_t);
T merge_keys(T,T,T);
std::vector<T> fused_merge_rerank(T,T,T,T,T,T,int64_t,int64_t,int64_t,bool);
std::vector<T> full_tiled(T,T,T,T,T,T,int64_t);
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m){m.def("stage1",&stage1);m.def("merge_keys",&merge_keys);m.def("fused",&fused_merge_rerank);m.def("full_tiled",&full_tiled);}
