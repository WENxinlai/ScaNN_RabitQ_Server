"""Generate a host-array GNN-Descent adapter; retain the official kernel sequence."""
import difflib
import hashlib
import json
import re
from pathlib import Path

ROOT = Path('/home/lwx')
WORK = Path('/tmp/lwx_self_join_20261031')
COMMIT = '110d480fb483f8a60d166d3e1e34144e57d2b3a3'
SRC = WORK / ('Tagore-' + COMMIT)
OUT = WORK / 'adapter'
OUT.mkdir(exist_ok=True)
source = (SRC / 'pybind.cu').read_text()
original = source[source.index('py::tuple GNN_descent('):source.index('// Implement the pruning API')]
adapted = original.replace(
    'unsigned iter, char* fname)',
    'unsigned iter, py::array_t<float, py::array::c_style> input)')
adapted = adapted.replace('    float* data_load_float = NULL;\n    unsigned points_num, dim;\n    load_data(fname, data_load_float, points_num, dim);', '''    if (K != K_SIZE || DIM != DIM_SIZE || input.ndim() != 2 ||
        input.shape(0) != POINTS || input.shape(1) != DIM || POINTS < 1024 ||
        iter < 2 || iter % 2 != 0)
        throw std::runtime_error("Expected contiguous FP32 N>=1024, D128, K96, even iterations");
    const float* data_load_float = input.data();
    unsigned points_num = POINTS, dim = DIM;
    double first_abs = 0;
    for (unsigned j=0; j<DIM; ++j) first_abs += std::abs(data_load_float[j]);
    if (!(first_abs > 0) || !std::isfinite(first_abs))
        throw std::runtime_error("Official range adjustment requires finite nonzero first row");''')
# Free temporary allocations omitted from the upstream capsules. Returned GPU
# buffers retain their original capsule ownership and stay alive through top-k.
adapted = adapted.replace('    return py::make_tuple(', '''    delete[] center;
    delete[] center_half;
    delete[] data_half;
    cudaFree(nei_visit);
    cudaFree(reverse_num_old);
    cudaFree(new_num_global);
    cudaFree(old_num_global);
    cudaFree(data_power_dev);
    return py::make_tuple(''')
start = '    initialize_graph<<<'
end = '    cudaDeviceSynchronize();'
assert original[original.index(start):original.index(end)] == adapted[adapted.index(start):adapted.index(end)]
prefix = '''#include <Tagore_src.cuh>
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
namespace py = pybind11;
'''
(OUT / 'adapter.cu').write_text(prefix + adapted + '\nPYBIND11_MODULE(tagore_self_join, m) { m.def("build", &GNN_descent); }\n')
kernel_original=(SRC/'src/Tagore_src.cu').read_text()
kernel=kernel_original
# Upstream binary search dereferences one past the end for a value greater
# than every sampled ID, and dereferences an empty list. Bound the membership
# test; preserve insertion of values absent from the original sampled list.
for label in ['new','old']:
    kernel=kernel.replace(f'res_id += ({label}_nn[res_id] < val);\n        if({label}_nn[res_id] == val)',
        f'if ({label}_num > 0) res_id += ({label}_nn[res_id] < val);\n        if(res_id < {label}_num && {label}_nn[res_id] == val)')
kernel='#include "wmma_layout.cuh"\n'+kernel
# At these two points all WMMA multiplies for D128 have completed and new_data
# is dead until it is cleared/reloaded. Reuse its 16KiB as 16 per-warp matrices.
kernel,count=re.subn(r'(    +for\(unsigned i = 0; i < acc_frag.num_elements; i\+\+\)\{\n\s*if\(acc_frag.x\[i\] < 0.01f\)(?: \{)?(?:\n\s*)? acc_frag.x\[i\] = -INF_DIS;)',
    r'    tagore_canonical_fragment(acc_frag, reinterpret_cast<float*>(new_data));\n\1',kernel)
assert count==2,count
# The second use precedes an upper-triangular warp-only branch. The helper
# contains block barriers and must execute in every warp before that branch.
anchor='    if(warp_id_x <= warp_id_y){'
pos=kernel.index(anchor)
call='    tagore_canonical_fragment(acc_frag, reinterpret_cast<float*>(new_data));\n'
call_pos=kernel.index(call,pos)
kernel=kernel[:call_pos]+kernel[call_pos:].replace(call,'',1)
kernel=kernel[:pos]+call+kernel[pos:]
(OUT/'Tagore_src.cu').write_text(kernel)
(ROOT/'baseline/self_join_adapter/tagore_bounds.patch').write_text(''.join(difflib.unified_diff(
    kernel_original.splitlines(True),kernel.splitlines(True),fromfile='a/src/Tagore_src.cu',tofile='b/src/Tagore_src.cu')))
(OUT / 'CMakeLists.txt').write_text(f'''cmake_minimum_required(VERSION 3.18)
project(tagore_self_join LANGUAGES CXX CUDA)
set(CMAKE_CUDA_ARCHITECTURES 70)
add_library(tagore_self_join MODULE adapter.cu Tagore_src.cu)
target_include_directories(tagore_self_join PRIVATE {SRC}/include
 /home/lwx/baseline/self_join_adapter
 /home/lwx/.conda/envs/TCR/include/python3.10
 /home/lwx/.conda/envs/TCR/lib/python3.10/site-packages/torch/include)
target_compile_options(tagore_self_join PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-O3;-lineinfo;-Xcompiler=-fopenmp>)
target_link_libraries(tagore_self_join PRIVATE gomp)
set_target_properties(tagore_self_join PROPERTIES PREFIX "" CUDA_SEPARABLE_COMPILATION ON CUDA_RESOLVE_DEVICE_SYMBOLS ON POSITION_INDEPENDENT_CODE ON)
''')
result = ROOT / 'V100/similarity_join_analysis/20261031_self_join_setup'
result.mkdir(exist_ok=True)
(ROOT / 'baseline/self_join_adapter/tagore_host_adapter.patch').write_text(''.join(difflib.unified_diff(original.splitlines(True), adapted.splitlines(True), fromfile='official_GNN_descent', tofile='host_array_GNN_descent')))
manifest = dict(commit=COMMIT, source=str(SRC), algorithm_launch_sequence_unchanged=True,
    files={str(p.relative_to(SRC)):hashlib.sha256(p.read_bytes()).hexdigest() for p in SRC.rglob('*') if p.is_file()},
    generated_sha256=hashlib.sha256((OUT/'adapter.cu').read_bytes()).hexdigest(),
    kernel_sha256=hashlib.sha256(kernel.encode()).hexdigest(),
    scope='Host-array input, cleanup; bounded reverse-sampling membership; sm70 WMMA layout canonicalization; no pruning or algorithm parameter change')
(result/'TAGORE_SOURCE.json').write_text(json.dumps(manifest,indent=2)+'\n')
print(OUT)
