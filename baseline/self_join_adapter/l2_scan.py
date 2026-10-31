"""SIFT raw-L2/self exclusion adaptation of the accepted cosine scan kernels.

Generate separate translation units; never patch production cosine sources.
The exact database norm penalty is applied BEFORE each cluster's local top-10.
"""
from functools import lru_cache
from pathlib import Path
import hashlib
import json
import os

ROOT = Path(__file__).resolve().parents[1] / 'query_kernels'


def replace_once(source, old, new):
    if source.count(old) != 1:
        raise RuntimeError(f'Unexpected upstream kernel layout: {old[:90]!r}')
    return source.replace(old, new, 1)


def adapt(source):
    pairs = [
        ('    const int* __restrict__ original_indices,',
         '    const int* __restrict__ original_indices,\n'
         '    const float* __restrict__ db_half_normsq,\n'
         '    const int* __restrict__ self_query_ids,'),
        ('    torch::Tensor original_ids, int64_t top_c,',
         '    torch::Tensor original_ids, torch::Tensor db_half_normsq, torch::Tensor self_query_ids, int64_t top_c,'),
        ('{offsets,qids,ranks,ptrs,clusters,original_ids}',
         '{offsets,qids,ranks,ptrs,clusters,original_ids,self_query_ids}'),
        ('    TORCH_CHECK(codes.dim()==2, "codes must be a matrix");',
         '    TORCH_CHECK(db_half_normsq.device()==codes.device() && db_half_normsq.scalar_type()==torch::kFloat32 && db_half_normsq.is_contiguous() && db_half_normsq.dim()==1 && db_half_normsq.numel()==codes.size(0), "invalid L2 norms");\n'
         '    TORCH_CHECK(self_query_ids.numel()==nq, "invalid self query IDs");\n'
         '    TORCH_CHECK(codes.dim()==2, "codes must be a matrix");'),
        ('                    if (final_score > top_scores[K - 1]) {',
         '                    final_score -= db_half_normsq[global_c_offset];\n'
         '                    if (original_indices[global_c_offset] == self_query_ids[global_q_id]) continue;\n'
         '                    if (final_score > top_scores[K - 1]) {'),
        ('coarse.data_ptr<float>(),original_ids.data_ptr<int>(),scores.data_ptr<float>()',
         'coarse.data_ptr<float>(),original_ids.data_ptr<int>(),db_half_normsq.data_ptr<float>(),self_query_ids.data_ptr<int>(),scores.data_ptr<float>()'),
    ]
    for old, new in pairs:
        source = replace_once(source, old, new)
    return source


@lru_cache(None)
def extension(qtile):
    from torch.utils.cpp_extension import load
    if qtile not in (32, 64):
        raise ValueError('Supported SIFT tiles: 32 and 64')
    stem = 'twowarp' if qtile == 32 else 'prefetch128'
    cuda = ROOT / ('twowarp_v9.cu' if qtile == 32 else 'prefetch_v8.cu')
    binding = ROOT / (stem + '_bindings.cpp')
    source = adapt(cuda.read_text())
    cpp = replace_once(binding.read_text(),
        'torch::Tensor, torch::Tensor, int64_t, int64_t, int64_t, int64_t, bool, bool);',
        'torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, int64_t, int64_t, int64_t, int64_t, bool, bool);')
    digest = hashlib.sha256((source + cpp).encode()).hexdigest()
    work = Path(os.environ.get('SELF_JOIN_L2_BUILD', '/tmp/lwx_self_join_l2')) / digest[:16]
    work.mkdir(parents=True, exist_ok=True)
    for name, content in [('scan.cu', source), ('bindings.cpp', cpp)]:
        path = work / name
        if not path.exists() or path.read_text() != content:
            path.write_text(content)
    manifest = dict(qtile=qtile, original_cuda=str(cuda), original_bindings=str(binding),
        original_sha256=hashlib.sha256(cuda.read_bytes()).hexdigest(), generated_sha256=digest,
        changes=['exact scaled database norm before local selection', 'exclude identical sample ID before local selection'])
    (work/'SOURCE.json').write_text(json.dumps(manifest, indent=2)+'\n')
    return load(name=f'self_join_l2_q{qtile}_{digest[:12]}', sources=[str(work/'bindings.cpp'),str(work/'scan.cu')],
        build_directory=str(work), extra_cflags=['-O3'],
        extra_cuda_cflags=['-O3', '--use_fast_math', '--ptxas-options=-v'], verbose=False)


def launch(qtile, codes, offsets, queries, qids, ranks, ptrs, clusters,
           scales, norms, bias, coarse, original_ids, db_half_normsq, self_query_ids, top_c):
    return extension(qtile).launch_query_tiles(codes, offsets, queries, qids, ranks, ptrs, clusters,
        scales, norms, bias, coarse, original_ids, db_half_normsq, self_query_ids,
        top_c, len(queries), 0, qtile, False, True)
