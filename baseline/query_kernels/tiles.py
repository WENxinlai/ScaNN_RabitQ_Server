"""Second-round query tile variants; old kernels remain in ops.cu."""
from functools import lru_cache
from pathlib import Path
from torch.utils.cpp_extension import load

ROOT = Path(__file__).resolve().parent
VARIANTS = {f'scan_q{q}{suffix}': (q, d) for q in (16, 32, 64)
            for suffix, d in (('', 0), ('_d128', 128))}


@lru_cache(None)
def extension():
    return load(name='rabitq_query_tiles_v2',
                sources=[str(ROOT/'tiles_bindings.cpp'), str(ROOT/'tiles_v2.cu')],
                extra_cflags=['-O3'], extra_cuda_cflags=['-O3', '--use_fast_math'], verbose=False)


def launch(variant, codes, offsets, queries, qids, ranks, ptrs, clusters,
           scales, norms, bias, coarse, original_ids, top_c, nq, k, profile=False):
    if k != 10:
        raise ValueError('Query tile variants require k=10')
    qt, dt = VARIANTS[variant]
    return extension().launch_query_tiles(codes, offsets, queries, qids, ranks, ptrs, clusters,
                                         scales, norms, bias, coarse, original_ids,
                                         top_c, nq, dt, qt, profile)
