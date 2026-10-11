"""Register-prefetch candidate tile, D128/Q32 or Q64 only; prior backends retained."""
from functools import lru_cache
from pathlib import Path
from torch.utils.cpp_extension import load

ROOT = Path(__file__).resolve().parent
VARIANTS = {f'scan_v8_q{q}_prefetch': (q, True) for q in (32,64)}


@lru_cache(None)
def extension():
    return load(name='rabitq_query_prefetch_v8',
                sources=[str(ROOT/'prefetch128_bindings.cpp'), str(ROOT/'prefetch_v8.cu')],
                extra_cflags=['-O3'], extra_cuda_cflags=['-O3', '--use_fast_math', '--ptxas-options=-v'], verbose=False)


def launch(variant, codes, offsets, queries, qids, ranks, ptrs, clusters,
           scales, norms, bias, coarse, original_ids, top_c, nq, k, profile=False):
    if k != 10:
        raise ValueError('Prefetch scan variant require k=10')
    qt, alias = VARIANTS[variant]
    return extension().launch_query_tiles(codes, offsets, queries, qids, ranks, ptrs, clusters,
                                         scales, norms, bias, coarse, original_ids,
                                         top_c, nq, 0, qt, profile, alias)
