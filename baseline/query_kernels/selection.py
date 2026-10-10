"""Round-3 exact-score scan variants; reference and rounds 1/2 are retained."""
from functools import lru_cache
from pathlib import Path
from torch.utils.cpp_extension import load

ROOT = Path(__file__).resolve().parent
VARIANTS = {f'scan_v3_q{q}{suffix}_{mode}': (q, d, mode in ('insert', 'both'), mode in ('load', 'both'))
            for q in (32, 64) for suffix, d in (('', 0), ('_d128', 128))
            for mode in ('insert', 'load', 'both')}


@lru_cache(None)
def extension():
    return load(name='rabitq_query_selection_v3',
                sources=[str(ROOT/'selection_bindings.cpp'), str(ROOT/'selection_v3.cu')],
                extra_cflags=['-O3'], extra_cuda_cflags=['-O3', '--use_fast_math'], verbose=False)


def launch(variant, codes, offsets, queries, qids, ranks, ptrs, clusters,
           scales, norms, bias, coarse, original_ids, top_c, nq, k, profile=False):
    if k != 10:
        raise ValueError('Round-3 scan variants require k=10')
    qt, dt, unroll, packed = VARIANTS[variant]
    return extension().launch_query_tiles(codes, offsets, queries, qids, ranks, ptrs, clusters,
                                         scales, norms, bias, coarse, original_ids,
                                         top_c, nq, dt, qt, profile, unroll, packed)
