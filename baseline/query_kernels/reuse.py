"""Round-4 exact-score scan variants; reference and rounds 1/2/3 are retained."""
from functools import lru_cache
from pathlib import Path
from torch.utils.cpp_extension import load

ROOT = Path(__file__).resolve().parent
VARIANTS = {f'scan_v4_q{q}{suffix}_{mode}': (q, d, mode in ('reuse', 'both'), mode in ('score', 'both'))
            for q in (32, 64) for suffix, d in (('', 0), ('_d128', 128))
            for mode in (('score',) if d == 0 else ('reuse', 'score', 'both'))}


@lru_cache(None)
def extension():
    return load(name='rabitq_query_reuse_v4',
                sources=[str(ROOT/'reuse_bindings.cpp'), str(ROOT/'reuse_v4.cu')],
                extra_cflags=['-O3'], extra_cuda_cflags=['-O3', '--use_fast_math'], verbose=False)


def launch(variant, codes, offsets, queries, qids, ranks, ptrs, clusters,
           scales, norms, bias, coarse, original_ids, top_c, nq, k, profile=False):
    if k != 10:
        raise ValueError('Round-4 scan variants require k=10')
    qt, dt, reuse, coop = VARIANTS[variant]
    return extension().launch_query_tiles(codes, offsets, queries, qids, ranks, ptrs, clusters,
                                         scales, norms, bias, coarse, original_ids,
                                         top_c, nq, dt, qt, profile, reuse, coop)
