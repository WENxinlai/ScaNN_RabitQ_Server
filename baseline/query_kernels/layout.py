"""Round-6 shared layout variants; all prior backends are retained."""
from functools import lru_cache
from pathlib import Path
from torch.utils.cpp_extension import load

ROOT = Path(__file__).resolve().parent
VARIANTS = {f'scan_v6_q{q}_{mode}': (q, mode == 'alias')
            for q in (32, 64) for mode in ('layout', 'alias')}


@lru_cache(None)
def extension():
    return load(name='rabitq_query_layout_v6',
                sources=[str(ROOT/'layout_bindings.cpp'), str(ROOT/'layout_v6.cu')],
                extra_cflags=['-O3'], extra_cuda_cflags=['-O3', '--use_fast_math'], verbose=False)


def launch(variant, codes, offsets, queries, qids, ranks, ptrs, clusters,
           scales, norms, bias, coarse, original_ids, top_c, nq, k, profile=False):
    if k != 10:
        raise ValueError('Round-6 scan variants require k=10')
    qt, alias = VARIANTS[variant]
    return extension().launch_query_tiles(codes, offsets, queries, qids, ranks, ptrs, clusters,
                                         scales, norms, bias, coarse, original_ids,
                                         top_c, nq, 0, qt, profile, alias)
