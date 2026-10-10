"""Round-5 exact-score scan variants; reference and rounds 1/2/3/4 are retained."""
from functools import lru_cache
from pathlib import Path
from torch.utils.cpp_extension import load

ROOT = Path(__file__).resolve().parent
VARIANTS = {f'scan_v5_q{q}{suffix}_{mode}': (q, d, mode == 'warp')
            for q in (32, 64) for suffix, d in (('', 0), ('_d128', 128), ('_d256', 256))
            for mode in (('base', 'warp') if d == 256 else ('warp',))}


@lru_cache(None)
def extension():
    return load(name='rabitq_query_warp_v5',
                sources=[str(ROOT/'warp_bindings.cpp'), str(ROOT/'warp_v5.cu')],
                extra_cflags=['-O3'], extra_cuda_cflags=['-O3', '--use_fast_math'], verbose=False)


def launch(variant, codes, offsets, queries, qids, ranks, ptrs, clusters,
           scales, norms, bias, coarse, original_ids, top_c, nq, k, profile=False):
    if k != 10:
        raise ValueError('Round-5 scan variants require k=10')
    qt, dt, warp_local = VARIANTS[variant]
    return extension().launch_query_tiles(codes, offsets, queries, qids, ranks, ptrs, clusters,
                                         scales, norms, bias, coarse, original_ids,
                                         top_c, nq, dt, qt, profile, warp_local)
