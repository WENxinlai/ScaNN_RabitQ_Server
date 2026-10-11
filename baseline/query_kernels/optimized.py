"""Opt-in k=10 scan variants; no changes to routing, quantization or search budget."""
from functools import lru_cache
from pathlib import Path
import torch
from torch.utils.cpp_extension import load

ROOT = Path(__file__).resolve().parent
VARIANTS = {'scan_split': (0, True), 'scan_d128': (128, False), 'scan_split_d128': (128, True)}


@lru_cache(None)
def extension():
    return load(name='rabitq_query_tiles_v1', sources=[str(ROOT/'bindings.cpp'), str(ROOT/'ops.cu')],
                extra_cflags=['-O3'], extra_cuda_cflags=['-O3','--use_fast_math'], verbose=False)


def launch(variant, codes, offsets, queries, qids, ranks, ptrs, clusters,
           scales, norms, bias, coarse, original_ids, top_c, nq, k):
    if k != 10:
        raise ValueError('Experimental scan variants require k=10')
    if variant.startswith('scan_v9_'):
        from .twowarp import launch as twowarp_launch
        return twowarp_launch(variant, codes, offsets, queries, qids, ranks, ptrs, clusters,
                              scales, norms, bias, coarse, original_ids, top_c, nq, k)
    if variant.startswith('scan_v8_'):
        from .prefetch128 import launch as prefetch128_launch
        return prefetch128_launch(variant, codes, offsets, queries, qids, ranks, ptrs, clusters,
                                  scales, norms, bias, coarse, original_ids, top_c, nq, k)
    if variant.startswith('scan_v7_'):
        from .prefetch import launch as prefetch_launch
        return prefetch_launch(variant, codes, offsets, queries, qids, ranks, ptrs, clusters,
                               scales, norms, bias, coarse, original_ids, top_c, nq, k)
    if variant.startswith('scan_v6_'):
        from .layout import launch as layout_launch
        return layout_launch(variant, codes, offsets, queries, qids, ranks, ptrs, clusters,
                             scales, norms, bias, coarse, original_ids, top_c, nq, k)
    if variant.startswith('scan_v5_'):
        from .warp import launch as warp_launch
        return warp_launch(variant, codes, offsets, queries, qids, ranks, ptrs, clusters,
                           scales, norms, bias, coarse, original_ids, top_c, nq, k)
    if variant.startswith('scan_v4_'):
        from .reuse import launch as reuse_launch
        return reuse_launch(variant, codes, offsets, queries, qids, ranks, ptrs, clusters,
                            scales, norms, bias, coarse, original_ids, top_c, nq, k)
    if variant.startswith('scan_v3_'):
        from .selection import launch as selection_launch
        return selection_launch(variant, codes, offsets, queries, qids, ranks, ptrs, clusters,
                                scales, norms, bias, coarse, original_ids, top_c, nq, k)
    if variant.startswith('scan_q'):
        from .tiles import launch as tile_launch
        return tile_launch(variant, codes, offsets, queries, qids, ranks, ptrs, clusters,
                           scales, norms, bias, coarse, original_ids, top_c, nq, k)
    dtile, split = VARIANTS[variant]
    return extension().launch_query_tiles(codes, offsets, queries, qids, ranks, ptrs, clusters,
                                         scales, norms, bias, coarse, original_ids, top_c, nq, dtile, split)
