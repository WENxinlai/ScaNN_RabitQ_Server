"""Experimental top-10 ablation. Not registered as a production backend."""
from functools import lru_cache
from pathlib import Path
from torch.utils.cpp_extension import load

ROOT = Path(__file__).resolve().parent


@lru_cache(None)
def extension():
    return load(name='rabitq_fusion_ablation_v1',
                sources=[str(ROOT/'bindings.cpp'), str(ROOT/'fusion.cu')],
                extra_cflags=['-O3'], extra_cuda_cflags=['-O3', '--use_fast_math'], verbose=False)


def capacity_per_query(counts, top_c):
    """Index-only worst case for distinct top-c clusters; charge preparation separately.

    No queries or cached query results are used. Dynamic score allocation and
    actual ragged offsets are recreated inside every materialized query call.
    """
    if not 0 < top_c <= counts.numel():
        raise ValueError('top_c must select distinct valid clusters')
    return int(counts.long().topk(top_c).values.sum().item())


def launch(codes, offsets, queries, qids, ranks, ptrs, clusters,
           scales, norms, bias, coarse, original_ids, top_c, nq, k,
           *, materialize=False, per_query_capacity=0, debug=False):
    if k != 10:
        raise ValueError('ablation requires k=10')
    return extension().launch_query_tiles(
        codes, offsets, queries, qids, ranks, ptrs, clusters,
        scales, norms, bias, coarse, original_ids,
        top_c, nq, 0, 32, False, True, materialize,
        nq*per_query_capacity, debug)
