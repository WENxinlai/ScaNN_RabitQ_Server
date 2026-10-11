"""Opt-in GPU task routing, with per-call workspace and unchanged scan kernels.

Atomic scatter may reorder queries inside a cluster. Each (query, cluster rank)
retains its score and output slot. Candidate traversal and ties within each
query are unchanged. All clusters are represented; empty ones have zero tiles.
No query-dependent state is cached across calls.
"""
from functools import lru_cache
from pathlib import Path
import os
from torch.utils.cpp_extension import load

ROOT=Path(__file__).resolve().parent

@lru_cache(None)
def extension():
    return load(name='rabitq_query_routing_v1',sources=[str(ROOT/'routing_bindings.cpp'),str(ROOT/'routing.cu')],
                extra_cflags=['-O3'],extra_cuda_cflags=['-O3'],verbose=False)

def prepare(ids,scores,num_clusters):
    return extension().route(ids,scores,num_clusters)

def search(codes,offsets,queries,topc_ids,topc_scores,scales,norms,bias,original_ids,num_clusters,reference_launch):
    from .optimized import launch
    qids,ranks,ptrs,clusters,scores=prepare(topc_ids,topc_scores,num_clusters)
    args=(codes,offsets,queries,qids,ranks,ptrs,clusters,scales,norms,bias,scores,original_ids,topc_ids.shape[1],queries.shape[0],10)
    backend=os.environ.get('RABITQ_QUERY_BACKEND','reference')
    return reference_launch(*args) if backend=='reference' else launch(backend,*args)
