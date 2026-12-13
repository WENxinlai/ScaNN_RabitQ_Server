from functools import lru_cache
from pathlib import Path
import torch
from torch.utils.cpp_extension import load


@lru_cache(None)
def extension():
    here=Path(__file__).resolve().parent
    return load(name='spherical_p3a_sm70_v1',sources=[str(here/'ops.cu')],
        extra_cflags=['-O3'],extra_cuda_cflags=['-O3','--fmad=false','-lineinfo'],
        extra_ldflags=['-lcublas'],verbose=True)


@torch.no_grad()
def csr(labels,k):
    """Fixed-size GPU histogram: no dynamic-size bincount host synchronization."""
    counts=extension().counts(labels,k)
    order=labels.argsort()
    offsets=torch.cat((counts.new_zeros(1),counts.cumsum(0)))
    return order,offsets,counts


@torch.no_grad()
def update(x,labels,centers,splits=8):
    order,offsets,counts=csr(labels,len(centers))
    centers,half=extension().update(x,order,offsets,centers,splits)
    return centers,half
