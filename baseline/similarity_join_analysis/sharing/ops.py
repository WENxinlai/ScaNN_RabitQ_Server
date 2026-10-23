"""Controlled q32 sharing granularity ablation; production dispatch unchanged."""
from functools import lru_cache
from pathlib import Path
from torch.utils.cpp_extension import load

ROOT=Path(__file__).resolve().parent
MODES={'shared32_fork':(False,False), 'shared32_padded':(False,True), 'private16':(True,True)}


@lru_cache(None)
def extension():
    return load(name='rabitq_sharing_ablation_v1',
                sources=[str(ROOT/'bindings.cpp'),str(ROOT/'sharing.cu')],
                extra_cflags=['-O3'],extra_cuda_cflags=['-O3','--use_fast_math'],verbose=False)


def launch(codes,offsets,queries,qids,ranks,ptrs,clusters,scales,norms,bias,coarse,
           original_ids,top_c,nq,k,*,mode):
    if k!=10: raise ValueError('sharing ablation requires k=10')
    private,padded=MODES[mode]
    return extension().launch_query_tiles(codes,offsets,queries,qids,ranks,ptrs,clusters,
        scales,norms,bias,coarse,original_ids,top_c,nq,0,32,False,True,private,padded)
