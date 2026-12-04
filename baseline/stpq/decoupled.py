"""Isolated CUDA two-stage search. All query-time allocations are inside search."""
from functools import lru_cache
from pathlib import Path
import torch
from torch.utils.cpp_extension import load
from baseline.query_kernels.routing import prepare
HERE=Path(__file__).resolve().parent
@lru_cache(None)
def extension():
    return load(name='stpq_decoupled_cuda_v1',sources=[str(HERE/f) for f in ('decoupled_bindings.cpp','decoupled_stage1.cu','tail8_rerank.cu')],extra_cflags=['-O3'],extra_cuda_cflags=['-O3','--fmad=false'],verbose=False)

def merge(scores,rows,originals,r):
    keys=extension().merge_keys(scores,rows,originals)
    selected=keys.topk(r,dim=1,sorted=True).indices
    return scores.gather(1,selected),rows.gather(1,selected).contiguous()

@torch.no_grad()
def search(index,q,top_c,r,local_k,diagnose=False,details=False):
    e=[]
    def mark():
        if diagnose:
            v=torch.cuda.Event(enable_timing=True);v.record();e.append(v)
    mark()
    qr=(q@index['p']).half();qh=qr[:,:index['dh']].contiguous()
    mark()
    cs=q@index['centers'].T
    vals,clusters=cs.topk(top_c,dim=1,sorted=True)
    mark()
    qids,ranks,ptr,_,coarse=prepare(clusters.int().contiguous(),vals.contiguous(),len(index['centers']))
    mark()
    scores,rows=extension().stage1(index['head'],qh,index['offsets'],qids,ranks,ptr,coarse,top_c,local_k)
    mark()
    hs,cand=merge(scores,rows,index['originals'],r)
    mark()
    ids,out=extension().stage2(index['tail'],index['scales'],qr,cand,hs,index['originals'],index['dh'])
    mark()
    extra={}
    if diagnose:
        e[-1].synchronize();extra['ms']={name:e[i].elapsed_time(e[i+1]) for i,name in enumerate(('preprocess','coarse','routing','stage1','merge','stage2'))}
    if details:extra.update(local_scores=scores,local_rows=rows,head_scores=hs,candidates=cand,rotated_query=qr,selected_clusters=clusters,center_scores=cs)
    return ids,out,extra
