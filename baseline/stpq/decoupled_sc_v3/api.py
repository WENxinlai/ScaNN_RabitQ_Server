from functools import lru_cache
import torch
from torch.utils.cpp_extension import load
from baseline.query_kernels.routing import prepare
from baseline.stpq.fixed_cuvs_partition.ours import route,merge_zero
from .common import HERE

@lru_cache(None)
def extension():
    return load(name='stpq_decoupled_sc_v3_p1b',sources=[str(HERE/n) for n in ('bindings.cpp','stage1_sc_v3.cu','fused_sc_rerank_v3.cu')],
        extra_cflags=['-O3'],extra_cuda_cflags=['-O3','--fmad=false','--ptxas-options=-v'],verbose=True)

@torch.no_grad()
def search(index,q,tc,r,lk,mode=0,details=False,diagnose=False,use_beta=True):
    events=[]
    def mark():
        if diagnose:
            e=torch.cuda.Event(enable_timing=True);e.record();events.append(e)
    mark();qr=(q@index['p']).contiguous();qh=qr[:,:index['dh']].half().contiguous();mark()
    cl,vals=route(index['centers'],index['center_norms'],q,tc);mark()
    qi,ra,ptr,_,cs=prepare(cl.int().contiguous(),vals.contiguous(),len(index['centers']));mark()
    scores,rows=extension().stage1(index['code0'],index['mid'],index['scale0'],index['scale_mid'],qh,index['offsets'],qi,ra,ptr,cs,index['beta_head'],tc,lk,use_beta);mark()
    ids,out,ci,hs,fs=extension().fused(scores,rows,index['code0'],index['mid'],index['far'],index['scale0'],index['scale_mid'],index['scale_far'],qr,index['beta_head'],index['beta_aux'],index['originals'],lk,r,mode,details)
    ids=merge_zero(ids,out,index['mapping'],index['zeros'],q);mark()
    extra={}
    if diagnose:
        events[-1].synchronize();extra['ms']={n:events[i].elapsed_time(events[i+1]) for i,n in enumerate(('preprocess','coarse','routing','stage1','merge_rerank'))}
    if details:extra.update(clusters=cl,local_scores=scores,local_rows=rows,candidates=ci,head_scores=hs,rerank_scores=fs,qr=qr)
    return ids,out,extra
