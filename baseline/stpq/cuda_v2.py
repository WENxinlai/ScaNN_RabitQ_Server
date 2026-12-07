"""Independent CUDA v2; v1 remains callable for fixed-input ablations."""
from functools import lru_cache
from pathlib import Path
import torch
from torch.utils.cpp_extension import load
from baseline.query_kernels.routing import prepare
from baseline.stpq import decoupled as v1
HERE=Path(__file__).resolve().parent
@lru_cache(None)
def extension():
    return load(name='stpq_cuda_v2',sources=[str(HERE/f) for f in ('decoupled_v2_bindings.cpp','decoupled_stage1_v2.cu','fused_merge_rerank.cu','full_fp16_tiled.cu')],extra_cflags=['-O3'],extra_cuda_cflags=['-O3','--fmad=false','--ptxas-options=-v'],verbose=True)

@torch.no_grad()
def search(index,q,top_c,r,local_k,fused=True,diagnose=False,details=False):
    fused = fused and top_c <= 1024
    events=[]
    def mark():
        if diagnose:
            e=torch.cuda.Event(enable_timing=True);e.record();events.append(e)
    mark();qr=(q@index['p']).half();qh=qr[:,:index['dh']].contiguous();mark()
    vals,cl=(q@index['centers'].T).topk(top_c,dim=1,sorted=True);mark()
    qi,ra,ptr,_,cs=prepare(cl.int().contiguous(),vals.contiguous(),len(index['centers']));mark()
    scores,rows=extension().stage1(index['head'],qh,index['offsets'],qi,ra,ptr,cs,top_c,local_k);mark()
    if fused:
        ids,out,ci,hs=extension().fused(scores,rows,index['tail'],index['scales'],qr,index['originals'],index['dh'],local_k,r,details);mark()
    else:
        hs,ci=v1.merge(scores,rows,index['originals'],r);mark()
        ids,out=v1.extension().stage2(index['tail'],index['scales'],qr,ci,hs,index['originals'],index['dh']);mark()
    extra={"merge_backend": "fused" if fused else "unfused_capacity_fallback"}
    if diagnose:
        events[-1].synchronize()
        names=['preprocess','coarse','routing','stage1']+(['merge_rerank'] if fused else ['merge','stage2'])
        extra['ms']={n:events[i].elapsed_time(events[i+1]) for i,n in enumerate(names)}
    if details:extra.update(local_scores=scores,local_rows=rows,candidates=ci,head_scores=hs)
    return ids,out,extra

@torch.no_grad()
def full_search(index,q,top_c):
    qh=q.half();vals,cl=(q@index['centers'].T).topk(top_c,dim=1,sorted=True)
    qi,ra,ptr,_,_=prepare(cl.int().contiguous(),vals.contiguous(),len(index['centers']))
    scores,rows=extension().full_tiled(index['vectors'],qh,index['offsets'],qi,ra,ptr,top_c)
    keys=extension().merge_keys(scores,rows,index['originals']);at=keys.topk(10,dim=1).indices
    selected=rows.gather(1,at);ids=index['originals'][selected.clamp_min(0).long()]
    return ids.masked_fill(selected<0,-1),scores.gather(1,at),{}

class AdaptiveSearch:
    """Explicit, calibration-owned spectral policy. No test-set fitted default."""
    def __init__(self,fp16_index,decoupled_index,head_energy,energy_threshold=None,r=128,local_k=16):
        if not 0<=head_energy<=1:raise ValueError('head_energy must be in [0,1]')
        if energy_threshold is not None and not 0<=energy_threshold<=1:
            raise ValueError('energy_threshold must be an independently calibrated value in [0,1]')
        self.r=r;self.lk=local_k
        self.use_decoupled=(energy_threshold is not None and fp16_index['vectors'].shape[1]>=256 and head_energy>=energy_threshold)
        self.backend='decoupled' if self.use_decoupled else 'fp16'
        # Retain only the selected index. The caller can release its other copy.
        self.fp16=None if self.use_decoupled else fp16_index
        self.dec=decoupled_index if self.use_decoupled else None
    def __call__(self,q,top_c):
        if self.use_decoupled:return search(self.dec,q,top_c,self.r,self.lk)
        from baseline.stpq.baselines_cuda import search as fp_search
        return full_search(self.fp16,q,top_c) if q.shape[1]>512 else fp_search(self.fp16,q,top_c)
