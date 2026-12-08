from functools import lru_cache
import torch
from torch.utils.cpp_extension import load
from .common import HERE
from baseline.stpq.fixed_cuvs_partition import ours
from baseline.stpq.fixed_cuvs_partition.native import Native
from baseline.stpq import cuda_v2,decoupled
from baseline.query_kernels.routing import prepare

@lru_cache(None)
def qt16_ext():
    return load(name='why_faster_qt16',sources=[str(HERE/'qt16.cu'),str(HERE/'qt16_bind.cpp')],extra_cflags=['-O3'],extra_cuda_cflags=['-O3','--fmad=false','--ptxas-options=-v'],verbose=True)

@torch.no_grad()
def search(idx,mp,z,q,tc,method,r,lk,qt=32,diag=False,details=False):
    events=[];names=[]
    def mark(name):
        if diag:
            e=torch.cuda.Event(enable_timing=True);e.record();events.append(e);names.append(name)
    mark('start');extra={}
    if isinstance(idx,Native):
        ids,dist,cl=idx.search(q,tc,with_route=details);scores=1-dist*.5
        mark('native_search');extra['clusters']=cl
    else:
        if method=='fp16':qh=q.half()
        else:qr=(q@idx['p']).half();qh=qr[:,:idx['dh']].contiguous()
        mark('preprocess')
        cl,vals=ours.route(idx['centers'],idx['center_norms'],q,tc);mark('coarse')
        qi,ra,ptr,_,cs=prepare(cl.int().contiguous(),vals.contiguous(),len(idx['centers']));mark('routing')
        if method=='fp16':
            scores,rows=cuda_v2.extension().full_tiled(idx['vectors'],qh,idx['offsets'],qi,ra,ptr,tc);mark('stage1')
            keys=cuda_v2.extension().merge_keys(scores,rows,idx['originals']);at=keys.topk(10,dim=1).indices
            selected=rows.gather(1,at);ids=idx['originals'][selected.clamp_min(0).long()]
            ids=ids.masked_fill(selected<0,-1);scores=scores.gather(1,at);mark('merge')
        else:
            ext=qt16_ext() if qt==16 else cuda_v2.extension()
            scores,rows=ext.stage1(idx['head'],qh,idx['offsets'],qi,ra,ptr,cs,tc,lk);mark('stage1')
            if method=='ours' and tc<=1024:
                ids,scores,ci,hs=cuda_v2.extension().fused(scores,rows,idx['tail'],idx['scales'],qr,idx['originals'],idx['dh'],lk,r,details);mark('merge_rerank')
            else:
                hs,ci=decoupled.merge(scores,rows,idx['originals'],r);mark('merge')
                ids,scores=decoupled.extension().stage2(idx['tail'],idx['scales'],qr,ci,hs,idx['originals'],idx['dh']);mark('stage2')
            if details:extra.update(candidates=ci,head_scores=hs)
        if details:extra['clusters']=cl
    ids=ours.merge_zero(ids,scores,mp,z,q);mark('output_mapping')
    if diag:
        events[-1].synchronize();extra['stages_ms']={names[i+1]:events[i].elapsed_time(events[i+1]) for i in range(len(events)-1)}
    return ids,extra
