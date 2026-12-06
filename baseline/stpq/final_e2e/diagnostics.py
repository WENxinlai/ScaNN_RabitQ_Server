"""Separate CUDA-event replay of existing controls; never used for formal QPS."""
import torch
from baseline.stpq import cuda_v2, baselines_cuda as ctrl
from baseline.query_kernels.routing import prepare

@torch.no_grad()
def control_stages(idx,q,tc,tiled):
    events=[]
    def mark():
        e=torch.cuda.Event(enable_timing=True);e.record();events.append(e)
    mark();qh=q.half()
    if idx['kind']=='rabitq':
        qh=qh@idx['p'];bias=(qh.sum(1,keepdim=True)*127.5).half()
    mark();vals,cl=(q@idx['centers'].T).topk(tc,dim=1,sorted=True);mark()
    qi,ra,ptr,clusters,cs=prepare(cl.int().contiguous(),vals.contiguous(),len(idx['centers']));mark()
    if tiled:
        scores,rows=cuda_v2.extension().full_tiled(idx['vectors'],qh,idx['offsets'],qi,ra,ptr,tc);mark()
        keys=cuda_v2.extension().merge_keys(scores,rows,idx['originals']);at=keys.topk(10,dim=1).indices
        selected=rows.gather(1,at);ids=idx['originals'][selected.clamp_min(0).long()].masked_fill(selected<0,-1)
        s=scores.gather(1,at)
    else:
        be=ctrl.backend(idx['ds'],len(q))
        if idx['kind']=='fp16':
            out=ctrl.fp_launch(be,idx['vectors'],idx['offsets'],qh,qi,ra,ptr,clusters,idx['dummy'],cs,idx['originals'],tc)
        else:
            args=(idx['codes'],idx['offsets'],qh,qi,ra,ptr,clusters,idx['scales'],idx['norms'],bias,cs,idx['originals'],tc,len(q))
            out=ctrl.large('rabitq').launch_query_tiles(*args,0,32,False,True) if q.shape[1]>512 else ctrl.rb_launch(be,*args,10)
        mark();scores,rows=out[:2];scores=scores.reshape(len(q),-1);rows=rows.reshape(len(q),-1)
        s,at=scores.topk(10,dim=1);ids=rows.gather(1,at)
    mark();events[-1].synchronize()
    return ids,s,dict(zip(['preprocess','coarse','routing','scan','merge'],[a.elapsed_time(b) for a,b in zip(events,events[1:])]))
