"""Independent Stage1-only comparison; expanded FP16 head is diagnostic workspace."""
import gc
import torch
from .common import *
from .api import extension
from .tests import decoded
from baseline.stpq.tri_tier_v3.api import extension as expanded_extension
from baseline.stpq.fixed_cuvs_partition.ours import route
from baseline.query_kernels.routing import prepare

@torch.no_grad()
def unpack_diagnostic(idx,q,tc,lk):
    reference=expanded_extension();ext=extension()
    qr=q@idx['p'];qh=qr[:,:256].half().contiguous();cl,vals=route(idx['centers'],idx['center_norms'],q,tc)
    qi,ra,ptr,_,cs=prepare(cl.int().contiguous(),vals.contiguous(),len(idx['centers']))
    n=len(idx['code0']);h=torch.empty((n,256),device='cuda',dtype=torch.float16)
    for st in range(0,n,8192):h[st:st+8192]=decoded(idx,torch.arange(st,min(st+8192,n),device='cuda')).half()
    def packed(on):return ext.stage1(idx['code0'],idx['mid'],idx['scale0'],idx['scale_mid'],qh,idx['offsets'],qi,ra,ptr,cs,idx['beta_head'],tc,lk,on)
    def expanded():return reference.stage1(h,qh,idx['offsets'],qi,ra,ptr,cs,idx['beta_head'],tc,lk,True)
    a,ai=packed(True);b,bi=expanded();assert torch.equal(ai,bi) and torch.equal(a,b)
    del a,ai,b,bi
    variants={'packed_beta_on':lambda:packed(True),'packed_beta_off':lambda:packed(False),'expanded_fp16_beta_on':expanded}
    raw=[]
    for direction,names in [('forward',list(variants)),('reverse',list(variants)[::-1])]:
        for name in names:
            f=variants[name]
            for _ in range(2):f()
            for rep in range(9):
                start=torch.cuda.Event(enable_timing=True);end=torch.cuda.Event(enable_timing=True)
                start.record();value=f();end.record();end.synchronize()
                raw.append(dict(dataset='LAION',variant=name,direction=direction,rep=rep,milliseconds=start.elapsed_time(end),top_c=tc,local_k=lk))
                del value
    write_csv(OUT/'LAION'/'UNPACK_RAW.csv',raw)
    dump(OUT/'LAION'/'UNPACK_AUDIT.json',dict(status='pass',stage1_scores_and_ids_bitwise_equal=True,
        expanded_head_temporary_bytes=h.numel()*h.element_size(),diagnostic_only=True,
        interpretation='Packed vs expanded includes memory traffic/cache and decode cost, not isolated bit-shift instruction time; expanded head is never present during formal QPS.'))
    del h;gc.collect();torch.cuda.empty_cache()
