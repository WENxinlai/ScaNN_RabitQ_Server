import json
import numpy as np
import torch
from .common import *
from .api import extension
from baseline.query_kernels.routing import prepare
from baseline.stpq.equal_bit_p06.codec import pack

@torch.no_grad()
def run():
    configure();ext=extension();checks=[]
    for dh,dm,df,lk in ((192,192,384,32),(160,448,352,16)):
        n,nq,nc=97,35,5;d=dh+dm+df
        h=(torch.randn(n,dh,device='cuda')*.02).half();q=torch.randn(nq,d,device='cuda')*.03
        bh=(torch.randn(n,device='cuda')*.01).half();bt=(torch.randn(n,device='cuda')*.0001).half();delta=(bt.float()-bh.float()).half()
        mid=torch.randint(0,256,(n,dm),device='cuda',dtype=torch.uint8);fu=torch.randint(0,16,(n,df),device='cuda',dtype=torch.int16);far=pack(fu,4)
        sm=torch.rand(n,device='cuda')*.0002;sf=torch.rand(n,device='cuda')*.003
        offsets=torch.tensor([0,19,39,59,78,97],device='cuda',dtype=torch.int32);original=torch.arange(n,device='cuda',dtype=torch.int32)
        # All queries visit all clusters; each row's coarse value is independent.
        cl=torch.arange(nc,device='cuda',dtype=torch.int32).expand(nq,-1).contiguous();coarse=torch.randn(nq,nc,device='cuda')*.01
        qi,rank,ptr,_,cs=prepare(cl,coarse,nc)
        scores,rows=ext.stage1(h,q[:,:dh].half().contiguous(),offsets,qi,rank,ptr,cs,bh,nc,lk,True)
        full=q[:,:dh].half().float()@h.float().T
        for c in range(nc):
            lo,hi=int(offsets[c]),int(offsets[c+1]);v=full[:,lo:hi]+coarse[:,c,None]+bh[lo:hi].float()[None,:]
            kk=min(lk,hi-lo);ref,ix=v.topk(kk,dim=1)
            got=rows[:,c*lk:c*lk+kk]
            assert torch.equal(got.long(),ix+lo)
            assert torch.allclose(scores[:,c*lk:c*lk+kk],ref,atol=2e-7,rtol=1e-5)
        for mode,aux in ((0,delta),(1,bt),(2,bt)):
            ids,out,ci,hs,fs=ext.fused(scores,rows,mid,far,sm,sf,q,h,bh,aux,original,lk,64,mode,True)
            safe=ci.long();query=q[:,None,:]
            expected=hs.clone()
            if mode:expected-=bh[safe].float()
            if mode==2:expected+=((q[:,:dh]-q[:,:dh].half().float())[:,None,:]*h[safe].float()).sum(-1)
            expected+=((mid[safe].float()-127.5)*query[:,:,dh:dh+dm]).sum(-1)*sm[safe]
            expected+=((fu[safe].float()-7.5)*query[:,:,dh+dm:]).sum(-1)*sf[safe]
            expected+=aux[safe].float()
            assert torch.allclose(fs,expected,atol=2e-7,rtol=1e-5)
            at=expected.topk(10,dim=1).indices;assert torch.equal(ids,ci.gather(1,at))
            checks.append(dict(head=dh,mid=dm,far=df,mode=mode,max_score_error=float((fs-expected).abs().max())))
        # Largest archived nprobe: heap fits default shared memory; sentinel lists.
        ss=torch.full((1,2000*lk),-torch.inf,device='cuda');ii=torch.full((1,2000*lk),-1,device='cuda',dtype=torch.int32)
        ss[0,:lk]=scores[0,:lk];ii[0,:lk]=rows[0,:lk]
        ids,out,ci,hs,fs=ext.fused(ss,ii,mid,far,sm,sf,q[:1],h,bh,delta,original,lk,64,0,True)
        assert (ids>=0).all() and torch.isfinite(out).all()
    result=dict(status='pass',checks=checks,wmma_matches_fp16_operand_oracle=True,packed_uint4_low_high_order_verified=True,
        heap_top_c_2000_sentinels_passed=True,query_counts_cover_partial_32_tile=True,tf32=False,fp16_reduced_reduction=False)
    dump(OUT/'UNIT_TESTS.json',result);print(result,flush=True)

if __name__=='__main__':run()
