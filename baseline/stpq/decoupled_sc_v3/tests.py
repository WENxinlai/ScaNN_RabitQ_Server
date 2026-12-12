"""GPU scalar oracles for 10/8/7-bit layouts, partial tiles and R=256."""
import torch
from .common import *
from .api import extension
from baseline.query_kernels.routing import prepare
from baseline.stpq.equal_bit_p06.codec import pack,unpack

@torch.no_grad()
def decoded(idx,rows):
    safe=rows.long()
    return torch.cat([(unpack(idx[k][safe.flatten()],b,d).reshape(*safe.shape,d).float()-(2**b-1)/2)*idx[s][safe][...,None]
        for k,s,b,d in [('code0','scale0',10,128),('mid','scale_mid',8,128)]],-1)

@torch.no_grad()
def score_oracle(idx,qr,ci,hs,mode):
    safe=ci.long().clamp_min(0);qq=qr[:,None,:];result=hs.clone()
    if mode:result-=idx['beta_head'][safe].float()
    if mode==2:
        hf=decoded(idx,safe);hh=hf.half().float();qf=qq[:,:,:256];qh=qf.half().float()
        result+=((qf-qh)*hh+qf*(hf-hh)).sum(-1)
    u=unpack(idx['far'][safe.flatten()],7,256).reshape(*safe.shape,256).float()-63.5
    result+=(u*qq[:,:,256:]).sum(-1)*idx['scale_far'][safe]
    result+=idx['beta_aux'][safe].float()
    return result.masked_fill(ci<0,-torch.inf)

@torch.no_grad()
def run():
    configure();torch.manual_seed(100);ext=extension();checks=[]
    n,nq,nc,lk=401,35,9,32
    idx={};codes=[]
    for key,scale,b,d in [('code0','scale0',10,128),('mid','scale_mid',8,128),('far','scale_far',7,256)]:
        u=torch.randint(0,2**b,(n,d),device='cuda',dtype=torch.int16);idx[key]=pack(u,b);idx[scale]=torch.rand(n,device='cuda')*.0002
        assert torch.equal(unpack(idx[key],b,d),u);codes.append(b)
    q=torch.randn(nq,512,device='cuda')*.03;idx['beta_head']=(torch.randn(n,device='cuda')*.01).half()
    bt=(torch.randn(n,device='cuda')*.0001).half();delta=(bt.float()-idx['beta_head'].float()).half()
    offsets=torch.linspace(0,n,nc+1,device='cuda').int();original=torch.arange(n,device='cuda',dtype=torch.int32)
    cl=torch.arange(nc,device='cuda',dtype=torch.int32).expand(nq,-1).contiguous();coarse=torch.randn(nq,nc,device='cuda')*.01
    qi,rank,ptr,_,cs=prepare(cl,coarse,nc);head=decoded(idx,torch.arange(n,device='cuda')).half()
    full=q[:,:256].half().float()@head.float().T
    for on in (True,False):
        scores,rows=ext.stage1(idx['code0'],idx['mid'],idx['scale0'],idx['scale_mid'],q[:,:256].half().contiguous(),offsets,qi,rank,ptr,cs,idx['beta_head'],nc,lk,on)
        for c in range(nc):
            lo,hi=int(offsets[c]),int(offsets[c+1]);v=full[:,lo:hi]+coarse[:,c,None]
            if on:v+=idx['beta_head'][lo:hi].float()[None,:]
            ref,ix=v.topk(lk,dim=1)
            assert torch.equal(rows[:,c*lk:(c+1)*lk].long(),ix+lo)
            assert torch.allclose(scores[:,c*lk:(c+1)*lk],ref,atol=2e-7,rtol=1e-5)
        if not on:continue
        for r in (128,256):
            for mode,aux in ((0,delta),(1,bt),(2,bt)):
                idx['beta_aux']=aux
                ids,out,ci,hs,fs=ext.fused(scores,rows,idx['code0'],idx['mid'],idx['far'],idx['scale0'],idx['scale_mid'],idx['scale_far'],q,idx['beta_head'],aux,original,lk,r,mode,True)
                expected=score_oracle(idx,q,ci,hs,mode)
                assert torch.allclose(fs,expected,atol=2e-7,rtol=1e-5)
                assert torch.equal(ids,ci.gather(1,expected.topk(10,dim=1).indices))
                checks.append(dict(R=r,mode=mode,max_score_error=float((fs-expected).abs().max())))
        for tc in (4,2000):
            ss=torch.full((1,tc*lk),-torch.inf,device='cuda');ii=torch.full((1,tc*lk),-1,device='cuda',dtype=torch.int32)
            ss[0,:lk]=scores[0,:lk];ii[0,:lk]=rows[0,:lk]
            ids,out,ci,hs,fs=ext.fused(ss,ii,idx['code0'],idx['mid'],idx['far'],idx['scale0'],idx['scale_mid'],idx['scale_far'],q[:1],idx['beta_head'],delta,original,lk,256,0,True)
            assert (ids>=0).all() and torch.isfinite(out).all() and (ci[:,lk:]==-1).all() and torch.isneginf(fs[:,lk:]).all()
    result=dict(status='pass',checks=checks,pack_unpack_bits=codes,wmma_matches_decoded_FP16_oracle=True,
        R256_debug_all_entries=True,heap_top_c_2000_and_insufficient_candidates_passed=True,partial_query_and_candidate_tiles=True,tf32=False,fp16_reduced_reduction=False)
    dump(OUT/'UNIT_TESTS.json',result);print(result,flush=True)
if __name__=='__main__':run()
