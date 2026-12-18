import torch
from .common import *
from .data import gpu
from .api import search
from baseline.stpq.equal_bit_p06.codec import pack,unpack
@torch.no_grad()
def main():
 configure();lock();results=[];torch.manual_seed(100)
 for d,d0,b0,b1 in [(512,256,9,8),(512,128,10,8),(768,224,10,8),(960,224,10,8),(96,32,9,8),(512,128,9,9)]:
  dh=32 if d==96 else 256;df=d-dh;n=517;k=7;nq=35
  c=torch.randn(k,d,device='cuda')*.01;q=torch.randn(nq,d,device='cuda')*.1
  u0=torch.randint(0,1<<b0,(n,d0),device='cuda',dtype=torch.int16);u1=torch.randint(0,1<<b1,(n,dh-d0),device='cuda',dtype=torch.int16);uf=torch.randint(0,128,(n,df),device='cuda',dtype=torch.int16)
  c0=pack(u0,b0);c1=pack(u1,b1) if dh>d0 else torch.empty((n,0),device='cuda',dtype=torch.uint8);cf=pack(uf,7)
  assert torch.equal(unpack(c0,b0,d0),u0) and torch.equal(unpack(cf,7,df),uf)
  s0=torch.rand(n,device='cuda')*.003;sm=torch.rand(n,device='cuda')*.003;sf=torch.rand(n,device='cuda')*.003
  h=torch.cat(((u0.float()-((1<<b0)-1)/2)*s0[:,None],(u1.float()-((1<<b1)-1)/2)*sm[:,None]),1).half();tail=(uf.float()-63.5)*sf[:,None]
  offsets=torch.tensor([0,1,18,100,100,253,400,n],device='cuda',dtype=torch.int32);labels=torch.repeat_interleave(torch.arange(k,device='cuda'),offsets[1:].long()-offsets[:-1].long())
  bh=torch.randn(n,device='cuda').half()*.01;bt=torch.randn(n,device='cuda').half()*.001
  idx=dict(code0=c0,mid=c1,far=cf,scale0=s0,scale_mid=sm,scale_far=sf,beta_head=bh,beta_aux=bt,centers=c,center_norms=c.square().sum(1),p=torch.eye(d,device='cuda'),dh=dh,offsets=offsets,originals=torch.arange(n,device='cuda',dtype=torch.int32),mapping=torch.arange(n,device='cuda'),zeros=torch.empty(0,device='cuda',dtype=torch.long),d0=d0,b0=b0,b1=b1)
  ex=torch.arange(nq,device='cuda',dtype=torch.int32)
  ids,score,e=search(idx,q,k,64,16,mode=2,details=True,exclude=ex)
  rows=e['local_rows'].long();safe=rows.clamp_min(0);pred=(q.half().float()[:,:dh,None,:] if False else q[:,:dh].half().float())
  expected=(pred[:,None,:]*h[safe].float()).sum(2)+(q[:,None,:]*c[labels[safe]]).sum(2)+bh[safe].float()
  mask=rows>=0;err=float((expected[mask]-e['local_scores'][mask]).abs().max());assert err<5e-5,(d,b0,err)
  assert not bool((rows==ex[:,None]).any());assert not bool((ids==ex[:,None]).any())
  ci=e['candidates'].long();safe=ci.clamp_min(0)
  # Corrected Stage 2 uses full precision dequantized head, not FP16 rounded head.
  fullhead=torch.cat(((u0.float()-((1<<b0)-1)/2)*s0[:,None],(u1.float()-((1<<b1)-1)/2)*sm[:,None]),1)
  ref=(q[:,:dh,None] if False else q[:,:dh])[:,None,:]*fullhead[safe]
  val=ref.sum(2)+(q[:,None,dh:]*tail[safe]).sum(2)+(q[:,None,:]*c[labels[safe]]).sum(2)+bt[safe].float()
  ferr=float((val[ci>=0]-e['rerank_scores'][ci>=0]).abs().max());assert ferr<1e-4,(d,b0,ferr)
  results.append(dict(d=d,d0=d0,b0=b0,b1=b1,stage1_max_error=err,stage2_max_error=ferr,self_exclusion=True))
 dump(OUT/'SMOKE.json',dict(status='PASS',cases=results));print(results,flush=True)
if __name__=='__main__':main()
