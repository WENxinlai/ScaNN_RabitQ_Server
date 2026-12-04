"""Numerical gates, including ties, empty lists, partial tiles and full-D tiling."""
import sys,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'baseline/stpq')]
import torch
import cuda_v2 as v2
import decoupled as v1
from baseline.query_kernels.routing import prepare
from decoupled_feasibility import select
@torch.no_grad()
def run():
 torch.manual_seed(100);torch.backends.cuda.matmul.allow_tf32=False
 ext=v2.extension();rows=[]
 for dh,dt in [(64,64),(160,800),(256,256)]:
  n=401;nq=35;k=16;tc=16
  h=(torch.randn(n,dh,device='cuda')*.1).half();q=(torch.randn(nq,dh+dt,device='cuda')*.1).half()
  offsets=torch.tensor([0,0,1,18]+[18]*12+[n],dtype=torch.int32,device='cuda')
  orig=torch.arange(n,device='cuda',dtype=torch.int32);cs=torch.randn(nq,k,device='cuda')*.01
  vals,cl=cs.topk(tc,1);qi,ra,ptr,_,co=prepare(cl.int(),vals,k)
  tail=torch.randint(-127,128,(n,dt),device='cuda',dtype=torch.int8);sc=torch.full((n,dt//32),.001,device='cuda').half()
  for lk in (12,16,32,64,128):
   ss,ii=ext.stage1(h,q[:,:dh].contiguous(),offsets,qi,ra,ptr,co,tc,lk)
   for r in (64,96,128):
    hs,ci=v1.merge(ss,ii,orig,r);ref,rs=v1.extension().stage2(tail,sc,q,ci,hs,orig,dh)
    out,os,di,ds=ext.fused(ss,ii,tail,sc,q,orig,dh,lk,r,True)
    assert torch.equal(di,ci) and torch.equal(ds,hs),'merge differs'
    assert torch.equal(out,ref) and torch.equal(os,rs),'rerank differs'
    # Independent PyTorch decode/score, with invalid slots masked.
    dec=(tail[ci.clamp_min(0).long()].float()*sc[ci.clamp_min(0).long()].float().repeat_interleave(32,-1)).half()
    ts=(dec.float()*q[:,None,dh:].float()).sum(-1)+hs;ts.masked_fill_(ci<0,-torch.inf)
    vs,vi=select(ts,ci.long(),10)
    assert torch.equal(vi,out.long()) and torch.allclose(vs,os,atol=1e-5,rtol=0)
    rows.append(dict(dh=dh,dt=dt,local_k=lk,R=r,merge_exact=True,final_exact=True,torch_ids_exact=True))
  # Same fp32 dot product with both inputs tiled, not full-D shared queries.
  x=(torch.randn(n,dh+dt,device='cuda')*.1).half()
  fs,fi=ext.full_tiled(x,q,offsets,qi,ra,ptr,tc)
  scores,ids=v1.merge(fs,fi,orig,10);ref_s,ref_i=select(q.float()@x.float().T,orig.long()[None].expand(nq,-1),10)
  assert torch.equal(ids.long(),ref_i) and torch.allclose(scores,ref_s,atol=2e-5,rtol=0)
 # Explicit equal/negative scores and exhausted lists with original-ID tie rule.
 ls=torch.tensor([[1.,0.,-torch.inf,1.,0.,-torch.inf]*8],device='cuda');li=torch.tensor([[0,2,-1,1,3,-1]*8],device='cuda',dtype=torch.int32)
 # Use unique lists with ties rather than repeated candidate IDs.
 li=torch.arange(48,device='cuda',dtype=torch.int32).reshape(1,-1);orig=torch.arange(48,device='cuda',dtype=torch.int32)
 tail=torch.zeros((48,32),device='cuda',dtype=torch.int8);sc=torch.ones((48,1),device='cuda',dtype=torch.half);q=torch.ones((1,48),device='cuda',dtype=torch.half)
 hs,ci=v1.merge(ls,li,orig,32);out,os,di,ds=ext.fused(ls,li,tail,sc,q,orig,16,3,32,True)
 assert torch.equal(di,ci) and torch.equal(ds,hs)
 dest=ROOT/'V100/stpq/cuda_v2';dest.mkdir(parents=True,exist_ok=True)
 (dest/'SMOKE_CORRECTNESS.json').write_text(json.dumps(dict(passed=True,rows=rows,full_fp16_tiled_passed=True,ties_passed=True),indent=2));print('PASS',len(rows))
if __name__=='__main__':run()
