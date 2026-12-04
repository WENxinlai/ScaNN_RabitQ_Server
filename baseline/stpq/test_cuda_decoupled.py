"""Small independent scalar/tensor oracle; no performance measurements."""
import sys,json
from pathlib import Path
P=Path(__file__).resolve();sys.path[:0]=[str(P.parent),str(P.parents[2])]
import torch
from decoupled import extension,merge
from baseline.query_kernels.routing import prepare
from decoupled_feasibility import select

def run():
    torch.manual_seed(100);torch.backends.cuda.matmul.allow_tf32=False
    rows=[];ext=extension()
    for dh,dt in [(64,64),(160,800),(256,256)]:
        n=301;nq=35;k=4;tc=4
        h=(torch.randn(n,dh,device='cuda')*.1).half();q=(torch.randn(nq,dh+dt,device='cuda')*.1).half()
        offsets=torch.tensor([0,0,1,18,n],dtype=torch.int32,device='cuda')
        orig=torch.arange(n,device='cuda',dtype=torch.int32)
        cs=torch.randn(nq,k,device='cuda')*.01
        vals,cl=cs.topk(tc,1);qi,ra,ptr,_,co=prepare(cl.int(),vals,k)
        tail=torch.randint(-127,128,(n,dt),device='cuda',dtype=torch.int8);sc=torch.full((n,dt//32),.001,device='cuda').half()
        for lk in (16,32,64,128):
            s,ids=ext.stage1(h,q[:,:dh].contiguous(),offsets,qi,ra,ptr,co,tc,lk)
            ref_s=torch.full_like(s,-torch.inf);ref_i=torch.full_like(ids,-1)
            for j in range(nq):
                for rank,c in enumerate(cl[j].tolist()):
                    a,b=offsets[c:c+2].tolist()
                    if b>a:
                        v=q[j,:dh].float()@h[a:b].float().T+cs[j,c]
                        vs,vi=select(v[None],torch.arange(a,b,device='cuda')[None],lk)
                        ref_s[j,rank*lk:(rank+1)*lk]=vs[0];ref_i[j,rank*lk:(rank+1)*lk]=vi[0]
            valid=ids>=0;err=float((s[valid]-ref_s[valid]).abs().max())
            assert torch.equal(ids,ref_i),(dh,lk,'local IDs')
            assert err<1e-5,(dh,lk,err)
            r=min(64,tc*lk);hs,cand=merge(s,ids,orig,r)
            expect_s,expect_i=select(s,ids.long(),r)
            assert torch.equal(cand.long(),expect_i),'merge'
            out,score=ext.stage2(tail,sc,q,cand,hs,orig,dh)
            dec=(tail[cand.long()].float()*sc[cand.long()].float().repeat_interleave(32,dim=-1)).half()
            rs=(dec.float()*q[:,None,dh:].float()).sum(-1)+hs
            es,ei=select(rs,cand.long(),10)
            assert torch.equal(out.long(),ei),'rerank'
            re=float((score-es).abs().max());assert re<1e-5
            rows.append(dict(dh=dh,dt=dt,local_k=lk,local_score_max_error=err,rerank_max_error=re,ids_equal=True))
    # Stable ties, invalids and signed scores.
    s=torch.tensor([[0.,0.,-1.,1.,-torch.inf]],device='cuda');ids=torch.tensor([[2,1,0,3,-1]],device='cuda',dtype=torch.int32)
    _,ci=merge(s,ids,torch.arange(4,device='cuda',dtype=torch.int32),4);assert ci.tolist()==[[3,1,2,0]]
    dest=P.parents[2]/'V100/stpq/cuda_v1';dest.mkdir(parents=True,exist_ok=True)
    (dest/'SMOKE_CORRECTNESS.json').write_text(json.dumps(rows,indent=2));print('PASS',rows,flush=True)
if __name__=='__main__':run()
