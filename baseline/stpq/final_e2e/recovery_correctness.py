"""Real routing at tc=2000: automatic fallback, PyTorch tail check, text controls."""
import torch
from .common import *
from .query import quality
from baseline.stpq import cuda_v2,baselines_cuda as controls

@torch.no_grad()
def main():
    configure();rows=[]
    for ds,d,dh,r,lk in [('LAION',512,256,128,32),('GIST',960,160,64,16),('COHERE',768,192,128,32),('OPENAI',1536,256,64,32)]:
        n=32000;k=2000;b=4;dt=d-dh
        idx=dict(head=(torch.randn(n,dh,device='cuda')*.05).half(),tail=torch.randint(-127,128,(n,dt),device='cuda',dtype=torch.int8),scales=torch.full((n,dt//32),.0003,device='cuda',dtype=torch.half),p=torch.eye(d,device='cuda'),centers=torch.zeros(k,d,device='cuda'),offsets=torch.arange(0,n+1,16,device='cuda',dtype=torch.int32),originals=torch.randperm(n,device='cuda').int(),dh=dh)
        q=torch.randn(b,d,device='cuda')*.05
        a,s,e=cuda_v2.search(idx,q,2000,r,lk,details=True)
        ai,si,ei=cuda_v2.search(idx,q,2000,r,lk,fused=False,details=True)
        assert torch.equal(a,ai) and torch.equal(s,si)
        assert torch.equal(e['candidates'],ei['candidates']) and torch.equal(e['head_scores'],ei['head_scores'])
        assert e['merge_backend']=='unfused_capacity_fallback'
        # Independent tensor tail calculation and stable ID tie handling.
        from baseline.stpq.decoupled_feasibility import select
        ci=e['candidates'].long();qr=q.half();decoded=(idx['tail'][ci].float()*idx['scales'][ci].float().repeat_interleave(32,-1)).half()
        ref=e['head_scores']+(decoded.float()*qr[:,None,dh:].float()).sum(-1)
        rs,ri=select(ref,idx['originals'][ci].long(),10)
        assert torch.equal(ri,a.long()) and float((rs-s).abs().max())<3e-5
        qa=quality(idx,q,ds,'ours')
        rows.append(dict(dataset=ds,top_c=2000,automatic_vs_explicit_bitwise=True,torch_tail_error=float((rs-s).abs().max()),fused_quality=qa))
        del idx,q,a,s,e,ai,si,ei,ci,qr,decoded,ref,rs,ri;clean()
    # COHERE pre-STPQ full-D RaBitQ is within the old 1024D limit.
    d=768;n=2048;k=32
    x=torch.nn.functional.normalize(torch.randn(n,d,device='cuda'),dim=1);c=x[:k].clone();l=(x@c.T).argmax(1);q=x[100:116].clone()
    idx,_=controls.build(x,c,l,'rabitq');idx['ds']='COHERE'
    ids,ss,_=controls.search(idx,q,k)
    qr=q.half()@idx['p'];bias=(qr.sum(1,keepdim=True)*127.5).half()
    ref=(qr.float()@idx['codes'].float().T-bias.float())*idx['scales'].float()[None]*idx['norms'].float()[None]+(q@c.T)[:,l[idx['originals'].long()]]
    ri=idx['originals'][ref.topk(10,1).indices]
    overlap=recall(ids.cpu().numpy(),ri.cpu().numpy());assert overlap>.995
    rows.append(dict(dataset='COHERE',kind='original_rabitq',dense_overlap=overlap))
    dump(OUT/'setup/RECOVERY_CORRECTNESS.json',dict(status='passed',checks=rows))
    print('PASS',len(rows),'checks',flush=True)
if __name__=='__main__':main()
