"""Independent FP16 oracle and untouched-production RaBitQ regression."""
import argparse
from pathlib import Path
import torch
import torch.nn.functional as F
from baseline.rabitq_comparison.common import dump
from .pipeline import build,query,original,backend


def oracle(b,q,ids,scores,clusters):
    """Check each returned score and top10 boundary, accepting equal-score ties."""
    qr=F.pad(q.half(),(0,b.dim-q.shape[1])).float()
    errors=[]; missed=[]
    for j in range(len(q)):
        pos=torch.nonzero(torch.isin(b.assignments[b.ids],clusters[j].long())).flatten()
        candidates=b.raw[pos].float()
        exact=candidates@qr[j]
        threshold=exact.topk(10).values[-1]
        inv=torch.empty_like(b.ids);inv[b.ids]=torch.arange(len(b.ids),device='cuda')
        returned=(b.raw[inv[ids[j].long()]].float()*qr[j]).sum(1)
        errors.append(float((returned-scores[j]).abs().max()))
        missed.append(float((threshold-returned.min()).clamp_min(0)))
        assert torch.isin(ids[j].long(),b.ids[pos]).all()
    assert max(errors)<3e-6,(max(errors),max(missed))
    assert max(missed)<3e-6,(max(errors),max(missed))
    return dict(max_score_error=max(errors),max_top10_boundary_loss=max(missed),oracle='FP32 dot of FP16 inputs; tie-aware')


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    torch.set_num_threads(8);torch.set_grad_enabled(False);torch.backends.cuda.matmul.allow_tf32=False
    rows=[]
    for d in (128,200):
        torch.manual_seed(100)
        x=F.normalize(torch.randn(521,d,device='cuda'),dim=1)
        centers=F.normalize(torch.randn(17,d,device='cuda'),dim=1)
        labels=torch.arange(len(x),device='cuda')%15 # two empty clusters, 34/35-vector tails
        b=build(x,centers,labels)
        for batch in (1000,10000):
            name='SIFT' if d==128 else 'T2I';v=backend(name,batch)
            q=F.normalize(torch.randn(67,d,device='cuda'),dim=1) # q32/q64 tails
            for c in (3,17):
                for cached in (False,True):
                    ids,scores,clusters=query(b,q,'fp16',v,c,cached,details=True)
                    row=dict(d=d,backend=v,c=c,cached=cached,**oracle(b,q,ids,scores,clusters))
                    qi,qs=query(b,q,'quantized',v,c,cached)
                    oi,os=original(b,q,v,c,cached)
                    assert torch.equal(qi,oi) and torch.equal(qs,os)
                    row['quantized_production_equal']=True;rows.append(row)
        # Exact tie case, including empty clusters and a cluster shorter than k.
        b.raw.fill_(0)
        b.assignments[:5]=16 # context deliberately not used after mutation
        b.ids=torch.argsort(b.assignments);b.raw=b.raw[b.ids]
        ids,scores,clusters=query(b,q,'fp16',v,17,False,details=True)
        assert (scores==0).all() and (ids>=0).all()
        assert (ids.sort(1).values[:,1:]!=ids.sort(1).values[:,:-1]).all()
    dump(a.output,dict(status='passed',tests=rows,count=len(rows),ties_and_short_cluster=True))
    print('CORRECTNESS PASSED',len(rows),flush=True)


if __name__=='__main__':main()
