"""Small integration checks only; no formal performance claims."""
import json
import torch
from .trainer import Config,fit
from .bench_partition import evaluate
from .bench_solvers import OUT,dump


@torch.no_grad()
def main():
    torch.set_num_threads(4);torch.manual_seed(123)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction=False
    x=torch.nn.functional.normalize(torch.randn(2048,128,device='cuda'),dim=1)
    q=torch.nn.functional.normalize(torch.randn(32,128,device='cuda'),dim=1)
    gt=(q@x.T).topk(10,dim=1).indices
    rows=[]
    for method in ('ordinary','spherical','full_scann','two_stage'):
        cfg=Config(k=16,method=method,max_iters=3,warm=2,refine=2,frac=.5 if method=='two_stage' else 1.)
        z=fit(x,cfg);c,labels=z['centers'],z['labels']
        sq=x.square().sum(1,keepdim=True);dots=x@c.T
        eta=torch.ones_like(sq) if method in ('ordinary','spherical') else (.1**2/sq)/((1-.1**2/sq)/127)
        losses=sq+c.square().sum(1)[None]-2*dots+(eta-1)*(sq-dots).square()/sq
        assert torch.equal(labels,losses.argmin(1)), method
        assert sorted(z['order'].cpu().tolist())==list(range(len(x)))
        assert int(z['offsets'][-1])==len(x) and torch.isfinite(c).all()
        quality,_,_=evaluate(x,q,gt,c,labels,[32],top_cs=(2,4,16))
        assert quality[-1]['candidate_coverage_at10']==1
        # Independent all-vector FP16-dot reference for the all-cluster case.
        from baseline.stpq.baselines_cuda import build
        from baseline.stpq.cuda_v2 import full_search
        idx,_=build(x,c,labels,'fp16');got,ss,_=full_search(idx,q,16)
        ref=(q.half().float()@x.half().float().T)
        vals,ids=ref.topk(10,dim=1)
        assert torch.equal(got.sort(1).values,ids.sort(1).values)
        assert torch.allclose(ss,vals,atol=1e-6,rtol=1e-6)
        rows.append(dict(method=method,final_labels_match=True,fp16_all_scan_ids_match=True,
                         iterations=len(z['metadata']['history']),quality=quality))
    dump(OUT/'correctness/TRAINER.json',dict(passed=True,tests=rows))
    print(json.dumps(rows,indent=2))


if __name__=='__main__':main()
