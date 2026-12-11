import argparse
from types import SimpleNamespace
import numpy as np
import torch
from .common import *
from .scanner import merge,Scanner
from .worker import beta_head
from baseline.stpq.equal_bit_offline.evaluate import topk

def run(device):
    configure();checks={};torch.manual_seed(100)
    # Prefix reuse must preserve local truncation and all ties exactly.
    s=torch.randint(-2,3,(7,3,12),device=device).float();i=torch.arange(36,device=device).reshape(1,3,12).expand(7,-1,-1)
    largest_s=[];largest_i=[]
    for cluster in range(3):
        ss,ii=topk(s[:,cluster],i[:,cluster],8);largest_s.append(ss);largest_i.append(ii)
    ss=torch.stack(largest_s,1).cpu().numpy();ii=torch.stack(largest_i,1).cpu().numpy()
    for k in (2,4,8):
        direct_s=[];direct_i=[]
        for cluster in range(3):
            a,b=topk(s[:,cluster],i[:,cluster],k);direct_s.append(a);direct_i.append(b)
        a,b=topk(torch.stack(direct_s,1).flatten(1),torch.stack(direct_i,1).flatten(1),10)
        aa,bb=merge(ss,ii,k,10,device)
        assert np.array_equal(aa,a.cpu().numpy()) and np.array_equal(bb,b.cpu().numpy())
    checks['max_local_k_prefix_and_tie_oracle']='pass'
    n,d,h=31,12,6
    centers=torch.randn(3,d,device=device,dtype=torch.float64);residual=torch.randn(n,d,device=device,dtype=torch.float64)
    transform=torch.linalg.qr(torch.randn(d,d,device=device,dtype=torch.float64))[0][:,:h]
    head=(residual@transform).half();labels=torch.arange(n,device=device)%3
    cr=(centers[labels]*residual).sum(1).cpu().numpy()
    beta=beta_head(cr,head,centers@transform,labels)
    direct=((centers[labels]*(residual-head.double()@transform.T)).sum(1)).half()
    assert torch.equal(beta,direct)
    q=torch.randn(n,d,device=device,dtype=torch.float64);rh=head.double()@transform.T
    exact_beta=(centers[labels]*(residual-rh)).sum(1)
    error=(q*rh).sum(1)+exact_beta-(q*residual).sum(1)
    assert torch.allclose(error,((q-centers[labels])*(rh-residual)).sum(1),atol=1e-12,rtol=1e-12)
    checks['beta_head_identity_actual_FP16_rounding']='pass'
    for ds in DATASETS:
        for cfg in select(ds):
            inv,storage=inventory(ds,cfg);assert storage['resident_bytes']==cfg['resident_bytes'] and storage['mem_ratio_vs_rabitq']<=1
            assert {r['name'] for r in inv}.issuperset({'beta_head_fp16','beta_total_fp16'})
    assert sum(len(select(ds))*2*len(budgets(ds)) for ds in DATASETS)==60
    checks['two_FP16_betas_equal_FP32_storage_and_60_point_grid']='pass'
    if device=='cuda':
        nq,n,d,nc=5,65,8,3
        labels=torch.arange(n,device=device)%nc;head=torch.randn(n,d,device=device).half();query=torch.randn(nq,d,device=device).half()
        beta=torch.randn(n,device=device).half();cs=torch.randn(nq,nc,device=device)
        scanner=Scanner.__new__(Scanner)
        scanner.ctx=SimpleNamespace(c=torch.zeros(nc,d,device=device),mapping=torch.arange(n,device=device),progress=lambda *a,**k:None)
        scanner.tc=nc;scanner.cs=cs;scanner.ranks=np.repeat(np.arange(nc)[:,None],nq,axis=1)
        scanner.order=torch.argsort(labels,stable=True).cpu().numpy();scanner.offset=np.r_[0,np.bincount(labels.cpu().numpy()).cumsum()]
        for on in (False,True):
            ss,ii=scanner.local_scan(head,query,beta if on else None,8)
            direct=query.double()@head.double().T+cs[:,labels].double()
            if on:direct+=beta.double()[None,:]
            for cluster in range(nc):
                ids=torch.where(labels==cluster)[0];_,expected=topk(direct[:,ids],ids.expand(nq,-1),8)
                assert np.array_equal(ii[:,cluster],expected.cpu().numpy())
        checks['stage1_beta_before_local_selection_FP64_oracle']='pass'
        q=torch.randn(nq,d,device=device);centers=torch.randn(nc,d,device=device)
        reps=[head[:,:4],head[:,4:]];cols=torch.eye(d,device=device);parts=[dict(lo=0,hi=4,bits=16,columns=cols[:,:4]),dict(lo=4,hi=8,bits=16,columns=cols[:,4:])]
        truth=q.double()@(head.double()+centers[labels].double()).T+beta.double()[None,:]
        _,gt=topk(truth,torch.arange(n,device=device).expand(nq,-1),10)
        ctx=SimpleNamespace(q=q,c=centers,d=d,labels=labels,inverse=torch.arange(n,device=device),gt=gt.cpu().numpy(),zeros=torch.empty(0,device=device,dtype=torch.long))
        scanner.ctx=ctx;scanner.zero_queries=np.zeros(nq,bool)
        result=scanner.rerank(parts,reps,beta,np.tile(np.arange(n),(nq,1)))
        assert result['final_recall10']==1 and result['stage1_recall10_in_R']==1
        checks['stage2_complete_representation_FP64_oracle']='pass'
        ctx.zeros=torch.tensor([64],device=device);scanner.zero_queries[0]=True
        result=scanner.finish(torch.full((nq,10),-1.,device=device),torch.arange(10,20,device=device).expand(nq,-1),0)
        assert np.array_equal(result[0],np.arange(10)) and (result[1:,0]==64).all()
        checks['zero_db_and_zero_query_merge']='pass'
    return dict(status='pass',device=device,checks=checks,torch_version=torch.__version__,
        tf32=torch.backends.cuda.matmul.allow_tf32,fp16_reduced_reduction=torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--device',choices=['cpu','cuda'],required=True);args=p.parse_args()
    result=run(args.device);dump(OUT/f'UNIT_TESTS_{args.device}.json',result);print(result)
