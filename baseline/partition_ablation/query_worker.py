"""Shared no-quantization FP16 kernel. Route changes only where explicitly requested."""
import argparse
import json
import time
import statistics
from types import SimpleNamespace
import numpy as np
import torch
import torch.nn.functional as F
from .common import ROOT,RUN,CACHE,dump,load_data


def build_fp16(x,c,l):
    from baseline.query_kernels.context import QueryIndexContext
    start=time.perf_counter()
    ids=l.argsort();dim=(x.shape[1]+63)//64*64
    raw=F.pad(x.half(),(0,dim-x.shape[1]))[ids].contiguous()
    centers=F.pad(c.half(),(0,dim-c.shape[1])).contiguous()
    # T2I accepted path has no static context; do not prepare unused context.
    b=SimpleNamespace(dim=dim,raw=raw,raw_centers=centers,centers=centers,
        ids=ids,assignments=l,dummy=torch.empty(0,device=x.device,dtype=torch.float16))
    torch.cuda.synchronize()
    return b,time.perf_counter()-start


def query(b,q,top_c,route,details=False):
    from baseline.query_quantization_ablation.pipeline import operands,metadata,scan
    from baseline.query_kernels.routing import prepare
    qr=operands(b,q,'fp16')
    score=qr@b.raw_centers.T
    if route=='l2':
        # Query norm is constant across centers. Norm calculation is timed.
        score=2*score.float()-b.raw_centers.float().square().sum(1)[None,:]
    values,clusters=score.topk(top_c,dim=1)
    clusters,values=clusters.int(),values.float()
    offsets,ids=metadata(b,False)
    tasks=prepare(clusters,values,len(b.centers))
    scores,neighbors=scan(b,'fp16','scan_v6_q32_alias',qr,offsets,ids,tasks,top_c,b.dummy)
    scores,indices=scores.topk(10,dim=1);neighbors=neighbors.gather(1,indices)
    return (neighbors,scores,clusters) if details else (neighbors,scores)


def measure(fn):
    for _ in range(2):value=fn()
    groups=[]
    for _ in range(3):
        torch.cuda.synchronize();start=time.perf_counter()
        for _ in range(3):value=fn()
        torch.cuda.synchronize();groups.append((time.perf_counter()-start)/3)
    return value,groups


def smoke():
    from baseline.query_quantization_ablation.validate import oracle
    torch.manual_seed(100)
    x=F.normalize(torch.randn(521,200,device='cuda'),dim=1)
    c=x[:17];l=torch.arange(521,device='cuda')%15
    b,_=build_fp16(x,c,l);q=x[31:38]
    records=[]
    for route in ('ip','l2'):
        for top_c in (3,17):
            ids,scores,clusters=query(b,q,top_c,route,True)
            records.append(dict(route=route,top_c=top_c,**oracle(b,q,ids,scores,clusters)))
    dump(RUN/'SMOKE_QUERY.json',dict(status='passed',records=records))


def main():
    p=argparse.ArgumentParser();p.add_argument('--method',choices=['ordinary','spherical','anisotropic','balanced']);p.add_argument('--smoke',action='store_true');a=p.parse_args()
    torch.set_grad_enabled(False);torch.set_num_threads(8);torch.backends.cuda.matmul.allow_tf32=False
    if a.smoke:smoke();return
    assert a.method
    out=RUN/f'{a.method}_query.json';assert not out.exists()
    x,q,gt,_,data=load_data();z=np.load(CACHE/f'{a.method}_0.npz')
    gx,gq,gg,centers,labels=[torch.from_numpy(v).cuda() for v in (x,q,gt,z['centers'],z['labels'])]
    b,prep=build_fp16(gx,centers,labels)
    counts=torch.bincount(labels,minlength=2000)
    hist=json.loads((ROOT/'V100/index_build_optimization/20260922/T2I.json').read_text())['methods']['cuda_cached_fused']['measurements']
    r=dict(status='running',method=a.method,input=data,query_partition_repeat=0,
           fp16_layout_preparation_s=prep,full=[],validation=[],routing_note='ip main; l2 supplementary for ordinary/balanced')
    dump(out,r)
    from baseline.query_quantization_ablation.validate import oracle
    routes=('ip','l2') if a.method in ('ordinary','balanced') else ('ip',)
    for batch in (1000,10000):
        qq=gq[:batch];ggt=gg[:batch].long()
        budgets=sorted({v['top_c'] for v in hist if v['batch_size']==batch})
        assert len(budgets)==25
        for route in routes:
            ids,scores,clusters=query(b,qq[:3],budgets[0],route,True)
            r['validation'].append(dict(batch=batch,route=route,**oracle(b,qq[:3],ids,scores,clusters)))
            for c in budgets:
                (ids,scores),groups=measure(lambda:query(b,qq,c,route))
                repeated=False
                if statistics.stdev(groups)/statistics.mean(groups)>.05:
                    _,extra=measure(lambda:query(b,qq,c,route));groups+=extra;repeated=True
                assert torch.isfinite(scores).all() and (ids>=0).all() and (ids<len(x)).all()
                sort=ids.sort(1).values;assert (sort[:,1:]!=sort[:,:-1]).all()
                recall=float((ids[:,:,None]==ggt[:,None,:10]).any(2).float().mean())
                _,_,clusters=query(b,qq,c,route,True)
                mask=torch.zeros(batch,2000,device='cuda',dtype=torch.bool).scatter_(1,clusters.long(),True)
                coverage=float(mask.gather(1,labels[ggt[:,:10]]).float().mean())
                scans=counts[clusters.long()].sum(1).float()
                r['full'].append(dict(batch=batch,route=route,top_c=c,groups_s=groups,
                    qps=batch/statistics.mean(groups),recall=recall,candidate_coverage=coverage,
                    scanned_mean=float(scans.mean()),scanned_p95=float(torch.quantile(scans,.95)),
                    noisy_point_repeated=repeated))
                dump(out,r);print(a.method,batch,route,c,recall,flush=True)
    r['status']='complete';dump(out,r)


if __name__=='__main__':main()
