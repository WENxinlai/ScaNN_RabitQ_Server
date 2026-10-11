"""Untimed routing coverage, repeated scatter, ties and actual search integration."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import torch
import integration_copy as ref
from baseline.query_kernels.routing import prepare,extension
from baseline.query_kernels.context import QueryIndexContext
from baseline.query_kernels.layout import extension as layout_extension
from baseline.query_kernels.prefetch import extension as prefetch_extension
from baseline.query_kernels.prefetch128 import extension as prefetch128_extension

p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--focus',action='store_true');a=p.parse_args()
torch.manual_seed(100);extension();layout_extension();prefetch_extension();prefetch128_extension();rows=[]

def check(nq,nc,k):
    ids=torch.rand(nq,nc,device='cuda').argsort(1)[:,:k].int().contiguous()
    scores=torch.randn(nq,k,device='cuda')
    for repeat in range(3):
        q,r,ptr,clusters,s=prepare(ids,scores,nc)
        positions=q.long()*k+r.long()
        assert torch.equal(positions.sort().values,torch.arange(nq*k,device='cuda'))
        assert torch.equal(clusters,torch.arange(nc,device='cuda',dtype=torch.int32))
        counts=ptr[1:]-ptr[:-1]
        assert int(ptr[0])==0 and int(ptr[-1])==nq*k
        assert torch.equal(counts.long(),torch.bincount(ids.flatten().long(),minlength=nc))
        owners=torch.repeat_interleave(clusters,counts.long())
        assert torch.equal(owners,ids.flatten()[positions]) and torch.equal(s,scores.flatten()[positions])
    rows.append(dict(nq=nq,nc=nc,k=k,coverage_score_mapping=True,repeats=3))

cases=[(10000,2000,20),(10000,2000,512),(10000,2000,1024)]
if a.focus:cases=[(17,13,7),(33,2000,20)]
for case in cases:check(*case)
for dim,backend in [(128,'scan_v8_q64_prefetch'),(256,'scan_v6_q32_alias'),(512,'scan_v7_q32_prefetch')]:
    for nq in ([65] if a.focus else [1,33,65,137]):
        nc=13
        sizes=torch.tensor([0,1,9,15,16,17,31,32,33,67,111,512,513],device='cuda')
        assignments=torch.repeat_interleave(torch.arange(nc,device='cuda'),sizes)
        n=assignments.numel();original=torch.randperm(n,device='cuda')
        ctx=QueryIndexContext(assignments,original,nc)
        codes=torch.randint(0,256,(n,dim),device='cuda',dtype=torch.uint8)
        queries=(torch.randn(nq,dim,device='cuda')*.03).half()
        scales=(torch.rand(n,device='cuda')*.02).half();norms=torch.rand(n,device='cuda').half()
        bias=(queries.sum(1)*127.5).half()
        ids=torch.rand(nq,nc,device='cuda').argsort(1).int();scores=torch.randn(nq,nc,device='cuda')*.1
        args=(queries,codes,ids,scores,scales,norms,bias,original,assignments)
        for tie in [False,True]:
            if tie:codes.fill_(128);queries.zero_();bias.zero_();scores.zero_()
            os.environ['RABITQ_QUERY_BACKEND']='reference';os.environ['RABITQ_QUERY_ROUTING']='reference'
            expected=ref.optimized_search(*args,num_clusters=nc,k=10)
            for context in [None,ctx]:
                os.environ['RABITQ_QUERY_BACKEND']=backend;os.environ['RABITQ_QUERY_ROUTING']='histogram'
                for repeat in range(3):
                    got=ref.optimized_search(*args,num_clusters=nc,k=10,query_context=context)
                    assert all(torch.equal(x,y) for x,y in zip(expected,got))
                rows.append(dict(dim=dim,backend=backend,nq=nq,ties=tie,context=context is not None,raw_ids_scores_equal=True,repeats=3))
        stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            cloned=list(args);cloned[0]=queries.clone()
            got=ref.optimized_search(*cloned,num_clusters=nc,k=10,query_context=ctx)
        stream.synchronize();assert all(torch.equal(x,y) for x,y in zip(expected,got))
        rows.append(dict(dim=dim,backend=backend,nq=nq,nondefault_stream=True))
for env in ['RABITQ_QUERY_BACKEND','RABITQ_QUERY_ROUTING']:os.environ.pop(env,None)
root=Path('/home/lwx');sources=[Path(__file__).resolve(),root/'integration_copy.py',*sorted((root/'baseline/query_kernels').glob('*.py')),*sorted((root/'baseline/query_kernels').glob('*.cu')),*sorted((root/'baseline/query_kernels').glob('*.cpp'))]
a.output.write_text(json.dumps(dict(status='passed',count=len(rows),cases=rows,source_sha256={str(f.relative_to(root)):hashlib.sha256(f.read_bytes()).hexdigest() for f in sources}),indent=2)+'\n')
print('PASS',len(rows),'routing and integrated search cases')
