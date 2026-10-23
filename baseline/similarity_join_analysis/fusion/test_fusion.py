"""Untimed synthetic checks: local/final top10, ties, tails, empty clusters."""
import argparse
from functools import partial
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import torch
import integration_copy as integration
from baseline.query_kernels.routing import prepare
from baseline.query_kernels.layout import launch as reference
from baseline.similarity_join_analysis.fusion.ops import launch, capacity_per_query
from baseline.similarity_join_analysis.stages import replay, query_config


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--smoke',action='store_true')
    a=p.parse_args(); a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open('x') as f: f.write('{"status":"running"}\n')
    torch.manual_seed(100)
    rows=[]
    # nquery crosses warp/query-tile boundaries; large cluster tests warp top10 merge.
    for dim in ([256] if a.smoke else [128,256]):
        sizes=torch.tensor([0,1,9,15,16,17,31,32,33,67,111,64,1025],device='cuda')
        assignments=torch.repeat_interleave(torch.arange(13,device='cuda'),sizes)
        n=len(assignments)
        offsets=torch.cat([torch.zeros(1,device='cuda',dtype=torch.long),sizes.cumsum(0)]).int()
        for tied in ([True] if a.smoke else [False,True]):
            b=SimpleNamespace(torch=torch,integration=integration,dim=dim,
                assignments=assignments,ids=torch.randperm(n,device='cuda'),
                p=torch.eye(dim,device='cuda',dtype=torch.half),
                centers=(torch.randn(13,dim,device='cuda')*.03).half(),
                codes=torch.randint(0,256,(n,dim),device='cuda',dtype=torch.uint8),
                scales=(torch.rand(n,device='cuda')*.02).half(),norms=torch.rand(n,device='cuda').half())
            if tied: b.scales.zero_()
            for nq in ([33] if a.smoke else [1,33,96]):
                q=torch.randn(nq,dim,device='cuda')*.03
                qr=q.half(); bias=(qr.sum(1,keepdim=True)*127.5).half()
                for c in ([13] if a.smoke else [5,13]):
                    coarse,selected=(qr@b.centers.T).topk(c,dim=1)
                    qids,ranks,ptrs,clusters,sorted_scores=prepare(selected.int(),coarse.float(),13)
                    args=(b.codes,offsets,qr,qids,ranks,ptrs,clusters,b.scales,b.norms,bias,
                          sorted_scores,b.ids.int(),c,nq,10)
                    expected=reference('scan_v6_q32_alias',*args)
                    fused=launch(*args)
                    cap=capacity_per_query(sizes,c)
                    split=launch(*args,materialize=True,per_query_capacity=cap,debug=True)
                    torch.cuda.synchronize()
                    for result in [fused,split]:
                        assert all(torch.equal(v,w) for v,w in zip(expected,result[:2]))
                    assert int(split[3][-1])==int(sizes[selected.long()].sum())
                    assert int(split[3][-1])<=nq*cap
                    # Independent stable sort oracle on materialized candidate scores.
                    for task in range(len(qids)):
                        group=int(torch.searchsorted(ptrs[1:],torch.tensor(task,device='cuda'),right=True))
                        cluster=int(clusters[group]); size=int(sizes[cluster]); start=int(offsets[cluster])
                        off=int(split[3][group])+(task-int(ptrs[group]))*size
                        values=split[2][off:off+size]
                        order=torch.argsort(values,descending=True,stable=True)[:10]
                        qi,rank=int(qids[task]),int(ranks[task]); end=min(size,10)
                        assert torch.equal(split[0][qi,rank*10:rank*10+end],values[order])
                        assert torch.equal(split[1][qi,rank*10:rank*10+end],b.ids[start+order].int())
                    with query_config('scan_v6_q32_alias','histogram'):
                        prod=integration.full_pipeline_search_from_raw_queries(q,dim,b.p,b.centers,
                            b.codes,b.scales,b.norms,b.ids,b.assignments,c,10,13)
                    result=replay(b,q,c,'scan_v6_q32_alias','histogram',
                        scan_launcher=partial(launch,materialize=True,per_query_capacity=cap))
                    assert all(torch.equal(v,w) for v,w in zip(prod,result[:2]))
                    rows.append(dict(dim=dim,tied=tied,nquery=nq,top_c=c,local_and_final_exact=True,
                                     stable_sort_oracle=True,candidate_count=int(split[3][-1])))
    root=Path('/home/lwx')
    files=[*Path(__file__).parent.glob('*.py'),*Path(__file__).parent.glob('*.cu'),
           *Path(__file__).parent.glob('*.cpp'),root/'baseline/similarity_join_analysis/stages.py']
    a.output.write_text(json.dumps(dict(status='passed',count=len(rows),cases=rows,
        source_sha256={str(f.resolve().relative_to(root)):hashlib.sha256(f.read_bytes()).hexdigest() for f in files}),indent=2)+'\n')
    print('PASS',len(rows),'fusion contracts')


if __name__=='__main__': main()
