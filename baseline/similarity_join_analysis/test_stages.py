"""Untimed synthetic contract tests for the diagnostic stage replay."""
import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import torch
import integration_copy as integration
from baseline.query_kernels.context import QueryIndexContext
from baseline.similarity_join_analysis.stages import replay, query_config, STAGES


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with a.output.open('x') as f:
        f.write('{"status":"running"}\n')
    torch.manual_seed(100)
    torch.backends.cuda.matmul.allow_tf32 = False
    rows = []
    for dim, backends in [(128, ['scan_v9_q32_t64', 'scan_v8_q64_prefetch']),
                          (256, ['scan_v6_q32_alias'])]:
        sizes = torch.tensor([0,1,9,15,16,17,31,32,33,67,111,64,65], device='cuda')
        assignments = torch.repeat_interleave(torch.arange(13, device='cuda'), sizes)
        n = assignments.numel()
        b = SimpleNamespace(torch=torch, integration=integration, dim=dim,
            assignments=assignments, ids=torch.randperm(n, device='cuda'),
            p=torch.eye(dim, device='cuda', dtype=torch.half),
            centers=(torch.randn(13,dim,device='cuda')*.03).half(),
            codes=torch.randint(0,256,(n,dim),device='cuda',dtype=torch.uint8),
            scales=(torch.rand(n,device='cuda')*.02).half(), norms=torch.rand(n,device='cuda').half())
        q = torch.randn(96,dim,device='cuda')*.03
        ctx = QueryIndexContext(b.assignments,b.ids,13)
        for backend in backends:
            for cached in [False,True]:
                for c in [5,13]:
                    context = ctx if cached else None
                    def production(qv):
                        return integration.full_pipeline_search_from_raw_queries(qv,dim,b.p,b.centers,
                            b.codes,b.scales,b.norms,b.ids,b.assignments,c,10,13,context)
                    with query_config('reference','reference'):
                        original = production(q)
                    for routing in ['reference','histogram']:
                        with query_config(backend,routing):
                            expected = production(q)
                            assert all(torch.equal(x,y) for x,y in zip(expected,original))
                            ev = [torch.cuda.Event(enable_timing=True) for _ in range(len(STAGES)+1)]
                            got = replay(b,q,c,backend,routing,context,events=ev,metadata=True)
                            torch.cuda.synchronize()
                            assert all(torch.equal(x,y) for x,y in zip(expected,got[:2]))
                            work = got[2]
                            assert sum(work['queries_per_cluster']) == len(q)*c
                            assert sum(work['scanned_vectors_per_query']) == work['useful_dot_products']
                            chunks = [production(q[s:s+32]) for s in range(0,len(q),32)]
                            assert all(torch.equal(torch.cat([v[k] for v in chunks]),expected[k]) for k in [0,1])
                            rows.append(dict(dim=dim,backend=backend,routing=routing,context=cached,
                                             top_c=c,ids_scores_equal=True,batch_partition_equal=True))
    root=Path('/home/lwx')
    sources=[Path(__file__),root/'baseline/similarity_join_analysis/stages.py',root/'integration_copy.py',
             *sorted((root/'baseline/query_kernels').glob('*.py')),*sorted((root/'baseline/query_kernels').glob('*.cu')),
             *sorted((root/'baseline/query_kernels').glob('*.cpp'))]
    a.output.write_text(json.dumps(dict(status='passed',count=len(rows),cases=rows,
        source_sha256={str(f.resolve().relative_to(root)):hashlib.sha256(f.read_bytes()).hexdigest() for f in sources}),indent=2)+'\n')
    print('PASS',len(rows),'synthetic stage/production/batch partition contracts')


if __name__ == '__main__':
    main()
