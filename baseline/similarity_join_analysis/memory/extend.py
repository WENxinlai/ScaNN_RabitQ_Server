"""Approved LAION/SIFT storage plus build/query allocation peaks; no QPS sweep."""
import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import subprocess
import threading
from types import SimpleNamespace

import numpy as np

from .run import ROOT, Ours, Cagra, assert_exclusive, digest, dataset, state, recall, write_json
from .accounting import TorchAccounting, torch_inventory
from baseline.similarity_join_analysis.stages import query_config
from profile_query_pipeline import monitor, fingerprint_tensor


CONFIG={
    'SIFT':{1000:('scan_v9_q32_t64',40,True),10000:('scan_v8_q64_prefetch',32,True)},
    'LAION':{1000:('scan_v7_q32_prefetch',176,True),10000:('scan_v7_q32_prefetch',180,False)},
}


def historical_cagra(ds,batch):
    path=ROOT/'V100/anns_confirmed'/('SIFT/cagra_repeat.json' if ds=='SIFT' else 'LAION/run_20260914_recovery/cagra.json')
    d=json.loads(path.read_text())
    row=max((r for r in d['measurements'] if r['batch_size']==batch and r['recall_at_10']>=.95 and r.get('valid',True)),key=lambda r:r['qps'])
    return dict(source=str(path.relative_to(ROOT)),source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),historical=row)


class OursExtended(Ours):
    def __init__(self,x,ds):
        import torch
        from benchmark_similarity_join import OursBackend
        torch.set_grad_enabled(False)
        hist=json.loads((ROOT/f'V100/index_build_optimization/20260922/{ds}.json').read_text())['methods']['cuda_cached_fused']
        self.b=OursBackend(x,SimpleNamespace(seed=100,clusters=2000,kmeans_iters=100,
            index_backend='cuda_cached',quantize_backend='fused',index_options=hist['index_options']))
        self.t,self.nc,self.ds=torch,2000,ds
        self.account=TorchAccounting(torch)
        from baseline.query_kernels.routing import extension
        extension()
        if ds=='SIFT':
            from baseline.query_kernels.prefetch128 import extension as e1
            from baseline.query_kernels.twowarp import extension as e2
            e1();e2()
        else:
            from baseline.query_kernels.prefetch import extension as e
            e()
        self.version=self.b.version
        self.sync()

    def build(self):
        from baseline.query_kernels.context import QueryIndexContext
        self.b.build()
        # This persistent cache is used by the accepted small-batch LAION and both SIFT paths.
        self.context=QueryIndexContext(self.b.assignments,self.b.ids,self.nc)
        self.sync()

    def inventory(self):
        named=state(self.b)
        for name in ['assignments','original_ids','counts','offsets','ids_i32']:
            named['context.'+name]=getattr(self.context,name)
        result=torch_inventory(named)
        result['static_context_new_bytes']=self.context.allocated_bytes
        result['base_index_bytes']=torch_inventory(state(self.b))['unique_storage_bytes']
        assert result['unique_storage_bytes']==result['base_index_bytes']+self.context.allocated_bytes
        result['deployment']='Retain one fixed index and metadata cache supporting both accepted batch modes; LAION large batch does not consume the cache.'
        return result

    def search(self,budget):
        b=self.b;backend,top_c,cached=CONFIG[self.ds][len(self.q)]
        assert budget==top_c
        with query_config(backend,'histogram'):
            return b.integration.full_pipeline_search_from_raw_queries(self.q,b.dim,b.p,b.centers,
                b.codes,b.scales,b.norms,b.ids,b.assignments,top_c,10,self.nc,
                query_context=self.context if cached else None)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',choices=['LAION','SIFT'],required=True)
    p.add_argument('--method',choices=['ours','cagra'],required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open('x') as f:f.write('{"status":"starting"}\n')
    r=dict(status='running',dataset=a.dataset,method=a.method,queries=[],
        authorization='2026-10-27 user requested LAION/SIFT extension and additionally build/query peaks; fixed proposed budgets',
        measurement_scope='stored arrays; allocator-visible active/reserved build and query peaks; no new QPS measurement',
        source_sha256={})
    files=[ROOT/f for f in ['scann_indexing.py','gemini_quantize.py','integration_copy.py','baseline/benchmark_similarity_join.py',
                             'baseline/benchmark_index_build.py','baseline/profile_query_pipeline.py']]
    for directory in ['baseline/similarity_join_analysis/memory','baseline/query_kernels','baseline/index_build_kernels']:
        files += [f for f in (ROOT/directory).rglob('*') if f.suffix in ['.py','.cu','.cpp']]
    r['source_sha256']={str(f.relative_to(ROOT)):hashlib.sha256(f.read_bytes()).hexdigest() for f in files}
    stop=threading.Event();worker=None
    try:
        physical=os.environ['CUDA_VISIBLE_DEVICES']
        uuid=subprocess.check_output(['nvidia-smi','-i',physical,'--query-gpu=uuid','--format=csv,noheader'],text=True).strip()
        assert_exclusive(uuid);r.update(physical_gpu=physical,gpu_uuid=uuid)
        worker=threading.Thread(target=monitor,args=(stop,a.output.with_suffix('.gpu.jsonl')),daemon=True);worker.start()
        x,q,gt,meta,_,_=dataset(a.dataset);r['ground_truth']=meta
        b=OursExtended(x,a.dataset) if a.method=='ours' else Cagra(x,True)
        r['versions']=b.version
        r['build_params']=b.b.args.__dict__ if a.method=='ours' else b.params
        b.account.begin();b.build();b.sync();r['fresh_build_memory']=b.account.end()
        r['inventory']=b.inventory();r['resident_with_base']=b.account.snapshot()
        if a.method=='ours':
            r['index_fingerprints']={k:fingerprint_tensor(v) for k,v in state(b.b).items()}
            old=json.loads((ROOT/f'V100/query_optimization/20261008/{a.dataset}.json').read_text())
            assert r['index_fingerprints']==old['index_fingerprints'],'P0 index mismatch'
        budgets={};expected={}
        for batch in [1000,10000]:
            if a.method=='ours':budgets[batch]=CONFIG[a.dataset][batch][1]
            else:
                h=historical_cagra(a.dataset,batch);budgets[batch]=h['historical']['params']
                r.setdefault('parameter_sources',{})[str(batch)]=h
            b.set_query(q[:batch]);b.sync();expected[batch]=b.host(b.search(budgets[batch]));b.drop_query()
        r['base_lifecycle']=b.drop_base();r['resident_search_ready']=b.account.snapshot()
        for batch in [1000,10000]:
            assert_exclusive(uuid);b.set_query(q[:batch]);b.sync()
            row=dict(batch=batch,budget=budgets[batch],memory_calls=[],correctness_calls=[])
            if a.method=='ours':row['backend_and_context']=CONFIG[a.dataset][batch]
            for _ in range(2):
                out=b.search(budgets[batch]);b.sync();del out
            for _ in range(3):
                b.account.begin();out=b.search(budgets[batch]);b.sync();row['memory_calls'].append(b.account.end())
                host=b.host(out);del out
                equal=all(np.array_equal(u,v) for u,v in zip(host,expected[batch]))
                quality=recall(host[0],gt[:batch],len(x));assert quality['valid']
                if a.method=='ours':assert equal,'Release changed Ours results'
                else:
                    distances=np.sum((q[:batch,None,:]-x[host[0].astype('int64')])**2,axis=2)
                    np.testing.assert_allclose(host[1],distances,atol=3e-5,rtol=3e-5)
                row['correctness_calls'].append(dict(**quality,exactly_equal_to_pre_release=equal,
                    ids_sha256=digest(host[0]),scores_sha256=digest(host[1])))
            row['meets_recall_target']=all(v['recall_at_10']>=.95 for v in row['correctness_calls'])
            r['queries'].append(row);b.drop_query();write_json(a.output,r)
        assert_exclusive(uuid)
        r.update(status='completed',eligible_for_equal_quality_comparison=all(v['meets_recall_target'] for v in r['queries']))
        write_json(a.output,r)
    except Exception as exc:
        r.update(status='failed',error=repr(exc));write_json(a.output,r);raise
    finally:
        stop.set()
        if worker:worker.join(timeout=10)


if __name__=='__main__':main()
