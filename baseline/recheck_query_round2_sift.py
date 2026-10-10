"""Replace SIFT small-batch tile16 regression with approved tile64 + cache."""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import statistics as st
import threading
import time
from types import SimpleNamespace
from profile_query_pipeline import ROOT, dataset, state, OursBackend, fingerprint_tensor, measure, monitor, write_json
from benchmark_query_tiles import quality
from benchmark_query_round2 import assert_exclusive
from baseline.query_kernels.optimized import extension
from baseline.query_kernels.context import QueryIndexContext

OUT=ROOT/'V100/query_optimization/20261009_tiles'


def main():
    queue=json.loads((OUT/'QUEUE.json').read_text());assert queue['status']=='complete'
    prior=json.loads((OUT/'SIFT.json').read_text());assert prior['status']=='complete'
    assert os.environ['CUDA_VISIBLE_DEVICES']==prior['physical_gpu']
    path=OUT/'SIFT_B1000_FALLBACK.json'
    with path.open('x') as f:f.write('{}')
    stop=threading.Event();worker=threading.Thread(target=monitor,args=(stop,path.with_suffix('.gpu.jsonl')),daemon=True);worker.start()
    r=dict(status='running',dataset='SIFT',batch_size=1000,started=datetime.now(timezone.utc).isoformat(),
           reason='tile16 + cache regresses at top_c512/768/1024; validate tile64 + cache on all existing budgets, one fixed configuration for entire curve',
           gpu_uuid=prior['gpu_uuid'],physical_gpu=prior['physical_gpu'],measurements=[],rechecks=[],
           source_sha256={**prior['source_sha256'],str(Path(__file__).resolve().relative_to(ROOT)):hashlib.sha256(Path(__file__).read_bytes()).hexdigest()})
    try:
        assert_exclusive(r['gpu_uuid'])
        x,q,gt,meta,_,_=dataset('SIFT');r['ground_truth']=meta
        hist=json.loads((ROOT/'V100/index_build_optimization/20260922/SIFT.json').read_text())['methods']['cuda_cached_fused']
        b=OursBackend(x,SimpleNamespace(seed=100,clusters=2000,kmeans_iters=100,index_backend='cuda_cached',quantize_backend='fused',index_options=hist['index_options']))
        t,i=b.torch,b.integration;t.set_grad_enabled(False);extension();b.build();b.sync()
        r['index_fingerprints']={k:fingerprint_tensor(v) for k,v in state(b).items()};assert r['index_fingerprints']==prior['index_fingerprints'];r['same_index_as_main']=True
        qq,gg=t.from_numpy(q[:1000]).cuda(),t.from_numpy(gt[:1000]).cuda()
        start=time.perf_counter();ctx=QueryIndexContext(b.assignments,b.ids,2000);b.sync();r['context_preparation']={'seconds':time.perf_counter()-start,'allocated_bytes':ctx.allocated_bytes}
        qr,prep=measure(t,lambda:i.rotate_queries(i.prepare_queries_half_padded(qq,b.dim),b.p))
        def run(c,variant,cached,expected=None):
            os.environ['RABITQ_QUERY_BACKEND']=variant
            (ids,scores),groups=measure(t,lambda:i.full_pipeline_search(qr,b.centers,b.codes,b.scales,b.norms,b.ids,b.assignments,top_c=c,target_k=10,num_clusters=2000,query_context=ctx if cached else None))
            row=dict(batch_size=1000,top_c=c,variant=variant,cached=cached,preprocess_group_s=prep,pipeline_group_s=groups,seconds=st.mean(prep)+st.mean(groups),**quality(t,ids,gg));row['qps']=1000/row['seconds']
            assert row['invalid_ids']==row['duplicate_ids']==0
            if expected is not None:
                row.update(ids_equal=bool(t.equal(ids,expected[0])),scores_equal=bool(t.equal(scores,expected[1])))
                assert row['ids_equal'] and row['scores_equal']
            return row,(ids,scores)
        for c in sorted({v['top_c'] for v in hist['measurements'] if v['batch_size']==1000}):
            assert_exclusive(r['gpu_uuid']);ref,expected=run(c,'reference',False);opt,_=run(c,'scan_split',True,expected)
            if opt['qps']<ref['qps'] or any(max(v['pipeline_group_s'])/min(v['pipeline_group_s'])>1.08 for v in [ref,opt]):
                initial=[dict(ref),dict(opt)]
                for row in [opt,ref]:
                    new,_=run(c,row['variant'],row['cached'],expected);row['pipeline_group_s']=row['pipeline_group_s']+new['pipeline_group_s'];row['seconds']=st.mean(prep)+st.mean(row['pipeline_group_s']);row['qps']=1000/row['seconds']
                r['rechecks'].append({'top_c':c,'initial':initial,'merged':[ref,opt]})
            opt['speedup_vs_reference']=opt['qps']/ref['qps'];ref['speedup_vs_reference']=1.0;r['measurements'] += [ref,opt]
            assert_exclusive(r['gpu_uuid']);write_json(path,r);print('FALLBACK',c,round(opt['speedup_vs_reference'],4),flush=True)
        r['status']='complete'
    except Exception as e:r.update(status='failed',error=repr(e));raise
    finally:
        os.environ.pop('RABITQ_QUERY_BACKEND',None);r['finished']=datetime.now(timezone.utc).isoformat();write_json(path,r);stop.set();worker.join(timeout=12)


if __name__=='__main__':main()
