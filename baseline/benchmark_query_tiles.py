"""LAION-only confirmed scan ablation and all-historical-budget regression."""
import json
import math
import os
from pathlib import Path
import statistics as st
import threading
import time
from types import SimpleNamespace
from datetime import datetime,timezone
import hashlib
import numpy as np
from profile_query_pipeline import dataset, state, ROOT, OursBackend, fingerprint_tensor, measure, monitor, write_json
from baseline.query_kernels.optimized import extension, VARIANTS

OUT=ROOT/'V100/query_optimization/20261008_scan'


def quality(t,ids,gt):
    values=t.sort(ids,dim=1).values
    return dict(recall_at_10=float((ids[:,:,None]==gt[:,None,:10]).any(2).float().mean()),
                invalid_ids=int(((ids<0)|(ids>=1000000)).sum()),duplicate_ids=int((values[:,1:]==values[:,:-1]).sum()))


def main():
    path=OUT/'LAION.json';OUT.mkdir(parents=True,exist_ok=True)
    with path.open('x') as f:f.write('{}')
    stop=threading.Event();worker=threading.Thread(target=monitor,args=(stop,OUT/'LAION.gpu.jsonl'),daemon=True);worker.start()
    r=dict(status='running',dataset='LAION',started=datetime.now(timezone.utc).isoformat(),
           authorization='LAION only; user confirmed scan split/D128 ablations, then historical full grid',
           ablation=[],full=[],no_cagra_remeasurement=True,
           timing=dict(warmups=2,groups=3,repeats=3,main='measured cast/pad/rotation mean + pipeline mean',
                       includes=['task preparation','output initialization','scan','GPU top-k'],
                       excludes=['IO','normalization','H2D','D2H','build','GT','JIT']),
           source_sha256={str(f.relative_to(ROOT)):hashlib.sha256(f.read_bytes()).hexdigest() for f in
                [Path(__file__).resolve(),ROOT/'integration_copy.py',ROOT/'baseline/query_kernels/ops.cu',
                 ROOT/'baseline/query_kernels/optimized.py',ROOT/'baseline/query_kernels/bindings.cpp',
                 ROOT/'scann_indexing.py',ROOT/'baseline/benchmark_similarity_join.py']})
    try:
        x,q,gt,meta,_,_=dataset('LAION');r['ground_truth']=meta
        history_path=ROOT/'V100/index_build_optimization/20260922/LAION.json';h=json.loads(history_path.read_text())['methods']['cuda_cached_fused']
        r['history_sha256']=hashlib.sha256(history_path.read_bytes()).hexdigest()
        b=OursBackend(x,SimpleNamespace(seed=100,clusters=2000,kmeans_iters=100,index_backend='cuda_cached',quantize_backend='fused',index_options=h['index_options']))
        t,i=b.torch,b.integration;t.set_grad_enabled(False)
        extension();b.sync();start=time.perf_counter();b.build();b.sync()
        r['index_preparation']=dict(seconds=time.perf_counter()-start,details=b.detail,note='One fixed index for query regression; not formal three-build measurement')
        r['index_fingerprints']={k:fingerprint_tensor(v) for k,v in state(b).items()}
        old_profile=json.loads((ROOT/'V100/query_optimization/20261008/LAION.json').read_text())
        r['same_index_as_p0']=r['index_fingerprints']==old_profile['index_fingerprints']
        qq,gg=t.from_numpy(q).cuda(),t.from_numpy(gt).cuda()
        preps={}
        for batch in [1000,10000]:
            qr,groups=measure(t,lambda:i.rotate_queries(i.prepare_queries_half_padded(qq[:batch],b.dim),b.p))
            preps[batch]=(qr,groups)
        def run(batch,topc,variant,reference=None):
            os.environ['RABITQ_QUERY_BACKEND']=variant
            qr,prep_groups=preps[batch]
            (ids,scores),groups=measure(t,lambda:i.full_pipeline_search(qr,b.centers,b.codes,b.scales,b.norms,b.ids,b.assignments,top_c=topc,target_k=10,num_clusters=2000))
            row=dict(batch_size=batch,top_c=topc,variant=variant,preprocess_group_s=prep_groups,pipeline_group_s=groups,
                     seconds=st.mean(prep_groups)+st.mean(groups))
            row['qps']=batch/row['seconds'];row.update(quality(t,ids,gg[:batch]));assert row['invalid_ids']==row['duplicate_ids']==0
            if reference is not None:
                row['ids_equal']=bool(t.equal(ids,reference[0]));row['scores_equal']=bool(t.equal(scores,reference[1]));row['max_score_abs_error']=float((scores-reference[1]).abs().max())
                assert row['ids_equal'] and row['scores_equal'],row
            return row,(ids,scores)
        for batch in [1000,10000]:
            selected=sorted({max([v for v in h['measurements'] if v['batch_size']==batch and v['recall_at_10']>=target],key=lambda v:v['qps'])['top_c'] for target in [.9,.95,.98]})
            for topc in selected:
                ref,expected=run(batch,topc,'reference');r['ablation'].append(ref)
                for variant in VARIANTS:
                    row,_=run(batch,topc,variant,expected);row['speedup_vs_paired_reference']=row['qps']/ref['qps'];r['ablation'].append(row)
                    print('ABLATION',batch,topc,variant,'speedup',round(row['speedup_vs_paired_reference'],3),'exact',row['ids_equal'],row['scores_equal'],flush=True)
                write_json(path,r)
        scores={v:[a['speedup_vs_paired_reference'] for a in r['ablation'] if a['variant']==v] for v in VARIANTS}
        r['selection']={v:dict(geomean=math.exp(st.mean(math.log(x) for x in xs)),minimum=min(xs)) for v,xs in scores.items()}
        eligible=[v for v in VARIANTS if r['selection'][v]['geomean']>1.03 and r['selection'][v]['minimum']>=.97]
        if not eligible:
            r['status']='complete_no_winner';r['winner']=None;return
        winner=max(eligible,key=lambda v:r['selection'][v]['geomean']);r['winner']=winner;write_json(path,r)
        print('WINNER',winner,r['selection'][winner],flush=True)
        for batch in [1000,10000]:
            budgets=sorted({v['top_c'] for v in h['measurements'] if v['batch_size']==batch})
            for topc in budgets:
                ref,expected=run(batch,topc,'reference')
                opt,actual=run(batch,topc,winner,expected)
                opt['speedup_vs_paired_reference']=opt['qps']/ref['qps']
                # Repeat a regression or noisy timing window once, keep both raw attempts.
                noisy=any(max(row['pipeline_group_s'])/min(row['pipeline_group_s'])>1.08 for row in [ref,opt])
                if opt['speedup_vs_paired_reference']<.97 or noisy:
                    attempts=[dict(reference=ref,optimized=opt)]
                    opt2,_=run(batch,topc,winner,expected);ref2,_=run(batch,topc,'reference')
                    opt2['speedup_vs_paired_reference']=opt2['qps']/ref2['qps']
                    attempts.append(dict(reference=ref2,optimized=opt2))
                    r.setdefault('rechecks',[]).append(dict(batch_size=batch,top_c=topc,attempts=attempts))
                    # Merge both attempts, not the fastest; original groups are retained.
                    for row,new in [(ref,ref2),(opt,opt2)]:
                        row['pipeline_group_s']=row['pipeline_group_s']+new['pipeline_group_s']
                        row['seconds']=st.mean(row['preprocess_group_s'])+st.mean(row['pipeline_group_s']);row['qps']=batch/row['seconds']
                    opt['speedup_vs_paired_reference']=opt['qps']/ref['qps']
                r['full'].extend([ref,opt]);write_json(path,r)
                print('FULL',batch,topc,'recall',round(opt['recall_at_10'],5),'speedup',round(opt['speedup_vs_paired_reference'],3),flush=True)
        r['status']='complete'
    except Exception as exc:
        r.update(status='failed',error=repr(exc));raise
    finally:
        os.environ.pop('RABITQ_QUERY_BACKEND',None)
        r['finished']=datetime.now(timezone.utc).isoformat();write_json(path,r);stop.set();worker.join(timeout=12)


if __name__=='__main__':main()
