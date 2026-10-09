"""Validate the batch=10000 ablation winner on LAION's full historical grid."""
import json
import os
import statistics as st
import threading
from types import SimpleNamespace
from benchmark_query_tiles import OUT, quality
from profile_query_pipeline import ROOT, dataset, state, OursBackend, fingerprint_tensor, measure, monitor, write_json
from baseline.query_kernels.optimized import extension


def main():
    path=OUT/'LAION_B10000_SPLIT.json'
    with path.open('x') as f:f.write('{}')
    stop=threading.Event();worker=threading.Thread(target=monitor,args=(stop,path.with_suffix('.gpu.jsonl')),daemon=True);worker.start()
    r=dict(status='running',dataset='LAION',batch_size=10000,variant='scan_split',measurements=[],
           reason='scan_split wins all three batch10000 ablations; validate it on all existing top_c')
    try:
        prior=json.loads((OUT/'LAION.json').read_text());assert prior['status']=='complete'
        x,q,gt,meta,_,_=dataset('LAION');r['ground_truth']=meta
        history=json.loads((ROOT/'V100/index_build_optimization/20260922/LAION.json').read_text())['methods']['cuda_cached_fused']
        b=OursBackend(x,SimpleNamespace(seed=100,clusters=2000,kmeans_iters=100,index_backend='cuda_cached',quantize_backend='fused',index_options=history['index_options']))
        t,i=b.torch,b.integration;t.set_grad_enabled(False);extension();b.build();b.sync()
        r['index_fingerprints']={k:fingerprint_tensor(v) for k,v in state(b).items()}
        assert r['index_fingerprints']==prior['index_fingerprints'],'Require same index for batch-specific comparison'
        r['same_index_as_main']=True
        qq,gg=t.from_numpy(q).cuda(),t.from_numpy(gt).cuda()
        qr,prep=measure(t,lambda:i.rotate_queries(i.prepare_queries_half_padded(qq,b.dim),b.p))
        for topc in sorted({v['top_c'] for v in history['measurements'] if v['batch_size']==10000}):
            pair=[];expected=None
            for variant in ['reference','scan_split']:
                os.environ['RABITQ_QUERY_BACKEND']=variant
                (ids,scores),groups=measure(t,lambda:i.full_pipeline_search(qr,b.centers,b.codes,b.scales,b.norms,b.ids,b.assignments,top_c=topc,target_k=10,num_clusters=2000))
                row=dict(batch_size=10000,top_c=topc,variant=variant,preprocess_group_s=prep,pipeline_group_s=groups,
                         seconds=st.mean(prep)+st.mean(groups),**quality(t,ids,gg));row['qps']=10000/row['seconds']
                assert row['invalid_ids']==row['duplicate_ids']==0
                if expected is None:expected=(ids,scores)
                else:
                    row.update(ids_equal=bool(t.equal(ids,expected[0])),scores_equal=bool(t.equal(scores,expected[1])))
                    assert row['ids_equal'] and row['scores_equal']
                    row['speedup_vs_paired_reference']=row['qps']/pair[0]['qps']
                pair.append(row)
            r['measurements'].extend(pair);write_json(path,r)
            print('SPLIT_FULL',topc,'recall',round(pair[1]['recall_at_10'],5),'speedup',round(pair[1]['speedup_vs_paired_reference'],3),flush=True)
        r['status']='complete'
    except Exception as exc:r.update(status='failed',error=repr(exc));raise
    finally:
        os.environ.pop('RABITQ_QUERY_BACKEND',None);write_json(path,r);stop.set();worker.join(timeout=12)


if __name__=='__main__':main()
