"""Repeat uninstrumented timings flagged by P0; require identical index hashes."""
import argparse
from pathlib import Path
from types import SimpleNamespace
import json
import hashlib
from profile_query_pipeline import (dataset, state, ROOT, OursBackend, write_json,
                                    fingerprint_tensor, measure, monitor)
import threading


def main():
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    with a.output.open('x') as f:f.write('{}')
    old=json.loads(a.source.read_text());ds=old['dataset']
    r=dict(status='running',dataset=ds,source=str(a.source),source_sha256=hashlib.sha256(a.source.read_bytes()).hexdigest(),
           reason='Isolated slow timing groups in first pass; retain original results and repeat without profiler',measurements=[])
    stop=threading.Event();worker=threading.Thread(target=monitor,args=(stop,a.output.with_suffix('.gpu.jsonl')),daemon=True);worker.start()
    try:
        x,q,gt,meta,_,_=dataset(ds)
        h=json.loads((ROOT/old['history_source']).read_text())['methods']['cuda_cached_fused']
        b=OursBackend(x,SimpleNamespace(seed=100,clusters=2000,kmeans_iters=100,index_backend='cuda_cached',quantize_backend='fused',index_options=h['index_options']))
        t,i=b.torch,b.integration;t.set_grad_enabled(False);b.build();b.sync()
        fps={k:fingerprint_tensor(v) for k,v in state(b).items()}
        r['index_fingerprints']=fps;r['same_index_as_first_pass']=fps==old['index_fingerprints']
        assert r['same_index_as_first_pass'], 'Index differs; do not treat this as a same-index timing repeat'
        qq,gg=t.from_numpy(q).cuda(),t.from_numpy(gt).cuda()
        for batch in [1000,10000]:
            selected=[v for v in old['measurements'] if v['batch_size']==batch and (ds=='SIFT' or (batch==10000 and v['top_c']==160))]
            if not selected:continue
            folder=a.output.parent/f'{ds}_recheck_manual_b{batch}'
            i.benchmark_qps_recall_cuda_manual(qq[:batch],b.dim,b.p,b.centers,b.codes,b.scales,b.norms,b.ids,b.assignments,gg[:batch],target_k=10,num_clusters=2000,bench_topc=[v['top_c'] for v in selected],M=3,N=3,output_dir=str(folder))
            manual=json.loads((folder/'Ours.json').read_text())
            for j,v in enumerate(selected):
                topc=v['top_c']
                _,groups=measure(t,lambda:i.full_pipeline_search_from_raw_queries(qq[:batch],b.dim,b.p,b.centers,b.codes,b.scales,b.norms,b.ids,b.assignments,top_c=topc,target_k=10,num_clusters=2000))
                r['measurements'].append(dict(batch_size=batch,top_c=topc,continuous_wall_group_s=groups,
                    manual={key:manual[key][j] for key in ['qps','recall@10','avg_time_e2e_s','query_preprocess_group_times_s','search_pipeline_group_times_s','output_validation']}))
                write_json(a.output,r)
        r['status']='complete'
    except Exception as exc:
        r.update(status='failed',error=repr(exc));raise
    finally:
        write_json(a.output,r);stop.set();worker.join(timeout=12)


if __name__=='__main__':main()
