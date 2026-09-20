"""Paired fresh-build and unchanged-query regression, using historical GT/budgets."""
import argparse
from datetime import datetime, timezone
import gc
import hashlib
import json
from pathlib import Path
import statistics
import subprocess
import time
from types import SimpleNamespace
import numpy as np
from benchmark_similarity_join import ROOT, OursBackend, load_base, normalize, fingerprint, write_json


def dataset(name):
    if name == 'LAION':
        from benchmark_laion import load_prepared
        a=SimpleNamespace(cache=ROOT/'.cache/anns_confirmed/LAION/run_20260914_final')
        x,q,gt,meta,_=load_prepared(a)
        source=ROOT/'V100/anns_confirmed/LAION/run_20260914_recovery/ours.json'
    else:
        names=('SIFT/sift_base.fvecs','SIFT/sift_query.fvecs') if name=='SIFT' else ('Text2Image/base.1M.fbin','Text2Image/query.public.100K.fbin')
        x,q=[normalize(load_base(ROOT/f,n)) for f,n in zip(names,[1000000,10000])]
        with np.load(ROOT/f'.cache/anns_confirmed/{name}_cosine_gt.npz',allow_pickle=False) as f:
            gt=f['neighbors'];meta=json.loads(str(f['metadata']))
        source=ROOT/f'V100/anns_confirmed/{name}/ours.json'
    assert fingerprint(x)==meta['base_sha256'] and fingerprint(q)==meta['query_sha256']
    history=json.loads(source.read_text())
    assert history['base_sha256']==meta['base_sha256'] and history['query_sha256']==meta['query_sha256']
    return x,q,gt,meta,history,str(source)


def state(backend):
    return {k:getattr(backend,k) for k in ['p','centers','codes','scales','norms','ids','assignments']}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',choices=['LAION','SIFT','T2I'],required=True)
    p.add_argument('--reference-backend', choices=['reference','cuda_batched'], default='reference')
    p.add_argument('--backends',nargs='+',choices=['cuda_compatible','cuda_batched','cuda_incremental'],default=['cuda_compatible','cuda_batched'])
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--batch-size',type=int,default=1000)
    p.add_argument('--cluster-tile',type=int,default=500)
    p.add_argument('--solve-batch',type=int,default=64)
    a=p.parse_args()
    if a.reference_backend in a.backends or len(set(a.backends)) != len(a.backends):
        p.error('Each backend must occur only once')
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open('x') as f:json.dump({'status':'starting'},f)
    x,q,gt,meta,history,source=dataset(a.dataset)
    r=dict(status='running',dataset=a.dataset,started=datetime.now(timezone.utc).isoformat(),
        ground_truth=meta,reference_backend=a.reference_backend,
        source_run=source,source_run_sha256=hashlib.sha256(Path(source).read_bytes()).hexdigest(),
        gpu_inventory=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.used,utilization.gpu','--format=csv'],text=True),
        source_sha256={str(f.relative_to(ROOT)):hashlib.sha256(f.read_bytes()).hexdigest() for f in
            [ROOT/'scann_indexing.py',ROOT/'integration_copy.py',ROOT/'gemini_quantize.py',
             Path(__file__).resolve(),ROOT/'baseline/benchmark_similarity_join.py',
             ROOT/'baseline/index_build_kernels/optimized.py',ROOT/'baseline/index_build_kernels/ops.cu',
             ROOT/'baseline/index_build_kernels/incremental.py']},
        timing=dict(build_repeats=3,query_warmups=2,query_groups=3,repeats_per_group=3,
            build_includes=['precomputations','partition','quantize','layout','necessary_sync'],
            excludes=['file_IO','normalization','initial_H2D','D2H','GT','JIT']),methods={})
    write_json(a.output,r)
    original=None
    try:
        for method in [a.reference_backend]+a.backends:
            args=SimpleNamespace(seed=100,clusters=2000,kmeans_iters=100,index_backend=method,
                index_options={} if method=='reference' else dict(
                    batch_size=1000 if method=='cuda_compatible' else a.batch_size,
                    cluster_tile=500 if method=='cuda_compatible' else a.cluster_tile,solve_batch=a.solve_batch))
            if method == 'cuda_incremental':
                args.index_options['refresh_interval'] = 20
            backend=OursBackend(x,args)
            t=backend.torch
            item=dict(builds=[],measurements=[],index_options=args.index_options,
                      versions=backend.version,device=backend.device)
            r['methods'][method]=item
            for rep in range(3):
                t.cuda.reset_peak_memory_stats()
                backend.sync();start=time.perf_counter()
                backend.build();backend.sync()
                item['builds'].append(dict(seconds=time.perf_counter()-start,details=dict(backend.detail),
                    peak_allocated_bytes=t.cuda.max_memory_allocated(),peak_reserved_bytes=t.cuda.max_memory_reserved()))
                print(a.dataset,method,'build',rep+1,item['builds'][-1],flush=True)
                write_json(a.output,r)
                if rep<2:
                    for k in state(backend):delattr(backend,k)
                    gc.collect();backend.sync()
            item['build_mean_s']=statistics.mean(b['seconds'] for b in item['builds'])
            if method==a.reference_backend:
                # CPU snapshot avoids inflating optimized GPU memory peak.
                original={k:v.cpu() for k,v in state(backend).items()}
            else:
                item['state_comparison']={}
                for k,v in state(backend).items():
                    actual=v.cpu(); expected=original[k]
                    item['state_comparison'][k]=dict(equal=bool(t.equal(actual,expected)),
                        different_elements=int((actual!=expected).sum()),elements=actual.numel())
                print('STATE COMPARISON',item['state_comparison'],flush=True)
                write_json(a.output,r)
            qq=t.from_numpy(q).cuda();gg=t.from_numpy(gt).cuda()
            for batch in [1000,10000]:
                budgets=sorted({row['params']['top_c'] for row in history['measurements'] if row['batch_size']==batch})
                def save(data):
                    i=len(data['topc'])-1
                    item['measurements'].append(dict(batch_size=batch,top_c=data['topc'][i],
                        recall_at_10=data['recall@10'][i],qps=data['qps'][i],seconds=data['avg_time_e2e_s'][i],
                        preprocess_group_seconds=data['query_preprocess_group_times_s'][i],
                        pipeline_group_seconds=data['search_pipeline_group_times_s'][i],
                        **data['output_validation'][i]))
                    write_json(a.output,r)
                backend.integration.benchmark_qps_recall_cuda_manual(
                    qq[:batch],backend.dim,backend.p,backend.centers,backend.codes,backend.scales,backend.norms,
                    backend.ids,backend.assignments,gg[:batch],target_k=10,num_clusters=2000,
                    bench_topc=budgets,M=3,N=3,output_dir=str(a.output.parent/f'{a.dataset}_{method}_batch{batch}'),result_callback=save)
            del qq,gg,backend
            gc.collect();t.cuda.synchronize();t.cuda.empty_cache()
        r['status']='complete'
    except BaseException as exc:
        r.update(status='failed',error=repr(exc))
        raise
    finally:
        r['finished']=datetime.now(timezone.utc).isoformat()
        write_json(a.output,r)


if __name__=='__main__':main()
