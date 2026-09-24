"""Confirmed 2026-09-24 GANNS NSW 1M build and independent-query evaluation."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time
from types import SimpleNamespace
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from benchmark_similarity_join import ROOT, load_base, normalize, fingerprint, write_json
from benchmark_anns_confirmed import recall, measure
from resident import CACHE, GannsNSW

def dataset(name):
    if name=='LAION':
        from benchmark_laion import load_prepared
        x,q,gt,meta,_=load_prepared(SimpleNamespace(cache=ROOT/'.cache/anns_confirmed/LAION/run_20260914_final'))
    else:
        paths=('SIFT/sift_base.fvecs','SIFT/sift_query.fvecs') if name=='SIFT' else ('Text2Image/base.1M.fbin','Text2Image/query.public.100K.fbin')
        x,q=[normalize(load_base(ROOT/p,n)) for p,n in zip(paths,(1000000,10000))]
        with np.load(ROOT/f'.cache/anns_confirmed/{name}_cosine_gt.npz',allow_pickle=False) as f:
            gt=f['neighbors']; meta=json.loads(str(f['metadata']))
    assert len(x)==1000000 and len(q)==10000 and gt.shape==(10000,10)
    assert fingerprint(x)==meta['base_sha256'] and fingerprint(q)==meta['query_sha256']
    return x,q,gt,meta

def main():
    p=argparse.ArgumentParser(); p.add_argument('--dataset',choices=['SIFT','T2I','LAION'],required=True)
    a=p.parse_args(); output=ROOT/f'V100/anns_ganns/{a.dataset}.json'
    if output.exists(): raise FileExistsError(f'Preserve existing result: {output}')
    x,q,gt,meta=dataset(a.dataset)
    folder=Path(__file__).parent
    binary=CACHE/f'build_{x.shape[1]}'/'resident.so'
    report=dict(status='running',algorithm='GANNS-NSW',dataset=a.dataset,metric='cosine_normalized_l2',
        base_shape=list(x.shape),query_shape=list(q.shape),ground_truth=meta,
        base_sha256=meta['base_sha256'],query_sha256=meta['query_sha256'],
        gt_ids_sha256=fingerprint(np.ascontiguousarray(gt)),
        build_params=dict(graph_type='nsw',d_min=16,d_max=32,M_build=64,local_graph_size=2000),
        timing=dict(build='Fresh workspace and CPU/GPU graph build to resident graph, synchronized wall time; excludes initial base/query H2D, file IO, GT, JIT',
                    query='GPU resident FP32 normalized queries; original SearchK returns sorted top10; Python dispatch + GPU search + sync; excludes output D2H',
                    warmup=2,groups=3,repeats_per_group=3,output_workspace='preallocated'),
        environment=dict(cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),pid=os.getpid(),
             module_loading=os.environ.get('CUDA_MODULE_LOADING'),
             gpu=subprocess.check_output(['nvidia-smi','--query-gpu=index,name,uuid,driver_version','--format=csv'],text=True)),
        build_metadata=json.loads((binary.parent/'BUILD.json').read_text()),
        source_sha256={str(f.relative_to(ROOT)):hashlib.sha256(f.read_bytes()).hexdigest() for f in [*folder.glob('*.py'),folder/'resident.cu']},
        binary_sha256=hashlib.sha256(binary.read_bytes()).hexdigest(),
        started=datetime.now(timezone.utc).isoformat(),builds=[],measurements=[])
    write_json(output,report)
    backend=GannsNSW(x,q)
    try:
        for repeat in range(3):
            backend.sync(); start=time.perf_counter()
            backend.build(); backend.sync()
            seconds=time.perf_counter()-start
            graph=backend.graph()  # outside build timer; needed only for audit
            assert not ((graph<0)|(graph>len(x))).any(), 'Invalid graph ID'
            report['builds'].append(dict(repeat=repeat,seconds=seconds,graph_sha256=fingerprint(graph),
                                        graph_bytes=graph.nbytes,sentinel_edges=int((graph==len(x)).sum())))
            print(a.dataset,'build',repeat,seconds,flush=True)
            del graph
            write_json(output,report)
            if repeat<2: backend.release_graph()
        report['build_mean_s']=statistics.mean(b['seconds'] for b in report['builds'])
        report['build_sd_s']=statistics.stdev(b['seconds'] for b in report['builds'])
        report['query_build_repeat']=2
        for batch in (1000,10000):
            for M in (32,64,128,256):
                for e in (1,2,4,8,16,32,64,128,256):
                    if e>M: continue
                    _,groups=measure(lambda:backend.search(batch,M,e),backend.sync)
                    ids=backend.download(batch)
                    result=recall(ids,gt[:batch],len(x))
                    assert result['valid'], result
                    row=dict(batch_size=batch,params=dict(M=M,e=e),pipeline_group_seconds=groups,
                             qps=batch/statistics.mean(groups),**result)
                    report['measurements'].append(row); write_json(output,report)
                    print(a.dataset,batch,M,e,f'recall={row["recall_at_10"]:.6f}',f'qps={row["qps"]:.0f}',flush=True)
        report['status']='complete'; report['finished']=datetime.now(timezone.utc).isoformat()
        write_json(output,report)
    except BaseException as ex:
        report['status']='failed';report['error']=repr(ex);write_json(output,report);raise
    finally: backend.close()

if __name__=='__main__': main()
