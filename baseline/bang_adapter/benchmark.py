"""Confirmed BANG 1M protocol. Native CPU build including intermediate IO."""
import argparse
from datetime import datetime,timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import statistics as st
import subprocess
import sys
import time
from types import SimpleNamespace
import numpy as np
from setup import ROOT,CACHE,MKL,DISKANN_REV
from resident import Bang,compile_resident
from check import write_bin,read_bin,convert_graph
sys.path.insert(0,str(ROOT/'baseline'))
from benchmark_similarity_join import load_base,normalize,fingerprint,write_json
from benchmark_anns_confirmed import recall,measure

LENGTHS=(16,24,32,48,64,80,96,128,160,192,224,256,320,384,448,512)

def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for block in iter(lambda:f.read(8*1024**2),b''):h.update(block)
    return h.hexdigest()

def dataset(name):
    if name=='LAION':
        from benchmark_laion import load_prepared
        x,q,gt,meta,_=load_prepared(SimpleNamespace(cache=ROOT/'.cache/anns_confirmed/LAION/run_20260914_final'))
    else:
        paths=('SIFT/sift_base.fvecs','SIFT/sift_query.fvecs') if name=='SIFT' else ('Text2Image/base.1M.fbin','Text2Image/query.public.100K.fbin')
        x,q=[normalize(load_base(ROOT/p,n)) for p,n in zip(paths,(1000000,10000))]
        with np.load(ROOT/f'.cache/anns_confirmed/{name}_cosine_gt.npz',allow_pickle=False) as f:
            gt=f['neighbors'];meta=json.loads(str(f['metadata']))
    assert x.shape[0]==1000000 and len(q)==10000 and gt.shape==(10000,10)
    assert fingerprint(x)==meta['base_sha256'] and fingerprint(q)==meta['query_sha256']
    return x,q,gt,meta

def main():
    p=argparse.ArgumentParser();p.add_argument('--dataset',choices=('SIFT','T2I','LAION'),required=True)
    p.add_argument('--work-root',type=Path,required=True);a=p.parse_args()
    out=ROOT/'V100/anns_bang';out.mkdir(exist_ok=True);output=out/f'{a.dataset}.json'
    if output.exists():raise FileExistsError(output)
    work=a.work_root/a.dataset;work.mkdir(parents=True,exist_ok=False)
    x,q,gt,meta=dataset(a.dataset);n,d=x.shape
    libs={length:compile_resident(d,100,length) for length in LENGTHS}
    # Initial input preparation is outside the build timer.
    write_bin(work/'base.bin',x)
    env=dict(os.environ,OMP_NUM_THREADS='16',MKL_NUM_THREADS='16',
             LD_LIBRARY_PATH=str(MKL/'lib')+':'+os.environ.get('LD_LIBRARY_PATH',''))
    report=dict(status='running',algorithm='BANG-InMemory',dataset=a.dataset,base_shape=list(x.shape),query_shape=list(q.shape),
        base_sha256=meta['base_sha256'],query_sha256=meta['query_sha256'],ground_truth=meta,
        gt_ids_sha256=fingerprint(np.ascontiguousarray(gt)),
        build_params=dict(R=64,L_build=200,pq_bytes=100,cpu_threads=16,diskann=DISKANN_REV),
        timing=dict(build='CPU DiskANN PQ and graph CLI + native intermediate IO + conversion + GPU index/workspace preparation; input preparation/GT/JIT and query upload excluded',
            query='Resident FP32 normalized query; reset + PQ lookup + traversal/internal flag transfer/sync + GPU exact rerank/top10 + final sync, no initial H2D/output D2H',warmup=2,groups=3,repeats_per_group=3),
        environment=dict(cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),pid=os.getpid(),
            workspace=str(work),workspace_filesystem=subprocess.check_output(['df','-T',str(work)],text=True),
            cpu=subprocess.check_output(['lscpu'],text=True),gpu=subprocess.check_output(['nvidia-smi','--query-gpu=index,name,uuid,driver_version','--format=csv'],text=True)),
        source_sha256={str(f.relative_to(ROOT)):sha(f) for f in [*Path(__file__).parent.glob('*.py'),Path(__file__).with_name('resident.cu')]},
        binaries={str(k):json.loads((v.parent/'BUILD.json').read_text()) for k,v in libs.items()},
        started=datetime.now(timezone.utc).isoformat(),builds=[],measurements=[],failures=[])
    write_json(output,report)
    try:
        for repeat in range(3):
            folder=work/f'repeat{repeat}';folder.mkdir();prefix=folder/'index';graph=folder/'graph.bin'
            command=[str(CACHE/'diskann_build/tests/build_disk_index'),'float','l2',str(work/'base.bin'),str(prefix),'64','200',str(n*100.5/1024**3),'8','16','0']
            start=time.perf_counter()
            with (out/f'{a.dataset}_build{repeat}.log').open('x') as log:
                subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,env=env,check=True)
            after_native=time.perf_counter()
            metadata=convert_graph(str(prefix)+'_disk.index',graph,x)
            after_conversion=time.perf_counter()
            index=Bang(graph,prefix,q,metadata['medoid'],512,library=libs[512],defer_query=True)
            index.sync();end=time.perf_counter();index.close()
            entry=dict(repeat=repeat,seconds=end-start,native_cpu_io_s=after_native-start,
                       conversion_s=after_conversion-after_native,gpu_prepare_s=end-after_conversion,
                       graph_metadata=metadata,graph_sha256=sha(graph),pq_sha256=sha(str(prefix)+'_pq_compressed.bin'),
                       pivots_sha256=sha(str(prefix)+'_pq_pivots.bin'),command=command)
            report['builds'].append(entry);write_json(output,report);print(a.dataset,'build',repeat,entry['seconds'],flush=True)
            if repeat<2:shutil.rmtree(folder) # only this task's completed repeat intermediate files
        report['build_mean_s']=st.mean(b['seconds'] for b in report['builds']);report['build_sd_s']=st.stdev(b['seconds'] for b in report['builds'])
        report['query_build_repeat']=2
        for batch in (1000,10000):
            for length in LENGTHS:
                index=None
                try:
                    index=Bang(graph,prefix,q[:batch],metadata['medoid'],length,library=libs[length])
                    _,groups=measure(index.search,index.sync)
                    ids=index.download();result=recall(ids,gt[:batch],len(x))
                    if not result['valid']:raise RuntimeError(f'Invalid output {result}')
                    row=dict(batch_size=batch,params=dict(L=length),pipeline_group_seconds=groups,qps=batch/st.mean(groups),**result)
                    report['measurements'].append(row)
                    print(a.dataset,batch,length,result['recall_at_10'],row['qps'],flush=True)
                except RuntimeError as error:
                    report['failures'].append(dict(batch_size=batch,L=length,error=str(error)))
                    print(a.dataset,batch,length,'FAILED',error,flush=True)
                finally:
                    if index is not None:index.close()
                write_json(output,report)
        report['status']='complete';report['finished']=datetime.now(timezone.utc).isoformat();write_json(output,report)
    except BaseException as error:
        report['status']='failed';report['error']=repr(error);write_json(output,report);raise
    # Results contain index/PQ digests. Free only this run's derived workspace.
    shutil.rmtree(work)

if __name__=='__main__':main()
