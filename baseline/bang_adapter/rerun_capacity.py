"""Re-run BANG query curves with the upstream-recommended 2L parent capacity.

This is a follow-up query-coverage run. It rebuilds one fresh graph per dataset
to provide an index for the expanded resident adapter; its build wall time is
reported separately and is not mixed into the confirmed three-build protocol.
"""
import argparse, json, os, shutil, statistics, subprocess, sys, time
from pathlib import Path
import numpy as np
from setup import ROOT, CACHE, MKL
from resident import Bang, compile_resident
from check import write_bin, convert_graph, read_bin
sys.path.insert(0, str(ROOT/'baseline'))
from benchmark_similarity_join import normalize, load_base
from benchmark_anns_confirmed import measure, recall
from benchmark import dataset, LENGTHS

OUT=ROOT/'V100/anns_bang_capacity'

def sha(p):
    import hashlib
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(8<<20),b''): h.update(b)
    return h.hexdigest()

def one(name, work_root):
    x,q,gt,meta=dataset(name); n,d=x.shape
    work=work_root/name; work.mkdir(parents=True,exist_ok=False)
    write_bin(work/'base.bin',x)
    prefix=work/'index'; graph=work/'graph.bin'
    command=[str(CACHE/'diskann_build/tests/build_disk_index'),'float','l2',str(work/'base.bin'),str(prefix),'64','200',str(n*100.5/1024**3),'8','16','0']
    env=dict(os.environ,OMP_NUM_THREADS='16',MKL_NUM_THREADS='16',LD_LIBRARY_PATH=str(MKL/'lib')+':'+os.environ.get('LD_LIBRARY_PATH',''))
    t=time.perf_counter()
    with (OUT/f'{name}_build.log').open('w') as log:
        subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,env=env,check=True)
    t_native=time.perf_counter(); metadata=convert_graph(str(prefix)+'_disk.index',graph,x); t_convert=time.perf_counter()
    libs={L:compile_resident(d,100,L) for L in LENGTHS}
    results=[]; failures=[]
    for batch in (1000,10000):
        for L in LENGTHS:
            idx=None
            try:
                idx=Bang(graph,prefix,q[:batch],metadata['medoid'],L,library=libs[L])
                _,groups=measure(idx.search,idx.sync)
                ids=idx.download(); r=recall(ids,gt[:batch],n)
                if not r['valid']: raise RuntimeError(str(r))
                results.append(dict(batch_size=batch,params=dict(L=L),pipeline_group_seconds=groups,qps=batch/statistics.mean(groups),**r))
                print(name,batch,L,r['recall_at_10'],results[-1]['qps'],flush=True)
            except RuntimeError as e:
                failures.append(dict(batch_size=batch,L=L,error=str(e))); print(name,batch,L,'FAILED',e,flush=True)
            finally:
                if idx is not None: idx.close()
    report=dict(status='complete',dataset=name,capacity='2L',base_shape=list(x.shape),query_shape=list(q.shape),
        base_sha256=meta['base_sha256'],query_sha256=meta['query_sha256'],ground_truth=meta,
        build=dict(seconds=time.perf_counter()-t,native_cpu_io_s=t_native-t,conversion_s=t_convert-t_native,graph_sha256=sha(graph),command=command),
        measurements=results,failures=failures,source_sha256={str(p.relative_to(ROOT)):sha(p) for p in [Path(__file__),Path(__file__).with_name('resident.py'),Path(__file__).with_name('resident.cu') ]})
    (OUT/f'{name}.json').write_text(json.dumps(report,indent=2)+'\n')
    shutil.rmtree(work)

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--dataset',choices=('T2I','LAION','SIFT'),required=True); ap.add_argument('--work-root',type=Path,default=Path('/dev/shm/bang_capacity')); a=ap.parse_args()
    OUT.mkdir(exist_ok=True); a.work_root.mkdir(parents=True,exist_ok=True); one(a.dataset,a.work_root)
if __name__=='__main__': main()
