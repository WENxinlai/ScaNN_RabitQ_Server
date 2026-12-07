"""Isolated W3 workers, checkpointed raw timings and host decision outputs."""
import argparse
import gzip
import hashlib
import importlib.metadata
import itertools
import json
import os
import shutil
import time
import traceback

import numpy as np
from .common import *
from .metrics import decision_metrics
from .adapters import GPUQuery,SemHashQuery,NeMoQuery


def validate(base,q,flags,diag,truth):
    wi=np.asarray(diag['witness'])
    assert flags.shape==(len(q),) and wi.shape==flags.shape
    assert ((wi[flags]>=0)&(wi[flags]<len(base))).all()
    assert np.array_equal(diag['retained'],np.flatnonzero(~flags))
    scores=exact_witness_scores(base,q,wi)
    finite=np.isfinite(scores)&np.isfinite(diag['scores'])
    assert not finite.any() or np.max(np.abs(scores[finite]-diag['scores'][finite]))<1e-10
    assert not np.any(flags&~truth), 'False-positive witness contradicts full-library cosine GT'


def create(base,ds,method,k,folder,smoke=False):
    if method in ('ours','original'):return GPUQuery(base,ds,method,smoke)
    if method=='semhash':return SemHashQuery(base)
    return NeMoQuery(base,k,folder)


def invoke(runner,q,tau,method,knob):
    if method in ('ours','original'):return runner.query(q,tau,knob['top_c'])
    if method=='semhash':return runner.query(q,tau,knob['ef_search'],knob['k_init'])
    return runner.query(q,tau)


def smoke(method):
    configure(method!='semhash')
    result=[]
    for ds in (['SIFT','LAION','GIST'] if method in ('ours','original') else ['GIST']):
        x,q,_,_=load(ds);x=np.array(x[:512]);q=np.array(q[:8]);q[:4]=x[10:14]
        folder=Path('/dev/shm')/f'lwx_w3_smoke_{os.getpid()}_{ds}'
        runner=create(x,ds,method,8,folder,smoke=True)
        if method=='semhash':knobs=[dict(ef_search=e,k_init=k) for e,k in [(1,1),(8,4),(100,100)]]
        elif method=='nemo':knobs=[{}]
        else:knobs=[dict(top_c=1),dict(top_c=8)]
        xx=x.astype('f8');qq=q.astype('f8');den=np.linalg.norm(qq,axis=1)[:,None]*np.linalg.norm(xx,axis=1)[None]
        sim=np.divide(qq@xx.T,den,out=np.zeros_like(den),where=den>0);truth=sim.max(1)>=.9
        for knob in knobs:
            flags,_,diag=invoke(runner,q,.9,method,knob);validate(x,q,flags,diag,truth)
            assert flags[:4].all(), 'Exact-match queries must be detected in smoke'
            extra={}
            if method=='semhash':extra=runner.audit_skip_exact(q,.9,knob['ef_search'],knob['k_init'])
            result.append(dict(dataset=ds,knob=knob,**decision_metrics(flags,truth),**extra))
        del runner
        if folder.exists():shutil.rmtree(folder)
        ray_folder=Path('/dev/shm')/f'w3r{os.getpid()}'
        if ray_folder.exists():shutil.rmtree(ray_folder)
    dump(OUT/'setup'/f'{method}_CORRECTNESS.json',dict(status='passed',rows=result))


def main(ds,method,k=0):
    configure(method!='semhash')
    job=f'{ds}_{method}'+(f'_k{k}' if method=='nemo' else '')
    dest=OUT/'runs'/job;dest.mkdir(parents=True,exist_ok=True)
    status=dest/'STATUS.json'
    if (dest/'RESULT.json').exists():return
    if (dest/'RAW.csv').exists():raise RuntimeError('Preserve partial run: inspect before retrying')
    state=dict(status='building',dataset=ds,method=method,k=k,pid=os.getpid(),gpu=os.getenv('CUDA_VISIBLE_DEVICES'))
    dump(status,state)
    folder=Path('/dev/shm')/f'lwx_w3_{job}_{os.getpid()}'
    rows=[]
    try:
        x,q,scores,manifest=load(ds)
        if method=='nemo':
            required=int(x.nbytes*3+2*1024**3)
            if shutil.disk_usage('/dev/shm').free<required:raise RuntimeError('Insufficient isolated NeMo RAM scratch space')
        # Shared sources are read-only; all build output belongs to W3.
        runner=create(x,ds,method,k,folder)
        dump(dest/'BUILD.json',runner.preparation)
        versions={}
        for name in ['torch','numpy','semhash','usearch','nemo-curator','cuml-cu12']:
            try:versions[name]=importlib.metadata.version(name)
            except importlib.metadata.PackageNotFoundError:pass
        dump(dest/'PROVENANCE.json',dict(versions=versions,input=manifest,sources=source_snapshot(),
            cpu_affinity=sorted(os.sched_getaffinity(0)),gpu=os.getenv('CUDA_VISIBLE_DEVICES')))
        if method in ('ours','original'):knobs=[dict(top_c=tc) for tc in TCS]
        elif method=='semhash':knobs=[dict(ef_search=e,k_init=k0) for e,k0 in itertools.product(EF,EF)]
        else:knobs=[dict(clusters=k)]
        grid=list(itertools.product(DATA[ds]['batches'],DATA[ds]['taus'],knobs))
        fingerprints={};skips=[]
        for direction,configs in [('forward',grid),('reverse',grid[::-1])]:
            for b,tau,knob in configs:
                query=np.ascontiguousarray(q[:b]);truth=scores[:b]>=tau
                cid=f'b{b}_t{tau}_'+('_'.join(f'{key}{v}' for key,v in knob.items()))
                state.update(status='query',direction=direction,configuration=cid,completed_calls=len(rows),updated=time.time());dump(status,state)
                if method=='nemo':
                    memory=runner.preflight(query)
                    if not memory['fits']:
                        skips.append(dict(configuration=cid,direction=direction,reason='insufficient_memory',preflight=memory));continue
                for rep in range(-2,5):
                    print(job,direction,cid,rep,flush=True)
                    flags,elapsed,diag=invoke(runner,query,tau,method,knob)
                    validate(x,query,flags,diag,truth)
                    sha=hashlib.sha256(flags.tobytes()).hexdigest()
                    if cid in fingerprints:assert fingerprints[cid]==sha,'Repeated flag outputs differ'
                    else:
                        fingerprints[cid]=sha
                        with gzip.open(dest/f'{cid}_DECISIONS.csv.gz','wt',newline='') as f:
                            writer=csv.writer(f);writer.writerow(['query_id','duplicate','truth','witness','cosine'])
                            writer.writerows(zip(range(b),flags.astype('i1'),truth.astype('i1'),diag['witness'],diag['scores']))
                    if rep<0:continue
                    rows.append(dict(dataset=ds,method=method,batch=b,tau=tau,configuration=cid,direction=direction,rep=rep,
                        **knob,seconds=elapsed,qps=b/elapsed,**decision_metrics(flags,truth),flags_sha256=sha,
                        dense_matrix_entries=diag.get('dense_matrix_entries'),touched_clusters=diag.get('touched_clusters')))
                    rows[-1].update(requested_candidates=diag.get('requested_candidates'),returned_candidates=diag.get('returned_candidates'))
                    csv_write(dest/'RAW.csv',rows)
        dump(dest/'RESULT.json',dict(status='complete',dataset=ds,method=method,k=k,measured_calls=len(rows),skips=skips,
            preparation=runner.preparation,flags_stable=True))
        state.update(status='complete',completed_calls=len(rows),skips=skips)
        if method=='nemo':
            cp=CACHE/job;cp.mkdir(parents=True,exist_ok=True)
            shutil.copy2(folder/'partition_metadata.npz',cp/'partition_metadata.npz')
    except BaseException:
        state.update(status='failed',traceback=traceback.format_exc());raise
    finally:
        dump(status,state)
        # Only RAM intermediates created by this process; persisted metadata stays.
        if folder.exists():shutil.rmtree(folder)
        ray_folder=Path('/dev/shm')/f'w3r{os.getpid()}'
        if ray_folder.exists():shutil.rmtree(ray_folder)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['smoke','run']);p.add_argument('method',choices=['ours','original','semhash','nemo']);p.add_argument('--dataset');p.add_argument('--clusters',type=int,default=0)
    a=p.parse_args()
    if a.action=='smoke':smoke(a.method)
    else:main(a.dataset,a.method,a.clusters)
