import argparse
import csv
import gc
import gzip
import itertools
import json
import os
import shutil
import time
import numpy as np
from .common import *
from baseline.e2e_dedup.adapters import SemHashQuery, NeMoQuery
from baseline.e2e_dedup.worker import validate
from baseline.e2e_dedup.metrics import decision_metrics

def grid(ds,method,partition,k):
    batches,taus=data_spec(ds)
    if partition=='cuvs':batches=[10000];taus=taus[:1]
    if method=='semhash' and ds=='GIST':batches=[1000];taus=[.95]
    if method=='ours':knobs=[dict(top_c=t,R=r,local_k=LK[ds]) for t in TCS for r in RS[ds]]
    elif method=='nemo':knobs=[dict(clusters=k)]
    elif ds=='GIST':knobs=[dict(ef_search=e,k_init=ki,grid_family='original') for e in OLD_EF for ki in OLD_EF]+[dict(ef_search=e,k_init=ki,grid_family='extended') for e in [128,256,512] for ki in [64,128,256]]
    else:knobs=[dict(ef_search=e,k_init=ki,grid_family='expanded') for e in EF for ki in KI]
    return [(b,t,kn) for b in batches for t in taus for kn in knobs]

def invoke(runner,q,tau,method,kn):
    if method=='ours':return runner.query(q,tau,kn['top_c'],kn['R'])
    if method=='semhash':return runner.query(q,tau,kn['ef_search'],kn['k_init'])
    return runner.query(q,tau)

def gpu_score_audit(runner,q):
    import torch
    from baseline.stpq.equal_bit_p06.codec import unpack
    idx=runner.idx; ds=runner.ds; qq=torch.from_numpy(q[:64]).cuda(); results=[]
    for tc in [1,4,32 if ds=='LAION' else (96 if ds=='COHERE' else 64),2000]:
        r=min(max(RS[ds]),tc*LK[ds]); ids,ss,e=runner.module.search(idx,qq,tc,r,LK[ds],runner.mode,details=True)
        rows=e['candidates'].long();valid=rows>=0;safe=rows.clamp_min(0);qr=e['qr'];h=idx['dh']
        flat=safe.flatten(); dm=SPECS[ds][0][1];df=SPECS[ds][0][2];bf=SPECS[ds][1][2]
        mid=idx['mid'][flat].float().reshape(*safe.shape,dm)-127.5
        far=(unpack(idx['far'][flat],bf,df).float()-((1<<bf)-1)/2).reshape(*safe.shape,df)
        ref=e['head_scores']+(mid*qr[:,None,SPECS[ds][0][0]:sum(SPECS[ds][0][:2])]).sum(-1)*idx['scale_mid'][safe]
        # LAION Stage 1 already includes its 8-bit middle segment.
        if ds=='LAION':ref=e['head_scores']
        ref=ref+(far*qr[:,None,-df:]).sum(-1)*idx['scale_far'][safe]+idx['beta_aux'][safe].float()
        if runner.mode==2:
            ref=ref-idx['beta_head'][safe].float()+((qr[:,:h]-qr[:,:h].half().float())[:,None]*idx['head'][safe].float()).sum(-1)
        error=float((ref-e['rerank_scores'])[valid].abs().max());assert error<3e-6,(tc,error)
        assert bool(((ids>=0)&(ids<len(runner.base))).all())
        results.append(dict(top_c=tc,R=r,max_score_error=error))
    return dict(status='pass',rows=results,reference='Independent PyTorch unpack and score formula; includes bias mode and FP16 query compensation')

def main(ds,method,partition,k):
    configure(method!='semhash')
    name=f'{ds}_{method}_{partition}' if method=='ours' else f'{ds}_{method}'+(f'_k{k}' if method=='nemo' else '')
    dest=OUT/'runs'/name;dest.mkdir(parents=True,exist_ok=True)
    if (dest/'RESULT.json').exists():return
    assert not (dest/'RAW.csv').exists(),'Partial run requires explicit recovery; never overwrite raw observations'
    dump(dest/'STATUS.json',dict(status='building',pid=os.getpid()))
    x,q,truth_score,hashes=load(ds);dump(dest/'PROVENANCE.json',dict(inputs=hashes,sources=sources(),pid=os.getpid(),gpu=os.environ.get('CUDA_VISIBLE_DEVICES'),cpu_affinity=sorted(os.sched_getaffinity(0))))
    folder=Path('/dev/shm')/f'lwx_p2b_{name}_{os.getpid()}';rows=[];skips=[];digests={};front={}
    try:
        if method=='ours':
            from .build import GPUQuery
            runner=GPUQuery(x,ds,partition,dest)
            dump(dest/'CORRECTNESS.json',gpu_score_audit(runner,q))
        elif method=='semhash':
            runner=SemHashQuery(x);cp=CACHE/name;cp.mkdir(parents=True,exist_ok=True)
            graph=cp/'index.usearch';runner.native.instance.index.backend.index.save(str(graph))
            runner.preparation.update(graph_file=str(graph),graph_file_sha256=file_sha(graph),same_graph_for_all_query_grids=True)
            dump(dest/'CORRECTNESS.json',runner.audit_skip_exact(q[:16],data_spec(ds)[1][-1],64,64))
        else:
            assert shutil.disk_usage('/dev/shm').free>x.nbytes*3+2*1024**3
            runner=NeMoQuery(x,k,folder)
            runner.preparation['resident_gpu_bytes']=runner.preparation['centroid_gpu_bytes']
        dump(dest/'BUILD.json',runner.preparation)
        specs=grid(ds,method,partition,k)
        for direction,points in [('forward',specs),('reverse',specs[::-1])]:
            for pi,(batch,tau,kn) in enumerate(points):
                qq=q[:batch]; truth=truth_score[:batch]>=tau
                config=f'b{batch}_t{tau}_'+ '_'.join(f'{key}{v}' for key,v in kn.items())
                dump(dest/'STATUS.json',dict(status='query',direction=direction,point=pi,total=len(points),configuration=config,pid=os.getpid()))
                if method=='nemo':
                    if batch not in front:front[batch]=runner.preflight(qq);dump(dest/f'PREFLIGHT_{batch}.json',front[batch])
                    if not front[batch]['fits']:
                        skips.append(dict(batch=batch,tau=tau,direction=direction,reason='native_memory_preflight',required_bytes=front[batch]['required_bytes']));continue
                for _ in range(2):invoke(runner,qq,tau,method,kn)
                for rep in range(5):
                    flags,seconds,diag=invoke(runner,qq,tau,method,kn);validate(x,qq,flags,diag,truth)
                    digest=array_sha(flags)
                    if config in digests:assert digest==digests[config], 'Nondeterministic duplicate decisions'
                    else:
                        digests[config]=digest;dec=dest/'decisions';dec.mkdir(exist_ok=True)
                        with gzip.open(dec/(config+'.csv.gz'),'wt') as f:
                            w=csv.writer(f);w.writerow(['query_id','duplicate','truth','witness','score'])
                            for j in range(batch):w.writerow([j,int(flags[j]),int(truth[j]),int(diag['witness'][j]),float(diag['scores'][j]) if np.isfinite(diag['scores'][j]) else 'no_witness'])
                    row=dict(dataset=ds,method=method,partition=partition if method=='ours' else 'native',batch=batch,tau=tau,
                        configuration=config,direction=direction,rep=rep,**kn,seconds=seconds,qps=batch/seconds,
                        **decision_metrics(flags,truth),flags_sha256=digest,source='measured',source_job=name)
                    for key in ['dense_matrix_entries','requested_candidates','returned_candidates']:
                        if key in diag:row[key]=diag[key]
                    rows.append(row)
                csv_write(dest/'RAW.csv',rows)
        if method=='semhash':assert file_sha(graph)==runner.preparation['graph_file_sha256']
        if method=='nemo':
            cp=CACHE/name;cp.mkdir(parents=True,exist_ok=True);shutil.copy2(folder/'partition_metadata.npz',cp/'partition_metadata.npz')
        assert len(rows)==(len(specs)*2-len(skips))*5
        dump(dest/'RESULT.json',dict(status='complete',raw_observations=len(rows),configurations=len(digests),skips=skips,inputs=hashes))
        dump(dest/'STATUS.json',dict(status='complete',pid=os.getpid()))
    finally:
        for path in [folder,Path('/dev/shm')/f'w3r{os.getpid()}']:
            if path.exists():shutil.rmtree(path)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('dataset');p.add_argument('method');p.add_argument('--partition',default='spherical');p.add_argument('--clusters',type=int,default=0);a=p.parse_args();main(a.dataset,a.method,a.partition,a.clusters)
