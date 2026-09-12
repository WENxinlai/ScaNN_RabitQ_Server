"""Approved 2026-09-12: independent-query cosine ANNS; build and search separate."""
import argparse
from datetime import datetime, timezone
import gc
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

import numpy as np
from benchmark_similarity_join import ROOT, load_base, normalize, fingerprint, write_json, OursBackend


def recall(ids, gt, nbase):
    ids = np.asarray(ids).astype(np.int64)
    if ids.shape != gt.shape:
        raise ValueError('Result/GT shape mismatch')
    invalid = int(((ids < 0) | (ids >= nbase)).sum())
    duplicate = int((np.diff(np.sort(ids, axis=1), axis=1)==0).sum())
    # Unique result membership, so duplicate predictions cannot inflate recall.
    hits = (gt[:,:,None] == ids[:,None,:]).any(axis=2).mean(axis=1)
    return dict(recall_at_10=float(hits.mean()), invalid_ids=invalid,
                duplicate_ids=duplicate, valid=invalid==0 and duplicate==0)


def measure(fn, sync):
    for _ in range(2):
        result = fn()
    sync()
    groups=[]
    enabled=gc.isenabled()
    try:
        gc.disable()
        for _ in range(3):
            sync()
            start=time.perf_counter()
            for _ in range(3):
                result=fn()
            sync()
            groups.append((time.perf_counter()-start)/3)
    finally:
        if enabled:
            gc.enable()
    return result, groups


def prepare_gt(x, q, args, hashes):
    import torch
    torch.backends.cuda.matmul.allow_tf32=False
    torch.set_num_threads(8)
    xb=torch.from_numpy(x).cuda()
    qq=torch.from_numpy(q).cuda()
    ids, scores=[],[]
    torch.cuda.synchronize()
    start=time.perf_counter()
    for i in range(0,len(q),128):
        values, indices=(qq[i:i+128] @ xb.T).topk(10,dim=1)
        ids.append(indices.cpu().numpy())
        scores.append(values.cpu().numpy())
    ids=np.concatenate(ids); scores=np.concatenate(scores)
    metadata=dict(task='independent_query_anns', metric='cosine_normalized_ip',
                  base_shape=list(x.shape),query_shape=list(q.shape), **hashes,
                  torch=torch.__version__,tf32=False,gt_s=time.perf_counter()-start,
                  excludes_self=False, k=10)
    # A small higher-precision check reveals near-boundary ties independently
    # of ANN scoring; no self masking for an external-query workload.
    sample=np.linspace(0,len(q)-1,min(32,len(q)),dtype=np.int64)
    x64=xb.double()
    exact64=(qq[sample].double() @ x64.T).topk(10,dim=1).indices.cpu().numpy()
    metadata['fp64_check']=recall(ids[sample],exact64,len(x))
    Path(args.gt).parent.mkdir(parents=True,exist_ok=True)
    np.savez(args.gt,neighbors=ids,scores=scores,metadata=json.dumps(metadata))
    write_json(Path(args.gt).with_suffix('.json'),metadata)
    print(json.dumps(metadata),flush=True)


class Cagra:
    def __init__(self,x,q):
        import cupy as cp
        import cuvs
        import rmm
        from rmm.allocators.cupy import rmm_cupy_allocator
        from cuvs.common import Resources
        from cuvs.neighbors import cagra
        self.cp,self.module=cp,cagra
        self.pool=rmm.mr.PoolMemoryResource(rmm.mr.CudaMemoryResource(),initial_pool_size=256*1024**2)
        rmm.mr.set_current_device_resource(self.pool)
        cp.cuda.set_allocator(rmm_cupy_allocator)
        self.res=Resources()
        self.x,self.q=cp.asarray(x),cp.asarray(q)
        self.version=dict(cuvs=cuvs.__version__,cupy=cp.__version__,rmm=rmm.__version__)
        self.device=cp.cuda.runtime.getDeviceProperties(0)['name'].decode()
        self.params=dict(metric='sqeuclidean',graph_degree=32,intermediate_graph_degree=64,
                         build_algo='nn_descent',nn_descent_niter=20)
        self.detail=dict(build_params=self.params,allocator='RMM pool; CuPy RMM allocator')
        self.sync()

    def sync(self):
        self.res.sync(); self.cp.cuda.runtime.deviceSynchronize()

    def build(self):
        self.index=self.module.build(self.module.IndexParams(**self.params),self.x,resources=self.res)

    def release(self):
        del self.index
        gc.collect(); self.sync()

    def search_fn(self,batch,params):
        sp=self.module.SearchParams(algo='auto',min_iterations=0,**params)
        # Record round-trip API properties; runtime iteration counts are not
        # exposed by the Python API. Explicit limits are probed empirically.
        actual={key:getattr(sp,key) for key in params}
        if actual != params:
            raise ValueError(f'Parameter round-trip mismatch: {params} -> {actual}')
        return lambda:self.module.search(sp,self.index,self.q[:batch],10,resources=self.res)[1]

    def host(self,ids):
        return self.cp.asnumpy(self.cp.asarray(ids))


class Ggnn:
    def __init__(self,x,q):
        import torch
        import ggnn
        self.t,self.g=torch,ggnn
        torch.set_num_threads(8); torch.backends.cuda.matmul.allow_tf32=False
        ggnn.set_log_level(-1)
        self.x,self.q=torch.from_numpy(x).cuda(),torch.from_numpy(q).cuda()
        self.version=dict(torch=torch.__version__,ggnn=ggnn.__version__,
                          ggnn_commit='2d03b36362bc824e37099092eabb95172ec18b64')
        self.device=torch.cuda.get_device_name(0)
        self.params=dict(k_build=32,tau_build=.5,refinement_iterations=2)
        self.detail=dict(build_params=self.params,return_results_on_gpu=True)
        self.sync()

    def sync(self):
        self.t.cuda.synchronize()

    def build(self):
        self.index=self.g.GGNN()
        self.index.set_base(self.x); self.index.set_return_results_on_gpu(True)
        self.index.build(**self.params,measure=self.g.DistanceMeasure.Euclidean)

    def release(self):
        del self.index
        gc.collect(); self.sync()

    def search_fn(self,batch,params):
        return lambda:self.index.query(self.q[:batch],k_query=10,measure=self.g.DistanceMeasure.Euclidean,**params)[0]

    def host(self,ids):
        return ids.cpu().numpy()


def initial_grid(algorithm):
    if algorithm=='cagra':
        return [dict(itopk_size=m,max_iterations=i,search_width=1)
                for m in [32,64,128,256] for i in [1,2,4,8,16,32,64,128,0]]
    return [dict(tau_query=.6,max_iterations=i) for i in [8,16,32,64,128,256,400,1000,2000]] + [
        dict(tau_query=t,max_iterations=400) for t in [0.,.01,.025,.05,.1,.2,.4,.8,1.,1.5,2.]]


def refine_grid(algorithm,rows):
    out=[]
    good=[r for r in rows if r['valid']]
    # Add integer iteration midpoints where adjacent tested budgets bracket
    # target recalls. Other parameters remain fixed on each search trajectory.
    groupkeys=['itopk_size','search_width'] if algorithm=='cagra' else ['tau_query']
    groups={}
    for r in good:
        p=r['params']
        if p['max_iterations']==0:
            continue
        key=tuple(p[k] for k in groupkeys)
        groups.setdefault(key,[]).append(r)
    for points in groups.values():
        points.sort(key=lambda r:r['params']['max_iterations'])
        for left,right in zip(points,points[1:]):
            if any(left['recall_at_10']<target<right['recall_at_10'] for target in [.85,.9,.95,.97,.99]):
                lo,hi=left['params']['max_iterations'],right['params']['max_iterations']
                if hi-lo>1:
                    out.append(dict(left['params'],max_iterations=(lo+hi)//2))
    if algorithm=='cagra':
        for target in [.85,.9,.95,.97,.99]:
            candidates=[r for r in good if r['recall_at_10']>=target]
            if candidates:
                best=max(candidates,key=lambda r:r['qps'])
                for width in [2,4]:
                    out.append(dict(best['params'],search_width=width))
    else:
        # Refine the stopping slack as well as the iteration budget.
        by_iters={}
        for r in good:
            by_iters.setdefault(r['params']['max_iterations'],[]).append(r)
        for points in by_iters.values():
            points.sort(key=lambda r:r['params']['tau_query'])
            for left,right in zip(points,points[1:]):
                if any(left['recall_at_10']<target<right['recall_at_10'] for target in [.85,.9,.95,.97,.99]):
                    lo,hi=left['params']['tau_query'],right['params']['tau_query']
                    if hi-lo>.005:
                        out.append(dict(left['params'],tau_query=round((lo+hi)/2,6)))
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',required=True); p.add_argument('--queries',required=True)
    p.add_argument('--gt',required=True); p.add_argument('--output')
    p.add_argument('--prepare-only',action='store_true')
    p.add_argument('--algorithm',choices=['ours','cagra','ggnn'],default='cagra')
    p.add_argument('--limit',type=int,default=1000000); p.add_argument('--query-limit',type=int,default=10000)
    p.add_argument('--batch-sizes',type=int,nargs='+',default=[1000,10000])
    p.add_argument('--build-repeats',type=int,default=3)
    p.add_argument('--clusters',type=int,default=2000); p.add_argument('--kmeans-iters',type=int,default=100)
    p.add_argument('--seed',type=int,default=100)
    p.add_argument('--replay-source',help='Repeat every measured setting from a preserved run, without QPS-based selection')
    p.add_argument('--extend-budgets',action='store_true',help='Refine replay and expand graph search budgets if recall 0.99 is not reached')
    a=p.parse_args()
    if not a.prepare_only and (not a.output or Path(a.output).exists()):
        p.error('Require a new --output path')
    if a.prepare_only and Path(a.gt).exists():
        p.error('GT exists; preserve it')
    x=normalize(load_base(a.dataset,a.limit)); q=normalize(load_base(a.queries,a.query_limit))
    if len(q)<max(a.batch_sizes) or x.shape[1]!=q.shape[1]:
        p.error('Query count/dimension mismatch')
    hashes=dict(base_sha256=fingerprint(x),query_sha256=fingerprint(q))
    if a.prepare_only:
        prepare_gt(x,q,a,hashes); return
    with np.load(a.gt,allow_pickle=False) as f:
        meta=json.loads(str(f['metadata'])); gt=f['neighbors']
    assert all(meta[k]==v for k,v in hashes.items()) and meta['task']=='independent_query_anns'
    replay=None
    if a.replay_source:
        replay=json.loads(Path(a.replay_source).read_text())
        assert replay['status']=='complete' and replay['algorithm']==a.algorithm!='ours'
        assert replay['task']=='independent_query_anns' and all(replay[k]==v for k,v in hashes.items())
    r=dict(status='running',task='independent_query_anns',protocol='user_approved_2026_09_12',
           algorithm=a.algorithm,metric='cosine',base_shape=list(x.shape),query_shape=list(q.shape),
           ground_truth=meta,**hashes,command=sys.argv,started_at_utc=datetime.now(timezone.utc).isoformat(),
           cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),python=sys.executable,
           git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
           source_sha256={str(f.relative_to(ROOT)):hashlib.sha256(f.read_bytes()).hexdigest() for f in [
               Path(__file__).resolve(),ROOT/'baseline/benchmark_similarity_join.py',ROOT/'integration_copy.py',
               ROOT/'scann_indexing.py',ROOT/'gemini_quantize.py']},
           timing=dict(warmups=2,groups=3,repeats_per_group=3,statistic='arithmetic_mean',
                       excludes=['build','normalization','initial_H2D','D2H','recall','file_IO','JIT'],
                       output='GPU top10',build_repeats=a.build_repeats,query_index='last independent build'),
           builds=[],measurements=[])
    backend=OursBackend(x,a) if a.algorithm=='ours' else Cagra(x,q) if a.algorithm=='cagra' else Ggnn(x,q)
    if replay:
        assert backend.params==replay['builds'][-1]['details']['build_params']
        r['replay_source']=a.replay_source
        r['replay_source_sha256']=hashlib.sha256(Path(a.replay_source).read_bytes()).hexdigest()
    r.update(versions=backend.version,gpu=backend.device)
    write_json(a.output,r)
    for rep in range(a.build_repeats):
        backend.sync(); start=time.perf_counter()
        backend.build(); backend.sync()
        r['builds'].append(dict(seconds=time.perf_counter()-start,details=dict(backend.detail)))
        write_json(a.output,r)
        print(f'{a.algorithm} build {rep+1}/{a.build_repeats}: {r["builds"][-1]["seconds"]:.3f}s',flush=True)
        if rep<a.build_repeats-1:
            if a.algorithm=='ours':
                # Reuse the resident input; free all previous searchable state.
                for name in ['p','centers','codes','scales','norms','ids','assignments']:
                    delattr(backend,name)
                gc.collect(); backend.sync()
            else:
                backend.release()
    r['build_mean_s']=statistics.mean(b['seconds'] for b in r['builds'])
    if a.algorithm=='ours':
        t=backend.torch
        qq=t.from_numpy(q).cuda(); gg=t.from_numpy(gt).cuda()
        topcs=[8,12,16,20,24,28,32,40,48,56,64,80,96,112,128,160,192,224,256,320,384,448,512,768,1024]
        topcs=[c for c in topcs if c<=a.clusters]
        for batch in a.batch_sizes:
            folder=Path(a.output).parent/f'ours_manual_batch{batch}'
            backend.integration.benchmark_qps_recall_cuda_manual(
                qq[:batch],backend.dim,backend.p,backend.centers,backend.codes,backend.scales,backend.norms,
                backend.ids,backend.assignments,gg[:batch],target_k=10,num_clusters=a.clusters,
                bench_topc=topcs,M=3,N=3,output_dir=str(folder))
            data=json.loads((folder/'Ours.json').read_text())
            for i,topc in enumerate(data['topc']):
                r['measurements'].append(dict(batch_size=batch,params=dict(top_c=topc),
                    recall_at_10=data['recall@10'][i],qps=data['qps'][i],seconds=data['avg_time_e2e_s'][i],
                    preprocess_s=data['avg_time_query_preprocess_s'][i],pipeline_s=data['avg_time_search_pipeline_s'][i],
                    preprocess_group_seconds=data['query_preprocess_group_times_s'][i],
                    pipeline_group_seconds=data['search_pipeline_group_times_s'][i],
                    **data['output_validation'][i],source=str(folder/'Ours.json')))
            write_json(a.output,r)
    else:
        for batch in a.batch_sizes:
            seen=set(); batch_rows=[]
            def run(params,stage):
                key=json.dumps(params,sort_keys=True)
                if key in seen: return
                seen.add(key)
                fn=backend.search_fn(batch,params)
                ids,groups=measure(fn,backend.sync)
                ids=backend.host(ids)
                quality=recall(ids,gt[:batch],len(x))
                row=dict(batch_size=batch,params=params,stage=stage,seconds=statistics.mean(groups),
                         group_seconds=groups,qps=batch/statistics.mean(groups),
                         output_sha256=fingerprint(np.ascontiguousarray(ids)),**quality)
                batch_rows.append(row); r['measurements'].append(row)
                write_json(a.output,r)
                print(f'{a.algorithm} B={batch} {params} recall={quality["recall_at_10"]:.5f} qps={row["qps"]:.0f} valid={row["valid"]}',flush=True)
            if replay:
                for row in replay['measurements']:
                    if row['batch_size']==batch:
                        run(row['params'],'independent_repeat')
                if a.extend_budgets:
                    if a.algorithm=='cagra':
                        for size in [512,1024]:
                            if max(p['recall_at_10'] for p in batch_rows)>=.99:
                                break
                            for iters in [64,128,256,0]:
                                run(dict(itopk_size=size,max_iterations=iters,search_width=1),'extended_budget')
                            for width in [2,4]:
                                run(dict(itopk_size=size,max_iterations=0,search_width=width),'extended_budget')
                    elif max(p['recall_at_10'] for p in batch_rows)<.99:
                        for tau in [1.,1.5,2.]:
                            for iters in [1000,2000]:
                                run(dict(tau_query=tau,max_iterations=iters),'extended_budget')
                    for level in range(2):
                        for params in refine_grid(a.algorithm,batch_rows.copy()):
                            run(params,f'repeat_refine{level+1}')
            else:
                for params in initial_grid(a.algorithm): run(params,'initial')
                for level in range(2):
                    for params in refine_grid(a.algorithm,batch_rows.copy()): run(params,f'refine{level+1}')
    r['status']='complete'; write_json(a.output,r)


if __name__=='__main__':
    main()
