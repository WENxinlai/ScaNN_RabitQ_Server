"""One fresh self-join task and independent full-output quality audit.

Performance execution requires the separately confirmed comparison protocol.
Existing pilot runner and its measurements remain unchanged.
"""
import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import time
import numpy as np
from .runner import load_sift, write, sha, quality, clean, tagore, sync, Monitor, ROOT

GT_ROOT=ROOT/'V100/similarity_join_analysis/20261031_self_join_sift'


def baseline_task(cp,x,method,iterations):
    sync(cp); begin=time.perf_counter()
    if method=='cuvs':
        from cuvs.neighbors import nn_descent
        gx=cp.asarray(x)
        sync(cp); prepared=time.perf_counter()
        params=nn_descent.IndexParams(metric='sqeuclidean',graph_degree=64,
            intermediate_graph_degree=128,max_iterations=iterations,
            termination_threshold=.001,dist_comp_dtype='fp32')
        owner=nn_descent.build(params,gx)
        graph=cp.asarray(owner.graph)
        sync(cp); built=time.perf_counter()
    else:
        prepared=begin
        graph,owner=tagore(cp,x,iterations)
        sync(cp); built=time.perf_counter()
        gx=cp.asarray(x)
    ids,dist,counts=clean(cp,gx,graph)
    hi,hd=cp.asnumpy(ids),cp.asnumpy(dist)
    sync(cp); end=time.perf_counter()
    return hi,hd,dict(total_s=end-begin,input_prepare_s=prepared-begin,
        graph_and_api_export_s=built-prepared,completion_and_output_s=end-built,
        raw_invalid_self_duplicates_incomplete=cp.asnumpy(counts).tolist(),
        max_iterations=iterations)


def audit(x,ids,dist):
    meta=quality(x,ids,dist)
    if not meta['valid']:
        return meta
    max_error=0.
    for a in range(0,len(x),2048):
        b=min(a+2048,len(x))
        expected=((x[ids[a:b]].astype(np.float64)-x[a:b,None,:])**2).sum(2)
        max_error=max(max_error,float(np.max(np.abs(expected-dist[a:b]))))
    meta['all_scores_fp64_max_error']=max_error
    meta['valid'] &= max_error==0
    return meta


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--method',choices=['ours','cuvs','tagore'],required=True)
    p.add_argument('--n',type=int,choices=[100000,1000000],required=True)
    p.add_argument('--batch',type=int,choices=[1000,10000],default=1000)
    p.add_argument('--top-c',type=int,choices=[1,2,4,8,16,32,64,128,256,512],default=32)
    p.add_argument('--iterations',type=int,choices=[2,4,8,12,20],default=20)
    p.add_argument('--repeat',type=int,choices=[0,1,2],default=0)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--arrays',type=Path,required=True)
    a=p.parse_args(); a.out.mkdir(parents=True,exist_ok=True)
    x=load_sift(a.n)
    gt_meta=json.loads((GT_ROOT/str(a.n)/'GT.json').read_text())
    assert sha(x)==gt_meta['input_sha256']
    with np.load(GT_ROOT/str(a.n)/'GT.npz') as gt:
        rows,gt_ids,gt_dist=gt['rows'],gt['ids'],gt['distances']
    assert sha(rows)==gt_meta['rows_sha256'] and sha(gt_ids)==gt_meta['gt_sha256']
    monitor=Monitor(os.environ.get('SELF_JOIN_GPU','0')); monitor.start()
    try:
        if a.method=='ours':
            import torch
            from .ours_l2 import prepare_modules,run_task
            torch.set_num_threads(8)
            prepare_modules()
            # Distinct small warm-up index, discarded; measured index is fresh.
            run_task(load_sift(1024),a.batch,2,clusters=32,iterations=2)
            gc.collect(); torch.cuda.empty_cache(); torch.cuda.synchronize()
            ids,dist,meta=run_task(x,a.batch,a.top_c)
            versions=dict(torch=torch.__version__,cuda=torch.version.cuda)
        else:
            import cupy as cp
            import cuvs
            baseline_task(cp,load_sift(1024),a.method,a.iterations)
            gc.collect(); cp.get_default_memory_pool().free_all_blocks(); sync(cp)
            ids,dist,meta=baseline_task(cp,x,a.method,a.iterations)
            versions=dict(cupy=cp.__version__,cuvs=cuvs.__version__,cuda=cp.cuda.runtime.runtimeGetVersion())
        monitor.check()
    finally:
        monitor.finish(); write(a.out/'GPU_MONITOR.json',monitor.rows)
    meta.update(method=a.method,n=a.n,k=10,repeat=a.repeat,metric='raw_sift_squared_L2',
        input_sha256=sha(x),output_sha256=sha(ids),versions=versions,
        quality=audit(x,ids,dist),ground_truth=gt_meta)
    found=(ids[rows,:,None]==gt_ids[:,None,:]).any(2)
    meta['recall_at10']=float(found.mean())
    # All outputs have unique valid IDs if valid. Relax only the distance
    # threshold tie: every strictly closer ground-truth neighbor still counts.
    if meta['quality']['valid']:
        threshold=gt_dist[:,-1,None]
        closer_hits=(found & (dist[rows]<threshold)).sum(1)
        ties_found=(dist[rows]==threshold).sum(1)
        tie_slots=(gt_dist==threshold).sum(1)
        meta['tie_tolerant_recall_at10']=float((closer_hits+np.minimum(ties_found,tie_slots)).mean()/10)
        meta['tie_metric_definition']='exact closer hits + min(returned boundary ties, ground-truth boundary slots)'
    a.arrays.mkdir(parents=True,exist_ok=True)
    path=a.arrays/'NEIGHBORS.npz'
    np.savez_compressed(path,ids=ids,distances=dist)
    meta['neighbors_file']=str(path)
    meta['neighbors_file_sha256']=hashlib.sha256(path.read_bytes()).hexdigest()
    files=list(Path(__file__).parent.glob('*.py'))
    if a.method=='ours':
        files += [ROOT/n for n in ['scann_indexing.py','gemini_quantize.py']]
        files += list((ROOT/'baseline/index_build_kernels').glob('*.py'))
        files += list((ROOT/'baseline/index_build_kernels').glob('*.cu'))
        files += [ROOT/'baseline/query_kernels'/n for n in ['twowarp_v9.cu','prefetch_v8.cu','routing.cu','routing.py','context.py']]
    meta['source_sha256']={str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in files}
    write(a.out/'RESULT.json',meta)
    print(json.dumps({k:meta[k] for k in ['method','n','repeat','total_s','recall_at10','quality']}),flush=True)


if __name__=='__main__':
    main()
