"""SIFT L2 self-join: official graph builders plus common output completion."""
import argparse
import ctypes
import gc
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import traceback

import numpy as np

ROOT = Path('/home/lwx')
WORK = Path('/tmp/lwx_self_join_20261031')
sys.path[:0] = [str(WORK/'build'), str(ROOT/'baseline')]
from jasper_adapter.runner import Monitor


def write(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(data, indent=2)+'\n')
    temp.replace(path)


def sha(a):
    return hashlib.sha256(np.ascontiguousarray(a).view(np.uint8)).hexdigest()


def load_sift(n):
    path = ROOT/'SIFT/sift_base.fbin'
    header = np.fromfile(path, np.int32, count=2)
    assert tuple(header) == (1000000, 128)
    x = np.fromfile(path, np.float32, count=n*128, offset=8).reshape(n,128)
    assert np.isfinite(x).all() and x.min() >= 0 and x.max() <= 255
    assert np.array_equal(x, x.astype(np.uint8).astype(np.float32))
    return x


def sync(cp):
    cp.cuda.runtime.deviceSynchronize()


def clean(cp, x, candidates, rows=None, k=10):
    """Exact FP32 L2 of raw integer SIFT; (distance, ID) stable ordering."""
    n = len(x)
    if rows is None:
        rows = cp.arange(n, dtype=cp.int64)
    output = cp.empty((len(rows),k), dtype=cp.int64)
    scores = cp.empty((len(rows),k), dtype=cp.float32)
    counts = cp.zeros(4,dtype=cp.int64)
    for a in range(0,len(rows),2048):
        r=rows[a:a+2048]
        ids=cp.sort(cp.asarray(candidates[a:a+len(r)],dtype=cp.int64),axis=1)
        invalid=(ids<0)|(ids>=n)
        own=ids==r[:,None]
        duplicate=cp.zeros_like(invalid)
        duplicate[:,1:]=ids[:,1:]==ids[:,:-1]
        counts[0]+=invalid.sum(); counts[1]+=own.sum(); counts[2]+=duplicate.sum()
        safe=cp.clip(ids,0,n-1)
        delta=x[safe]-x[r,None,:]
        dist=cp.sum(delta*delta,axis=2,dtype=cp.float32)
        dist[invalid|own|duplicate]=cp.inf
        # Raw SIFT squared distances are exact integers <2**24. Packing the
        # distance and ID gives deterministic ties without multidimensional
        # lexsort, which the installed CuPy does not implement.
        distance_key=cp.where(cp.isfinite(dist),dist,0).astype(cp.uint64)
        key=(distance_key<<cp.uint64(32)) | ids.astype(cp.uint32).astype(cp.uint64)
        key[~cp.isfinite(dist)]=cp.uint64(18446744073709551615)
        order=cp.argsort(key,axis=1)[:,:k]
        values=cp.take_along_axis(dist,order,axis=1)
        out=cp.take_along_axis(ids,order,axis=1)
        out[~cp.isfinite(values)]=-1
        counts[3]+=cp.any(~cp.isfinite(values),axis=1).sum()
        output[a:a+len(r)]=out; scores[a:a+len(r)]=values
    return output,scores,counts


def tagore(cp,x,iterations):
    import tagore_self_join
    ptrs=tagore_self_join.build(96,len(x),128,iterations,x)
    getptr=ctypes.pythonapi.PyCapsule_GetPointer
    getptr.argtypes=[ctypes.py_object,ctypes.c_char_p]
    getptr.restype=ctypes.c_void_p
    memory=cp.cuda.UnownedMemory(getptr(ptrs[0],None),len(x)*96*4,ptrs)
    graph=cp.ndarray((len(x),96),dtype=cp.uint32,memptr=cp.cuda.MemoryPointer(memory,0))
    return graph,ptrs


def run_method(cp,x,method):
    sync(cp); begin=time.perf_counter()
    owner=None
    if method=='cuvs':
        from cuvs.neighbors import nn_descent
        gx=cp.asarray(x)
        sync(cp); prepared=time.perf_counter()
        params=nn_descent.IndexParams(metric='sqeuclidean',graph_degree=64,
            intermediate_graph_degree=128,max_iterations=20,
            termination_threshold=0.001,dist_comp_dtype='fp32')
        owner=nn_descent.build(params,gx)
        # Installed Python API exposes the graph on the host. Its transfer and
        # return to device for completion are included in the task time.
        graph=cp.asarray(owner.graph)
        sync(cp); constructed=time.perf_counter()
    else:
        # The official host conversion/scaling and H2D are inside build().
        prepared=begin
        graph,owner=tagore(cp,x,20)
        sync(cp); constructed=time.perf_counter()
        gx=cp.asarray(x)  # original FP32 data for common final L2 completion
    ids,dist,counts=clean(cp,gx,graph)
    host_ids=cp.asnumpy(ids); host_dist=cp.asnumpy(dist)
    sync(cp); end=time.perf_counter()
    result=dict(total_s=end-begin, input_prepare_s=prepared-begin,
        graph_and_api_export_s=constructed-prepared,
        completion_and_output_s=end-constructed,
        raw_invalid_self_duplicates_incomplete=[int(v) for v in cp.asnumpy(counts)],
        input_sha256=sha(x), output_sha256=sha(host_ids),
        raw_graph_sha256=sha(cp.asnumpy(graph)),
        raw_graph_first32=cp.asnumpy(graph[:32]).tolist())
    return host_ids,host_dist,result


def quality(x,ids,dist):
    rows=np.arange(len(x))[:,None]
    valid=(ids>=0)&(ids<len(x))
    result=dict(shape=list(ids.shape),dtype=str(ids.dtype),invalid=int((~valid).sum()),
        self_ids=int((ids==rows).sum()),duplicates=int((np.diff(np.sort(ids,axis=1),axis=1)==0).sum()),
        finite=bool(np.isfinite(dist).all()),sorted=bool((np.diff(dist,axis=1)>=0).all()))
    selected=np.unique(np.linspace(0,len(x)-1,min(64,len(x)),dtype=int))
    if valid.all():
        exact=((x[ids[selected]].astype(np.float64)-x[selected,None,:])**2).sum(2)
        result['fp64_score_max_error']=float(np.max(np.abs(exact-dist[selected])))
    result['valid']=bool(ids.shape==(len(x),10) and not any(result[k] for k in ['invalid','self_ids','duplicates'])
        and result['finite'] and result['sorted'] and result.get('fp64_score_max_error')==0)
    return result


def exact_gt(cp,x,rows,out):
    """Full-reference exact L2, deterministic ID tie breaking, outside timing.

    SIFT's integral coordinates imply every dot product and squared distance
    fits the exact-integer range of FP32. TF32 is explicitly disabled.
    """
    from cuvs.neighbors import brute_force
    gx=cp.asarray(x); index=brute_force.build(gx,metric='sqeuclidean')
    norm=cp.sum(gx*gx,axis=1)
    all_ids=[]; all_dist=[]; boundary_rows=0; tied_pairs=0
    begin=time.perf_counter()
    for a in range(0,len(rows),128):
        rr=rows[a:a+128]; gr=cp.asarray(rr)
        _,near=brute_force.search(index,gx[gr],12)
        near=cp.asarray(near)
        ids,scores,_=clean(cp,gx,near,rows=gr)
        q=gx[gr]
        matrix=norm[gr,None]+norm[None,:]-2*(q@gx.T)
        matrix[cp.arange(len(rr)),gr]=cp.inf
        threshold=scores[:,-1]
        less=cp.asnumpy(cp.sum(matrix<threshold[:,None],axis=1))
        equal=cp.asnumpy(cp.sum(matrix==threshold[:,None],axis=1))
        assert (less<10).all() and (less+equal>=10).all()
        hi=cp.asnumpy(ids); hd=cp.asnumpy(scores)
        for j in range(len(rr)):
            if less[j]+equal[j]>10:
                choices=cp.asnumpy(cp.flatnonzero(matrix[j]<=threshold[j]))
                distances=((x[choices].astype(np.float64)-x[rr[j]])**2).sum(1)
                take=np.lexsort((choices,distances))[:10]
                hi[j]=choices[take]; hd[j]=distances[take]
                boundary_rows+=1; tied_pairs+=int(equal[j])
        all_ids.append(hi); all_dist.append(hd)
        if a%2048==0:
            write(out/'GT_PROGRESS.json',dict(done=min(a+128,len(rows)),total=len(rows),elapsed_s=time.perf_counter()-begin))
        del matrix
    gi=np.concatenate(all_ids); gd=np.concatenate(all_dist)
    # Independent exhaustive FP64 CPU check, including deterministic ties.
    selected=np.unique(np.linspace(0,len(rows)-1,min(16,len(rows)),dtype=int))
    base64=x.astype(np.float64)
    for j in selected:
        d=((base64-base64[rows[j]])**2).sum(1); d[rows[j]]=np.inf
        expected=np.lexsort((np.arange(len(x)),d))[:10]
        assert np.array_equal(gi[j],expected)
        assert np.array_equal(gd[j],d[expected])
    meta=dict(n=len(x),evaluated=len(rows),sample_seed=100,metric='raw_sift_squared_L2',
        tie_rule='distance ascending then original ID ascending',boundary_tie_rows=boundary_rows,
        boundary_tie_equal_count_sum=tied_pairs,fp64_exhaustive_rows=rows[selected].tolist(),
        input_sha256=sha(x),rows_sha256=sha(rows),gt_sha256=sha(gi),generation_s=time.perf_counter()-begin)
    return gi,gd,meta


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--method',choices=['cuvs','tagore','gt'],required=True)
    p.add_argument('--n',type=int,default=2048)
    p.add_argument('--correctness',action='store_true')
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args(); args.out.mkdir(parents=True,exist_ok=True)
    import cupy as cp
    import cuvs
    x=load_sift(args.n)
    if args.correctness:
        # Distinct IDs with identical vectors must remain valid neighbors.
        x[-16:]=x[:16]
    monitor=Monitor(os.environ.get('SELF_JOIN_GPU','0')); monitor.start()
    try:
        if args.method=='gt':
            rows=np.arange(len(x)) if len(x)<=100000 else np.sort(np.random.default_rng(100).choice(len(x),10000,replace=False))
            gi,gd,meta=exact_gt(cp,x,rows,args.out)
            np.savez(args.out/'GT.npz',rows=rows,ids=gi,distances=gd)
            write(args.out/'GT.json',meta)
        else:
            # Imports, module loading, and common array operations are warmed
            # using a distinct 1024-row dataset; the measured graph is fresh.
            run_method(cp,load_sift(1024),args.method)
            gc.collect(); cp.get_default_memory_pool().free_all_blocks(); sync(cp)
            ids,dist,meta=run_method(cp,x,args.method)
            meta['quality']=quality(x,ids,dist)
            meta.update(method=args.method,n=len(x),k=10,metric='raw_sift_squared_L2',
                stage='correctness' if args.correctness else 'single_run_pilot',
                versions=dict(cuvs=cuvs.__version__,cupy=cp.__version__,cuda_runtime=cp.cuda.runtime.runtimeGetVersion()),
                runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
            np.savez(args.out/'NEIGHBORS.npz',ids=ids,distances=dist)
            if args.correctness:
                rows=np.arange(len(x))
                gi,gd,gtmeta=exact_gt(cp,x,rows,args.out)
                meta['recall_at10']=float((ids[:,:,None]==gi[:,None,:]).any(2).mean())
                meta['gt']=gtmeta
                write(args.out/'RESULT.json',meta)
                assert meta['quality']['valid'],meta['quality']
                assert meta['recall_at10']>.8,meta['recall_at10']
            write(args.out/'RESULT.json',meta)
        monitor.check()
    finally:
        monitor.finish(); write(args.out/'GPU_MONITOR.json',monitor.rows)
    print(json.dumps(dict(status='complete',method=args.method,n=args.n)),flush=True)


if __name__=='__main__':
    try:
        main()
    except Exception:
        traceback.print_exc()
        raise
