"""One fresh partition per process. No quantization or query preparation inside fit."""
import argparse
import time
import importlib.metadata
import numpy as np
from .common import RUN,CACHE,dump,load_data,sha


def main():
    p=argparse.ArgumentParser();p.add_argument('--method',choices=['ordinary','spherical','anisotropic','balanced'],required=True)
    p.add_argument('--repeat',type=int,required=True);a=p.parse_args()
    out=RUN/f'{a.method}_build_{a.repeat}.json';assert not out.exists()
    x,q,gt,initial_ids,data=load_data();del q,gt
    CACHE.mkdir(parents=True,exist_ok=True)
    phase=RUN/f'{a.method}_build_{a.repeat}_PHASE.json'
    dump(phase,dict(phase='warmup'))
    if a.method=='balanced':
        import cupy as cp
        from .native import cuvs_balanced
        gx=cp.asarray(x)
        cuvs_balanced(gx[:521],8,2);cp.cuda.runtime.deviceSynchronize()
        cp.get_default_memory_pool().free_all_blocks()
        dump(phase,dict(phase='partition'))
        start=time.perf_counter()
        centers,labels,order,counts,info=cuvs_balanced(gx,2000,100)
        cp.cuda.runtime.deviceSynchronize();elapsed=time.perf_counter()-start
        dump(phase,dict(phase='audit'))
        cn,ln,ct=[cp.asnumpy(v) for v in (centers,labels,counts)]
        memory=dict(note='Native-library sampled device peak recorded separately by queue; CuPy pool excludes RMM allocations',
                    cupy_pool_reserved_bytes=cp.get_default_memory_pool().total_bytes())
        version=importlib.metadata.version('cuvs-cu12')
    else:
        import torch
        from .controlled import fit
        torch.set_num_threads(8);torch.set_grad_enabled(False);torch.backends.cuda.matmul.allow_tf32=False
        gx=torch.from_numpy(x).cuda();initial=gx[torch.from_numpy(initial_ids).cuda()]
        fit(gx[:521],gx[:8],a.method,max_iters=2)
        torch.cuda.synchronize();torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
        dump(phase,dict(phase='partition'))
        start=time.perf_counter()
        centers,labels,order,counts,info=fit(gx,initial,a.method)
        torch.cuda.synchronize();elapsed=time.perf_counter()-start
        dump(phase,dict(phase='audit'))
        memory=dict(active_peak_bytes=torch.cuda.max_memory_allocated(),reserved_peak_bytes=torch.cuda.max_memory_reserved(),
                    note='Active peak includes resident input, initial centers, and partition workspace; excludes query/GT')
        cn,ln,ct=[v.cpu().numpy() for v in (centers,labels,counts)]
        version=torch.__version__
    assert np.isfinite(cn).all() and cn.shape==(2000,200)
    assert ln.min()>=0 and ln.max()<2000 and len(ln)==1000000 and ct.sum()==1000000
    # Save all three partitions locally; no multi-GB artifacts in Git.
    cache=CACHE/f'{a.method}_{a.repeat}.npz'
    np.savez(cache,centers=cn,labels=ln,initial_ids=initial_ids)
    result=dict(status='complete',method=a.method,repeat=a.repeat,partition_s=elapsed,
        timing='resident normalized FP32 input and chosen initial centers to final assignments and inverted order/counts; includes fresh workspace, excludes IO/H2D/JIT/quality audit',
        input=data,implementation=info,version=version,memory=memory,cache=str(cache),
        centers_sha256=sha(cn),labels_sha256=sha(ln),cluster_counts=ct.tolist(),
        cluster_summary=dict(min=int(ct.min()),max=int(ct.max()),p95=float(np.percentile(ct,95)),
            cv=float(ct.std()/ct.mean()),empty=int((ct==0).sum())))
    dump(out,result);print(a.method,a.repeat,elapsed,flush=True)


if __name__=='__main__':main()
