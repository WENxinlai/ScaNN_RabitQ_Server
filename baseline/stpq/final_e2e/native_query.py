"""cuVS public GPU-resident search. Own process, CuPy/RMM active accounting."""
import argparse,gc,itertools,os,time,json
import numpy as np
import cupy as cp
import rmm
from rmm import statistics
from rmm.allocators.cupy import rmm_cupy_allocator
from .common import DIMS,OUT,CACHE,TCS,batches,dump,csv_write,recall,check_ids,provenance
from cuvs.neighbors import cagra,ivf_flat,ivf_pq

def sync():cp.cuda.runtime.deviceSynchronize()
def timing(fn):
    for _ in range(2):fn()
    sync();ts=[]
    for _ in range(3):
        st=time.perf_counter()
        for _ in range(3):fn()
        sync();ts.append((time.perf_counter()-st)/3)
    return ts

def main(ds,method,smoke=False):
    provenance()
    dest=OUT/('setup/native_smoke' if smoke else 'query')/ds/method;dest.mkdir(parents=True,exist_ok=True)
    if (dest/'RESULT.json').exists():return
    statistics.enable_statistics();cp.cuda.set_allocator(rmm_cupy_allocator)
    if smoke:
        d=DIMS[ds]
        xx=np.random.default_rng(100).normal(size=(8192,d)).astype('float32');xx/=np.linalg.norm(xx,axis=1,keepdims=True)
        qq=xx[:16].copy();gg=(qq@xx.T).argsort(1)[:,-10:][:,::-1].copy();k=32
    else:
        src=CACHE/'input'/ds;xx=np.load(src/'base.npy',mmap_mode='r');qq=np.load(src/'query.npy');gg=np.load(src/'gt.npy');k=2000
    x=cp.asarray(xx);module={'flat':ivf_flat,'pq':ivf_pq,'cagra':cagra}[method]
    build_kw=dict(metric='inner_product')
    if method=='cagra':build_kw.update(intermediate_graph_degree=64,graph_degree=32,build_algo='nn_descent',nn_descent_niter=20)
    else:
        build_kw.update(n_lists=k,kmeans_n_iters=20,kmeans_trainset_fraction=1. if method=='flat' else .5,add_data_on_build=True)
        if method=='flat':build_kw['adaptive_centers']=False
        else:build_kw.update(pq_bits=8,pq_dim=x.shape[1],codebook_kind='subspace',force_random_rotation=False)
    bp=module.IndexParams(**build_kw)
    grid=[dict(itopk_size=i,max_iterations=m,search_width=w) for i,m,w in itertools.product([32,64,128,256,512,1024],[16,32,64,128,0],[1,2,4])] if method=='cagra' else [dict(n_probes=p,**(dict(lut_dtype=dt,internal_distance_dtype='float32',coarse_search_dtype='float32',max_internal_batch_size=4096) if method=='pq' else {})) for dt in (['float32','float16'] if method=='pq' else ['none']) for p in TCS]
    if smoke:
        # Correctness readiness uses a generous budget from the approved grid.
        # The weakest approximate-search point is not a correctness oracle.
        grid=([dict(itopk_size=1024,max_iterations=0,search_width=4)]
              if method=='cagra' else [dict(grid[0],n_probes=k)])
    def search(index,q,params):
        d,i=module.search(module.SearchParams(**{k:(getattr(np,v) if k.endswith('_dtype') else v) for k,v in params.items()}),index,q,10)
        return cp.asarray(i),cp.asarray(d)
    warm=module.build(bp,x);sync();q=cp.asarray(qq[:16]);search(warm,q,grid[0]);sync();del warm,q;gc.collect();builds=[];raw=[]
    for trial in range(1 if smoke else 3):
        sync();baseline=statistics.get_statistics().current_bytes;statistics.push_statistics();start=time.perf_counter()
        idx=module.build(bp,x);sync();elapsed=time.perf_counter()-start;stats=statistics.pop_statistics()
        resident=statistics.get_statistics().current_bytes-baseline
        builds.append(dict(total_build_s=elapsed,peak_active_bytes=baseline+stats.peak_bytes,incremental_peak_bytes=stats.peak_bytes,resident_allocator_bytes=resident,resident_kind='RMM live allocation difference; opaque index buffer inventory unavailable',config=build_kw))
        if method=='cagra':
            from .cagra_memory import inventory
            builds[-1].update(inventory(idx,x,resident))
        q=cp.asarray(qq)
        if trial==0:
            for batch in ([16] if smoke else batches(ds)):
                for direction,ps in [('forward',grid),('reverse',grid[::-1])]:
                    for params in ps:
                        dump(dest/'PROGRESS.json',dict(status='query',batch=batch,direction=direction,parameters=params,pid=os.getpid()))
                        ts=timing(lambda:search(idx,q[:batch],params));ids,d=search(idx,q[:batch],params);ni=cp.asnumpy(ids);check_ids(ni,len(x));assert bool(cp.isfinite(d).all())
                        raw.append(dict(batch=batch,parameters=params,direction=direction,recall=recall(ni,gg[:batch]),trials_s=ts))
                        dump(dest/'POINTS.json',raw)
            del ids,d
        else:
            ids,dist=search(idx,q[:1000],grid[min(7,len(grid)-1)]);builds[-1]['validity_recall']=recall(cp.asnumpy(ids),gg[:1000]);del ids,dist
        del idx,q;gc.collect();sync();dump(dest/'BUILDS.json',builds)
    points=[]
    for batch in sorted({r['batch'] for r in raw}):
        for params in grid:
            rr=[r for r in raw if r['batch']==batch and r['parameters']==params];assert len(rr)==2
            sec=float(np.mean([t for r in rr for t in r['trials_s']]))
            points.append(dict(dataset=ds,method=method,batch=batch,parameters=params,recall=float(np.mean([r['recall'] for r in rr])),seconds=sec,qps=batch/sec))
    import importlib.metadata
    if smoke:assert min(p['recall'] for p in points)>.85,points
    dump(dest/'RESULT.json',dict(status='complete',dataset=ds,method=method,version=importlib.metadata.version('cuvs-cu12'),builds=builds,points=points,raw=raw))
    csv_write(dest/'POINTS.csv',points)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('dataset');p.add_argument('method');p.add_argument('--smoke',action='store_true');a=p.parse_args();main(a.dataset,a.method,a.smoke)
