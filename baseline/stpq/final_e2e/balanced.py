"""Runs in cuvs_env. Unified CuPy/RMM active allocation tracking, no Torch."""
import argparse,json,time,gc
from pathlib import Path
import numpy as np
import cupy as cp
import rmm
from rmm.allocators.cupy import rmm_cupy_allocator
from rmm import statistics
from cuvs.cluster import kmeans


def main(a):
    statistics.enable_statistics();cp.cuda.set_allocator(rmm_cupy_allocator)
    Path(a.cache).mkdir(parents=True,exist_ok=True)
    x=cp.asarray(np.load(a.input,mmap_mode='r'))
    def run():
        cp.cuda.runtime.deviceSynchronize();baseline=statistics.get_statistics().current_bytes
        statistics.push_statistics();start=time.perf_counter()
        params=kmeans.KMeansParams(n_clusters=a.k,hierarchical=True,hierarchical_n_iters=a.iterations,metric='sqeuclidean')
        c=cp.asarray(kmeans.fit(params,x)[0]);cp.cuda.runtime.deviceSynchronize()
        train=time.perf_counter()-start;st=time.perf_counter()
        labels,_=kmeans.predict(params,x,c);labels=cp.asarray(labels).astype(cp.int64)
        cp.cuda.runtime.deviceSynchronize();final=time.perf_counter()-st;st=time.perf_counter()
        order=cp.argsort(labels);counts=cp.bincount(labels,minlength=a.k)
        offsets=cp.concatenate((cp.zeros(1,dtype=cp.int64),counts.cumsum()))
        cp.cuda.runtime.deviceSynchronize();organize=time.perf_counter()-st;total=time.perf_counter()-start
        stats=statistics.pop_statistics()
        meta=dict(config=dict(method='balanced',k=a.k,iterations=a.iterations,initialization='native hierarchical'),
            times=dict(train_time=train,final_assign_time=final,organize_time=organize,total_partition_time=total),
            peak_active_bytes=baseline+stats.peak_bytes,input_resident_bytes=baseline,
            incremental_peak_bytes=stats.peak_bytes,memory_backend='RMM statistics + CuPy via RMM allocator',
            history=[],final_reassignment=True)
        return c,labels,meta
    z=run();del z;gc.collect();records=[]
    for i in range(3):
        c,l,meta=run();records.append(meta);print(i,meta['times'],flush=True)
        np.savez(Path(a.cache)/f'trial{i}.npz',centers=cp.asnumpy(c),labels=cp.asnumpy(l))
        del c,l;gc.collect()
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    (out/'NATIVE.json').write_text(json.dumps(dict(builds=records,version=__import__('importlib.metadata').metadata.version('cuvs-cu12')),indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--input',required=True);p.add_argument('--out',required=True);p.add_argument('--cache',required=True)
    p.add_argument('--k',type=int,default=2000);p.add_argument('--iterations',type=int,default=100);main(p.parse_args())
