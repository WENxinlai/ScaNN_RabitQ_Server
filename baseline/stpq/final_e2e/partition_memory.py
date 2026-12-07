"""Authorized separate memory diagnosis; no query sweeps or historical overwrites.
Worker processes build once for warmup and three times formally. Parent NVML
sampler runs independently (10ms), so CPU library GIL activity cannot pause it.
"""
import argparse,gc,json,os,subprocess,sys,time,fcntl
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'V100/e2e_final/partition_memory_diagnostic'
METHODS=['spherical_f1','spherical_f05','faiss_f1','faiss_f05','balanced']

def dump(path,z):
    path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(z,indent=2)+'\n');tmp.replace(path)

def worker(ds,method):
    import numpy as np
    dest=OUT/ds/method;dest.mkdir(parents=True,exist_ok=True)
    data=ROOT/'.cache/e2e_final/stage2_local/input'/ds/'base.npy'
    raw=np.load(data,mmap_mode='r')
    if method=='balanced':
        import cupy as cp,rmm
        from rmm import statistics
        from rmm.allocators.cupy import rmm_cupy_allocator
        from cuvs.cluster import kmeans
        statistics.enable_statistics();cp.cuda.set_allocator(rmm_cupy_allocator);x=cp.asarray(raw)
        def sync():cp.cuda.runtime.deviceSynchronize()
        def cleanup():gc.collect()
        def build():
            baseline=statistics.get_statistics().current_bytes;statistics.push_statistics();start=time.perf_counter()
            params=kmeans.KMeansParams(n_clusters=2000,hierarchical=True,hierarchical_n_iters=100,metric='sqeuclidean')
            c=cp.asarray(kmeans.fit(params,x)[0]);labels=cp.asarray(kmeans.predict(params,x,c)[0]).astype(cp.int64)
            order=cp.argsort(labels);counts=cp.bincount(labels,minlength=2000);offsets=cp.concatenate((cp.zeros(1,dtype=cp.int64),counts.cumsum()))
            sync();s=statistics.pop_statistics()
            return (c,labels,order,offsets),dict(peak_active_bytes=baseline+s.peak_bytes,input_resident_bytes=baseline,total_partition_s=time.perf_counter()-start,memory_backend='RMM live statistics')
    else:
        import torch
        from .partition import run
        torch.set_num_threads(8);torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction=False
        x=torch.from_numpy(np.array(raw,copy=True)).cuda()
        def sync():torch.cuda.synchronize()
        def cleanup():gc.collect();torch.cuda.empty_cache();sync()
        def build():
            result=run(x,method,ds);return result,result['metadata']
    for trial in [-1,0,1,2]:
        cleanup();sync();start=time.monotonic()
        result,meta=build();sync();end=time.monotonic()
        # Exclude validation and teardown from the build window.
        if method=='balanced':
            c,l,order,offsets=result;assert bool(cp.isfinite(c).all()) and int(l.min())>=0 and int(l.max())<2000
            assert int(offsets[-1])==len(x)
        else:
            assert bool(torch.isfinite(result['centers']).all()) and int(result['labels'].min())>=0 and int(result['labels'].max())<2000
            assert int(result['offsets'][-1])==len(x)
        record=dict(dataset=ds,method=method,trial=trial,start_monotonic=start,end_monotonic=end,metadata=meta,valid=True)
        dump(dest/f'TRIAL_{trial}.json',record)
        del result,meta
        if method=='balanced':del c,l,order,offsets
    dump(dest/'WORKER_DONE.json',dict(status='complete',pid=os.getpid(),shape=list(raw.shape),data=str(data)))

def queue(gpu):
    import pynvml as nv
    OUT.mkdir(parents=True,exist_ok=True);lock=(OUT/'queue.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    nv.nvmlInit();handle=nv.nvmlDeviceGetHandleByIndex(gpu)
    cpus=sorted(os.sched_getaffinity(0));cores=cpus[16:24] if len(cpus)>=24 else cpus[:8];os.sched_setaffinity(0,cores)
    dump(OUT/'LAUNCH.json',dict(pid=os.getpid(),gpu=gpu,cores=cores,sampling_interval_s=.01))
    failures=[]
    for ds in ['SIFT','LAION','GIST']:
        for method in METHODS:
            dest=OUT/ds/method
            if (dest/'RESULT.json').exists():continue
            while nv.nvmlDeviceGetComputeRunningProcesses(handle) or nv.nvmlDeviceGetMemoryInfo(handle,version=nv.nvmlMemory_v2).used>100*2**20 or nv.nvmlDeviceGetUtilizationRates(handle).gpu!=0:
                dump(OUT/'STATUS.json',dict(status='waiting_for_exclusive_gpu',gpu=gpu,dataset=ds,method=method,pid=os.getpid()));time.sleep(20)
            env=os.environ.copy();prefix=ROOT/'.conda/envs'/('cuvs_env' if method=='balanced' else 'TCR')
            env.update(CUDA_VISIBLE_DEVICES=str(gpu),OMP_NUM_THREADS='8',MKL_NUM_THREADS='8',OPENBLAS_NUM_THREADS='8',TORCH_CUDA_ARCH_LIST='7.0',MAX_JOBS='4',CUDA_HOME=str(prefix),PATH=str(prefix/'bin')+':'+env.get('PATH',''),PYTHONUNBUFFERED='1')
            if method=='balanced':env['LD_LIBRARY_PATH']=str(prefix/'lib')+':'+env.get('LD_LIBRARY_PATH','')
            dest.mkdir(parents=True,exist_ok=True);samples=[];foreign=False
            with (dest/'RUN.log').open('w') as log:
                p=subprocess.Popen([str(prefix/'bin/python'),'-u','-m','baseline.stpq.final_e2e.partition_memory','--worker',ds,method],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
                dump(OUT/'STATUS.json',dict(status='running',gpu=gpu,dataset=ds,method=method,pid=os.getpid(),worker_pid=p.pid))
                with (dest/'NVML_SAMPLES.csv').open('w') as f:
                    f.write('monotonic,process_bytes,device_bytes\n')
                    while p.poll() is None:
                        procs=nv.nvmlDeviceGetComputeRunningProcesses(handle);others=[z.pid for z in procs if z.pid!=p.pid]
                        if others:
                            foreign=True;p.terminate();dump(dest/'INVALID_RESOURCE_OVERLAP.json',dict(other_pids=others));break
                        mem=next((int(z.usedGpuMemory) for z in procs if z.pid==p.pid),None)
                        if mem is not None and mem<2**60:
                            sample=(time.monotonic(),mem,int(nv.nvmlDeviceGetMemoryInfo(handle,version=nv.nvmlMemory_v2).used));samples.append(sample);f.write(','.join(map(str,sample))+'\n')
                        time.sleep(.01)
                code=p.wait()
            if code or foreign or not (dest/'WORKER_DONE.json').exists():
                failures.append(dict(dataset=ds,method=method,code=code));dump(OUT/'FAILURES.json',failures)
                if foreign:raise RuntimeError('Foreign GPU process detected; stopped own measurement')
                continue
            rows=[]
            for trial in range(3):
                r=json.loads((dest/f'TRIAL_{trial}.json').read_text());ss=[s for s in samples if r['start_monotonic']<=s[0]<=r['end_monotonic']]
                assert ss,'No samples during formal build'
                r.update(sampled_process_peak_bytes=max(s[1] for s in ss),sampled_device_peak_bytes=max(s[2] for s in ss),sample_count=len(ss),max_sample_gap_s=max((b[0]-a[0] for a,b in zip(ss,ss[1:])),default=0))
                rows.append(r)
            dump(dest/'RESULT.json',dict(status='complete',dataset=ds,method=method,gpu=gpu,builds=rows,nvml_note='Sampled process allocation includes context and pools; lower bound on instantaneous peak, distinct from live allocations'))
            summarize()
    summarize();dump(OUT/'STATUS.json',dict(status='complete' if not failures else 'finished_with_failures',failures=failures))

def summarize():
    import numpy as np
    from baseline.stpq.plot_final_results import bars,write_csv
    from baseline.stpq.plot_style import style,PARTITION_ORDER
    rows=[];trials=[]
    for path in sorted(OUT.glob('*/*/RESULT.json')):
        z=json.loads(path.read_text());bb=z['builds'];active=[b['metadata'].get('peak_active_bytes') for b in bb]
        for b in bb:
            trials.append(dict(dataset=z['dataset'],method=z['method'],trial=b['trial'],process_peak_gib=b['sampled_process_peak_bytes']/2**30,active_peak_gib=b['metadata'].get('peak_active_bytes')/2**30 if b['metadata'].get('peak_active_bytes') is not None else None,window_s=b['end_monotonic']-b['start_monotonic'],sample_count=b['sample_count'],max_sample_gap_s=b['max_sample_gap_s']))
        rows.append(dict(dataset=z['dataset'],method=z['method'],label=style(z['method'],'partition').label,process_peak_gib=max(b['sampled_process_peak_bytes'] for b in bb)/2**30,active_peak_gib=max(active)/2**30 if all(v is not None for v in active) else None,diagnostic_mean_s=float(np.mean([b['end_monotonic']-b['start_monotonic'] for b in bb])),min_samples=min(b['sample_count'] for b in bb),max_sample_gap_s=max(b['max_sample_gap_s'] for b in bb)))
    rows.sort(key=lambda r:(['SIFT','LAION','GIST'].index(r['dataset']),PARTITION_ORDER.index(r['method'])))
    write_csv(OUT/'SUMMARY.csv',rows)
    write_csv(OUT/'TRIALS.csv',trials)
    bars(OUT,rows,['SIFT','LAION','GIST'],'process_peak_gib','Partition Construction: Sampled GPU Process Memory Peak','GiB (context + pools; requested 10ms sampling)','PROCESS_PEAK_MEMORY.png')
    bars(OUT,rows,['SIFT','LAION','GIST'],'active_peak_gib','Partition Construction: Active GPU Memory Peak','GiB (includes input; Faiss unavailable)','ACTIVE_PEAK_MEMORY.png')
    lines=['# 分区构建显存诊断','', '与原2A耗时独立。NVML进程峰值含CUDA上下文和池，是离散采样观察值；Faiss活跃峰值仍未知，不拿Torch计数代替。无额外查询扫描。','', '请求采样周期10ms，实际间隔会受调度/API影响；SUMMARY.csv记录最大间隔和样本数。每项取3次构建窗口内观察到的最大峰值，未把未完成方法计入。','', '|数据集|方法|进程采样峰值GiB|活跃峰值GiB|最大采样间隔ms|','|---|---|---:|---:|---:|']
    for r in rows:lines.append(f"|{r['dataset']}|{r['label']}|{r['process_peak_gib']:.3f}|{format(r['active_peak_gib'], '.3f') if r['active_peak_gib'] is not None else 'N/A'}|{r['max_sample_gap_s']*1000:.1f}|")
    lines+=['','## 读图结论','', '这些值衡量构建时的GPU容量需求，包含输入、临时工作区、上下文和内存池。最终查询索引常驻存储见 ../presentation/INDEX_MEMORY.png。', '补测过程的耗时只作诊断，分区速度对照仍使用原stage2A三次正式结果（../presentation/local/PARTITION_TIME.png）。','']
    for ds in ['SIFT','LAION','GIST']:
        mm={r['method']:r for r in rows if r['dataset']==ds}
        if all(k in mm for k in ['spherical_f1','faiss_f1','balanced']):
            a,b,c=[mm[k]['process_peak_gib'] for k in ['spherical_f1','faiss_f1','balanced']]
            lines.append(f'- {ds}：全量自有球面 {a:.3f} GiB；Faiss全量 {b:.3f} GiB；cuVS balanced {c:.3f} GiB。自有/Faiss={a/b:.3f}，自有/cuVS={a/c:.3f}。')
    lines+=['', 'frac=0.5同时保留原输入和抽出的训练子集，减少训练样本并不保证降低构建峰值。', '因此，耗时优势与显存优势应分别陈述；不能将活跃分配、进程采样峰值与索引存储放在同一组柱子中。']
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--gpu',type=int,default=6);p.add_argument('--worker',nargs=2);p.add_argument('--summarize',action='store_true');a=p.parse_args()
    if a.worker:worker(*a.worker)
    elif a.summarize:summarize()
    else:queue(a.gpu)
