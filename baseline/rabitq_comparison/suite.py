"""Detached, exclusive single-GPU queue: correctness gate then 12 fresh builds."""
import csv
import fcntl
import json
import os
from pathlib import Path
import subprocess
import time
import numpy as np
from .common import ROOT,RUN,CACHE,DATASET,METHODS,dump,digest
from .gpu import NVML
from .audit import audit


def inputs(smoke=False):
    if not smoke:
        data=json.loads((RUN/'DATA.json').read_text())
        return dict(base=Path(data['base']),centers=CACHE/'centers.f32',labels=CACHE/'labels.u32',
                    samples=CACHE/'sample_ids.u32',queries=CACHE/'query_pairs.npy')
    folder=CACHE/'smoke_input'; folder.mkdir(exist_ok=True)
    rng=np.random.default_rng(100); n,d,k=2049,json.loads((RUN/'DATA.json').read_text())['d'],17
    x=rng.normal(size=(n,d)).astype('f4'); x/=np.linalg.norm(x,axis=1,keepdims=True)
    centers=rng.normal(size=(k,d)).astype('f4')*.02
    labels=(np.arange(n)%k).astype('<u4')
    with (folder/'base.fbin').open('wb') as f:
        np.array([n,d],'<i4').tofile(f); x.tofile(f)
    centers.tofile(folder/'centers.f32'); labels.tofile(folder/'labels.u32')
    rng.choice(n,129,replace=False).astype('<u4').tofile(folder/'sample_ids.u32')
    q=rng.normal(size=(129,d)).astype('f4'); q/=np.linalg.norm(q,axis=1,keepdims=True)
    np.save(folder/'queries.npy',q,allow_pickle=False)
    return dict(base=folder/'base.fbin',centers=folder/'centers.f32',labels=folder/'labels.u32',
                samples=folder/'sample_ids.u32',queries=folder/'queries.npy')


def source_files():
    files=list((ROOT/'baseline/rabitq_comparison').glob('*.py'))+list((ROOT/'baseline/rabitq_comparison').glob('*.cu'))
    files += [ROOT/'gemini_quantize.py',ROOT/'baseline/index_build_kernels/quantize.py',
              ROOT/'baseline/index_build_kernels/optimized.py',ROOT/'baseline/index_build_kernels/ops.cu',
              ROOT/'cuvs_rabitq/cpp/build/libivf_rabitq.a',CACHE/'cuvs_worker']
    files += list((ROOT/'cuvs_rabitq/cpp/src/neighbors/ivf_rabitq/gpu_index').glob('*.cu'))
    files += list((ROOT/'cuvs_rabitq/cpp/src/neighbors/ivf_rabitq/gpu_index').glob('*.cuh'))
    return files


def freeze():
    path=RUN/'LOCK.json'
    fingerprints={str(p):digest(p) for p in source_files()}
    if path.exists():
        locked=json.loads(path.read_text()); assert fingerprints==locked['source_sha256'],'Source changed; preserve run and review before resuming'
    else:
        dump(path,dict(authorization=f'2026-11-24 user explicitly approved {DATASET} quantization comparison',dataset=DATASET,
            protocol=str(ROOT/'baseline/rabitq_comparison'/('PLAN.md' if DATASET=='T2I' else 'SIFT_PROTOCOL.md')),source_sha256=fingerprints,
            environment=dict(torch_python=str(ROOT/'.conda/envs/TCR/bin/python'),
                             cuvs_libraries=str(ROOT/'.conda/envs/cuvs_bench_env/lib')),
            methods=METHODS,repeats=3,data_sha256=digest(RUN/'DATA.json')))
    return fingerprints


def run_job(nv,gpu,method,name,data,formal):
    prefix=CACHE/name; record=RUN/'jobs'/f'{name}.json'
    if record.exists():
        prior=json.loads(record.read_text()); assert prior['status']=='complete'; return prior
    assert not Path(str(prefix)+'.json').exists(),f'Unarchived partial result: {prefix}'
    while not nv.idle(gpu):
        dump(RUN/'PROGRESS.json',dict(status='waiting_for_selected_gpu',gpu=gpu,next_job=name,epoch=time.time()))
        time.sleep(30)
    state=nv.state(gpu)
    env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES=state['uuid'],CUDA_DEVICE_ORDER='PCI_BUS_ID',
        CUDA_MODULE_LOADING='EAGER',OMP_NUM_THREADS='8',MKL_NUM_THREADS='8',OPENBLAS_NUM_THREADS='8',TORCH_CUDA_ARCH_LIST='7.0')
    env['PATH']=str(ROOT/'.conda/envs/TCR/bin')+':'+env.get('PATH','')
    if method.startswith('cuvs'):
        env['LD_LIBRARY_PATH']=str(ROOT/'.conda/envs/cuvs_bench_env/lib')+':'+env.get('LD_LIBRARY_PATH','')
        command=[str(CACHE/'cuvs_worker'),*[str(data[k]) for k in ('base','centers','labels','samples')],str(prefix),str(int(method=='cuvs_fast'))]
    else:
        command=[str(ROOT/'.conda/envs/TCR/bin/python'),'-m','baseline.rabitq_comparison.torch_worker',
                 '--method',method,'--output',str(prefix)]
        for k in ('base','centers','labels','samples'): command+=['--'+k,str(data[k])]
    dump(RUN/'PROGRESS.json',dict(status='running',job=name,gpu=gpu,formal=formal,epoch=time.time()))
    logs=RUN/'logs'; logs.mkdir(exist_ok=True)
    samples=[]; contamination=[]
    with (logs/f'{name}.log').open('x') as log, (logs/f'{name}.memory.jsonl').open('x') as trace:
        proc=subprocess.Popen(command,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
        try:
            while proc.poll() is None:
                s=nv.state(gpu); s['epoch']=time.time()
                own=next((p['bytes'] for p in s['processes'] if p['pid']==proc.pid),None)
                other=[p for p in s['processes'] if p['pid']!=proc.pid]
                s.update(worker_bytes=own,other_processes=other)
                trace.write(json.dumps(s)+'\n');trace.flush(); samples.append(s)
                if other:
                    contamination.append(s); proc.terminate(); break
                time.sleep(.02)
            rc=proc.wait()
        except BaseException:
            proc.terminate();proc.wait();raise
    if rc or contamination:
        dump(record,dict(status='failed',exit_code=rc,contamination=contamination,command=command))
        raise RuntimeError(f'{name} failed; see {logs/name}.log')
    result=json.loads(Path(str(prefix)+'.json').read_text())
    measured=[s for s in samples if result['build_start_epoch']<=s['epoch']<=result['build_end_epoch'] and s['worker_bytes'] is not None]
    quality=audit(prefix,**data,method=method)
    artifacts={str(p):digest(p) for p in CACHE.glob(name+'.*') if p.is_file()}
    result.update(formal=formal,gpu=state,command=command,audit=quality,artifacts=artifacts,
        nvml_build_samples=len(measured),nvml_build_peak_bytes=max([s['worker_bytes'] for s in measured],default=None),
        memory_note='20ms requested NVML sampling, process context/pool included, peak lower bound; audit allocations excluded')
    dump(record,result)
    return result


def assert_tcr_equal(left,right):
    for suffix in ('.codes.u8','.raw_factors.f32','.factors.f32','.rotation.f32'):
        assert digest(str(CACHE/left)+suffix)==digest(str(CACHE/right)+suffix),(suffix,left,right)


def summarize():
    rows=[]
    for method in METHODS:
        jobs=[json.loads((RUN/'jobs'/f'{method}_rep{rep}.json').read_text()) for rep in range(3)]
        assert all(j['status']=='complete' and j['audit']['status']=='passed' for j in jobs)
        t=np.array([j['total_s'] for j in jobs])
        rows.append(dict(method=method,mean_s=float(t.mean()),std_s=float(t.std(ddof=1)),median_s=float(np.median(t)),
            direction_mean=float(np.mean([j['audit']['direction_alignment']['mean'] for j in jobs])),
            ip_rmse_mean=float(np.mean([j['audit']['ip_rmse'] for j in jobs])),
            nvml_peak_MiB=max([j['nvml_build_peak_bytes']/1024**2 for j in jobs if j['nvml_build_peak_bytes'] is not None],default=None)))
    dump(RUN/'SUMMARY.json',rows)
    with (RUN/'SUMMARY.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    lines=[f'# {DATASET} 1M：量化构建对照','', '固定2000簇；每维8-bit；三个fresh构建。输入已在GPU，聚类/IO/H2D/JIT/质量审计不计入。', '',
           '| 实现 | 均值 ± 标准差(s) | 中位(s) | 方向匹配均值 | 内积RMSE均值 |',
           '|---|---:|---:|---:|---:|']
    for r in rows:
        lines.append(f"| {r['method']} | {r['mean_s']:.6f} ± {r['std_s']:.6f} | {r['median_s']:.6f} | {r['direction_mean']:.8f} | {r['ip_rmse_mean']:.8g} |")
    lines += ['', '抽样误差采用固定随机base/query配对及FP64代数审计，不是ANN Recall。各方法原生旋转和搜索策略不同；cuVS另输出粗筛系数和位打包，不能将总时间差全归因于tensor化。',
              'NVML峰值是正式区间内的采样下界；PyTorch allocator和CUDA异步池计数分别保存在jobs，不混用。分项界限见PLAN。',
              'Ours两版同旋转下抽样codes及raw/stored factors逐位一致；完整所有向量的辅助参数有限、ID布局有效。',
              '下一阶段：共同旋转/同候选t机制消融、编码器替换与同Recall查询对照，具体性能网格另行确认。']
    (RUN/'REPORT.md').write_text('\n'.join(lines)+'\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,3,figsize=(15,4))
    labels=[r['method'] for r in rows]
    for ax,key,title in zip(axes,['mean_s','ip_rmse_mean','nvml_peak_MiB'],['Fresh quantization (s)','Random-pair IP RMSE','Sampled process GPU peak (MiB)']):
        vals=[r[key] for r in rows]
        if any(v is None for v in vals): ax.text(.5,.5,'Insufficient samples',ha='center',transform=ax.transAxes)
        else:
            bars=ax.bar(labels,vals,color=['#7f7f7f','#0072B2','#E69F00','#009E73'],
                        yerr=[r['std_s'] for r in rows] if key=='mean_s' else None,capsize=3)
            ax.bar_label(bars,fmt='%.4g',padding=3);ax.margins(y=.2)
        ax.set_title(title);ax.tick_params(axis='x',rotation=25);ax.grid(axis='y',alpha=.2)
    fig.suptitle(f'{DATASET} 1M, fixed partition, 8-bit; 3 fresh builds')
    fig.tight_layout();fig.savefig(RUN/'QUANTIZATION_COMPARISON.png',dpi=180);plt.close(fig)


def main():
    RUN.mkdir(parents=True,exist_ok=True); (RUN/'jobs').mkdir(exist_ok=True)
    lock=(CACHE/'queue.lock').open('w'); fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    os.sched_setaffinity(0,sorted(os.sched_getaffinity(0))[:8])
    frozen=freeze(); data=inputs(); smoke=inputs(True); nv=NVML()
    for path,sha in json.loads((RUN/'DATA.json').read_text())['files'].items(): assert digest(path)==sha
    selected=RUN/'GPU.json'
    if selected.exists(): gpu=json.loads(selected.read_text())['index']
    else:
        while True:
            states=[nv.state(i) for i in range(len(nv.handles))]
            available=[s['index'] for s in states if not s['processes'] and s['utilization']<=5 and s['memory_used']<1024**3]
            if available:
                candidate=available[0];time.sleep(2)
                if nv.idle(candidate): gpu=candidate;dump(selected,nv.state(gpu));break
            dump(RUN/'PROGRESS.json',dict(status='waiting_for_idle_gpu',formal_completed=0,required_formal_jobs=12,gpus=states,epoch=time.time()))
            time.sleep(30)
    assert nv.state(gpu)['uuid']==json.loads(selected.read_text())['uuid']
    for method in METHODS:
        freeze();run_job(nv,gpu,method,'smoke_'+method,smoke,False)
    assert_tcr_equal('smoke_torch','smoke_fused')
    dump(RUN/'CORRECTNESS.json',dict(status='passed',methods=METHODS,n=2049,d=json.loads((RUN/'DATA.json').read_text())['d'],sample_count=129,
        tcr_reference_fused_sample_equal=True,source_sha256=frozen))
    for rep in range(3):
        order=METHODS if rep%2==0 else tuple(reversed(METHODS))
        for method in order:
            freeze();run_job(nv,gpu,method,f'{method}_rep{rep}',data,True)
        assert_tcr_equal(f'torch_rep{rep}',f'fused_rep{rep}')
        dump(RUN/'PROGRESS.json',dict(status='running',formal_completed=4*(rep+1),required_formal_jobs=12,gpu=gpu,epoch=time.time()))
    summarize();dump(RUN/'PROGRESS.json',dict(status='complete',formal_completed=12,required_formal_jobs=12,gpu=gpu,epoch=time.time()))


if __name__=='__main__':
    try: main()
    except BaseException as exc:
        dump(RUN/'ERROR.json',dict(status='failed',error=repr(exc),epoch=time.time()))
        dump(RUN/'PROGRESS.json',dict(status='failed',error=repr(exc),epoch=time.time()))
        raise
