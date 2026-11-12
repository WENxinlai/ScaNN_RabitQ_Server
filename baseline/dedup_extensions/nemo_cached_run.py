"""Detached, serial SIFT cached-NeMo retest on the approved descending K grid."""
import argparse
import csv
import fcntl
import gzip
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import subprocess
import time
import traceback
import numpy as np
from baseline.incremental_dedup.common import ROOT, Monitor, metrics, sha_array, sha_file, write_json
from baseline.dedup_extensions.memory import MemoryMonitor

RUN=ROOT/'V100/semantic_dedup_incremental/20261112_sift_nemo_cached_v1'
CACHE=ROOT/'.cache/semantic_dedup_incremental'/RUN.name


def read(path):return json.loads(path.read_text())


def check():
    lock=read(RUN/'LOCK.json');assert lock['user_confirmed']
    for p,h in lock['source_sha256'].items():assert sha_file(p)==h,p
    return lock


def prepare():
    RUN.mkdir(parents=True,exist_ok=True);CACHE.mkdir(parents=True,exist_ok=True)
    assert not (RUN/'LOCK.json').exists()
    old=ROOT/'V100/semantic_dedup_incremental/20261111_sift_four_methods_v1'
    source={}
    files=[ROOT/f'baseline/dedup_extensions/{n}' for n in
        ['nemo_cached_adapter.py','nemo_cached_validate.py','nemo_cached_run.py','nemo_cached_report.py','worker.py','memory.py','run.sh']]
    files += [ROOT/'baseline/incremental_dedup'/n for n in ['nemo_native.py','common.py']]
    files += [ROOT/'baseline/nemo_adapter/run.sh']
    for folder in [ROOT/'.venvs/nemo_curator/lib/python3.11/site-packages/nemo_curator/stages/deduplication/semantic',
                   ROOT/'.cache/semantic_dedup_incremental/20261111_baseline_integration/nemo_overlay/nemo_curator/stages/deduplication/semantic']:
        files+=list(folder.glob('*.py'))
    for p in files:source[str(p)]=sha_file(p)
    lock=dict(user_confirmed=True,authorization='2026-11-12 user requested fixed-S NeMo adapter and SIFT retest following proposed descending-K grid',
        dataset='SIFT',tau=.95,batches=[100,1000,10000],clusters=[8000,4000,2000,1000,500,250,125,64,32,16,8,4,2,1],
        max_iter=300,tol=1e-4,seed=100,pairwise_batch_size=1024,warmups=2,repeats=5,
        precision_gate=.999,gpu_uuid='GPU-b784bec4-8a6c-c644-f478-271d959a084f',cpus=list(range(8)),
        configurations_upper_bound=42,source_sha256=source,
        prerequisite_run=str(ROOT/'V100/semantic_dedup_incremental/20261112_laion_image_dual_tau_v1'),
        original_results_sha256=sha_file(old/'nemo/RESULTS.json'),
        file_cache_policy='Warm cache, S partitions and Q in CPU memory; touched cluster transfers timed',
        timing='Host FP32 Q to host flags; routing, assembly, official full within-cluster blocks, decision and transfers included')
    write_json(RUN/'LOCK.json',lock);shutil.copy2(old/'DATA.json',RUN/'DATA.json')
    progress('prepared')


def save_flags(path,flags,truth,diag):
    with gzip.open(path,'xt',newline='') as f:
        w=csv.writer(f,lineterminator='\n');w.writerow(['query_row_id','delete','reference','score','witness_id','cluster'])
        w.writerows(zip(range(len(flags)),flags.astype('i4'),truth.astype('i4'),diag['scores'],diag['witness'],diag['labels']))


def worker(k):
    lock=check();os.sched_setaffinity(0,set(lock['cpus']))
    out=RUN/f'nemo_k{k}';out.mkdir(exist_ok=False)
    folder=CACHE/f'nemo_k{k}'
    state=dict(status='building',pid=os.getpid(),clusters=k,configs=[],lock_sha256=sha_file(RUN/'LOCK.json'))
    write_json(out/'RESULTS.json',state)
    try:
        import torch
        from baseline.dedup_extensions.nemo_cached_adapter import CachedNeMoRunner
        from baseline.dedup_extensions.worker import audit_diag
        with Monitor(out/'GPU.jsonl'),MemoryMonitor(out/'RSS.jsonl'):
            d=read(RUN/'DATA.json');assert sha_file(d['reference_path'])==d['reference_sha256']
            start=time.perf_counter();base=np.load(d['base_path']);query=np.load(d['query_path']);load_s=time.perf_counter()-start
            assert sha_array(base)==d['base_sha256'] and sha_array(query)==d['query_sha256']
            truth=np.load(d['reference_path'])['truth']
            start=time.perf_counter()
            runner=CachedNeMoRunner(base,k,folder,iterations=lock['max_iter'],batch_size=lock['pairwise_batch_size'])
            state.update(status='running',preparation=dict(**runner.preparation,host_data_load_s=load_s,
                constructor_wall_including_validation_s=time.perf_counter()-start,
                initial_observed_s=load_s+runner.preparation['build_s']))
            versions={}
            for name in ['nemo-curator','torch','numpy','cuml-cu12','cupy-cuda12x']:
                try:versions[name]=importlib.metadata.version(name)
                except importlib.metadata.PackageNotFoundError:pass
            state['versions']=versions
            write_json(out/'RESULTS.json',state)
            for b in lock['batches']:
                q=np.ascontiguousarray(query[:b]);c=dict(batch=b,knob=k,tau=lock['tau'],status='preflight',trials=[])
                state['configs'].append(c);c['memory_preflight']=runner.preflight(q)
                if not c['memory_preflight']['fits']:
                    c['status']='insufficient_memory';write_json(out/'RESULTS.json',state);continue
                for rep in range(-lock['warmups'],lock['repeats']):
                    print('nemo_cached',k,b,rep,flush=True)
                    flags,seconds,diag=runner.query(q,lock['tau'])
                    audit=audit_diag(base,q,flags,diag,lock['tau'])
                    if rep==-lock['warmups']:
                        c['validation']=runner.audit(q,flags,diag,lock['tau'])
                        assert runner.snapshot()==runner.fingerprint
                        # Release reference scratch before the next timed call.
                        torch.cuda.synchronize();torch.cuda.empty_cache()
                    name=f'b{b}_k{k}_r{rep}.csv.gz';save_flags(out/name,flags,truth[:b],diag)
                    c['trials'].append(dict(rep=rep,warmup=rep<0,seconds=seconds,qps=b/seconds,
                        **metrics(flags,truth[:b]),audit=audit,flags_file=name,flags_sha256=sha_file(out/name)))
                    c['workload']={key:diag[key] for key in ['touched_clusters','dense_matrix_entries']}
                    write_json(out/'RESULTS.json',state)
                measured=[t for t in c['trials'] if not t['warmup']];times=[t['seconds'] for t in measured]
                rr=[t['recall'] for t in measured];pp=[t['precision'] for t in measured]
                c.update(status='complete',median_s=float(np.median(times)),q1_s=float(np.quantile(times,.25)),q3_s=float(np.quantile(times,.75)),
                    qps=b/float(np.median(times)),recall=float(np.median(rr)) if None not in rr else None,
                    recall_min=min(rr) if None not in rr else None,recall_max=max(rr) if None not in rr else None,
                    precision_min=min(pp) if None not in pp else None,precision_gate_pass=all(p is not None and p>=.999 for p in pp))
                write_json(out/'RESULTS.json',state)
            assert runner.snapshot()==runner.fingerprint
            state['static_cache_unchanged']=True;check();state['status']='complete'
    except BaseException:
        state.update(status='failed',traceback=traceback.format_exc());raise
    finally:write_json(out/'RESULTS.json',state)


def progress(status,k=None,error=None):
    complete=skipped=trials=0
    for p in RUN.glob('nemo_k*/RESULTS.json'):
        s=read(p);complete+=sum(c['status']=='complete' for c in s['configs'])
        skipped+=sum(c['status']=='insufficient_memory' for c in s['configs']);trials+=sum(len(c['trials']) for c in s['configs'])
    write_json(RUN/'PROGRESS.json',dict(status=status,clusters=k,complete=complete,skipped=skipped,total=42,trials=trials,error=error,updated_unix=time.time()))
    (RUN/'PROGRESS.md').write_text('# SIFT NeMo固定历史聚类复用\n\n'
        f'状态：{status}；当前K：{k}；完成{complete}/42配置；显存跳过{skipped}；含预热调用{trials}。\n\n'
        '官方S-only KMeans一次构建；Q路由到固定簇；官方分块比较；tau=.95，Q100/1000/10000。\n'
        '正式GPU0串行，等待LAION队列结束；各K构建单列，2预热+5正式。\n'+(f'\n{error.strip()}\n' if error else ''))


def queue():
    lock=check();assert read(RUN/'VALIDATION.json')['status']=='passed'
    handle=(CACHE/'queue.lock').open('w');fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
    try:
        prior=Path(lock['prerequisite_run'])/'PROGRESS.json'
        while prior.exists() and read(prior)['status'] not in ['complete','failed']:
            progress('waiting_for_LAION_queue');time.sleep(20)
        for k in lock['clusters']:
            path=RUN/f'nemo_k{k}'/'RESULTS.json'
            if path.exists():
                if read(path)['status']=='complete':continue
                raise RuntimeError(f'Preserved unfinished job needs inspection: {path}')
            while lock['gpu_uuid'] in subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],text=True):
                progress('waiting_for_gpu',k);time.sleep(20)
            logpath=CACHE/f'nemo_k{k}.log'
            command=['bash','baseline/dedup_extensions/run.sh',lock['gpu_uuid'],'nemo','-B','-m',
                'baseline.dedup_extensions.nemo_cached_run','worker','--clusters',str(k)]
            with logpath.open('xb') as log:
                child=subprocess.Popen(command,cwd=ROOT,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
                write_json(CACHE/f'nemo_k{k}_PROCESS.json',dict(pid=child.pid,command=command,log=str(logpath)))
                while child.poll() is None:progress('running',k);time.sleep(15)
            with logpath.open('rb') as src,gzip.open(RUN/f'nemo_k{k}.log.gz','wb') as dst:shutil.copyfileobj(src,dst)
            if child.returncode:raise RuntimeError(f'K={k} failed; see {logpath}')
        progress('auditing_and_plotting')
        subprocess.run([str(ROOT/'.conda/envs/TCR/bin/python'),'-B','-m','baseline.dedup_extensions.nemo_cached_report'],cwd=ROOT,check=True)
        progress('complete')
    except BaseException:
        progress('failed',error=traceback.format_exc());raise
    try:
        if subprocess.check_output(['git','diff','--cached','--name-only'],cwd=ROOT,text=True).strip():raise RuntimeError('Other staged files; defer sync')
        subprocess.run(['git','add','--',str(RUN.relative_to(ROOT))],cwd=ROOT,check=True)
        subprocess.run(['git','diff','--cached','--check'],cwd=ROOT,check=True)
        subprocess.run(['git','commit','-m','Complete SIFT cached-NeMo descending-cluster evaluation',
            '-m','Audit saved deletion decisions against shared full-S reference; report native batched comparisons, cache reuse, memory preflights and host-to-host QPS.'],cwd=ROOT,check=True)
        commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
        result=subprocess.run(['git','push'],cwd=ROOT,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
        write_json(CACHE/'GIT_SYNC_FINAL.json',dict(status='pushed' if result.returncode==0 else 'local_commit_only',commit=commit,output=result.stdout))
    except BaseException:write_json(CACHE/'GIT_SYNC_FINAL.json',dict(status='failed',traceback=traceback.format_exc()))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','queue','worker']);p.add_argument('--clusters',type=int)
    a=p.parse_args()
    if a.action=='worker':worker(a.clusters)
    else:globals()[a.action]()
