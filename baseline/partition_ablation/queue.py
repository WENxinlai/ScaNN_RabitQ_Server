"""Detached, monitored, serial queue; abort on foreign GPU activity or source drift."""
import argparse
import fcntl
import hashlib
import json
import os
import subprocess
import time
from .common import ROOT,RUN,dump
from baseline.rabitq_comparison.gpu import NVML


def sources():
    files=[]
    for folder in ('baseline/partition_ablation','baseline/index_build_kernels',
                   'baseline/query_kernels','baseline/query_quantization_ablation'):
        files.extend(p for p in (ROOT/folder).iterdir() if p.suffix in ('.py','.cu','.cpp'))
    files.extend(ROOT/p for p in ('scann_indexing.py','integration_copy.py','gemini_quantize.py'))
    return {str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(files)}


def main():
    p=argparse.ArgumentParser();p.add_argument('--gpu',type=int,required=True);a=p.parse_args()
    RUN.mkdir(parents=True,exist_ok=True)
    lock=(RUN/'queue.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    for name in ('TORCH','CUVS','QUERY'):
        assert json.loads((RUN/f'SMOKE_{name}.json').read_text())['status']=='passed'
    nv=NVML();device=nv.state(a.gpu)
    frozen=sources();dump(RUN/'SOURCE_LOCK.json',frozen)
    affinity=sorted(os.sched_getaffinity(0))[:8];os.sched_setaffinity(0,affinity)
    dump(RUN/'ENVIRONMENT.json',dict(device=device,cpu_affinity=affinity,source_git_head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        note='Preexisting uncommitted production changes retained; SOURCE_LOCK identifies actual measured files.'))
    jobs=[]
    for method in ('ordinary','spherical','anisotropic','balanced'):
        for repeat in range(3):
            jobs.append((f'{method}_build_{repeat}', 'cuvs_env' if method=='balanced' else 'TCR',
                'build_worker',['--method',method,'--repeat',str(repeat)]))
        jobs.append((f'{method}_query','TCR','query_worker',['--method',method]))
    try:
        for name,envname,module,args in jobs:
            result=RUN/f'{name}.json'
            if result.exists():
                assert json.loads(result.read_text())['status']=='complete',str(result)
                continue
            while not nv.idle(a.gpu):
                dump(RUN/'PROGRESS.json',dict(status='waiting_for_gpu',job=name,gpu=a.gpu));time.sleep(30)
            assert sources()==frozen,'Source files changed; stop before mixing implementations'
            env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES=device['uuid'],TORCH_CUDA_ARCH_LIST='7.0',
                MAX_JOBS='2',OMP_NUM_THREADS='8',MKL_NUM_THREADS='8',OPENBLAS_NUM_THREADS='8')
            prefix=ROOT/'.conda/envs'/envname
            env['PATH']=str(prefix/'bin')+':/usr/local/cuda/bin:'+env.get('PATH','')
            if envname=='cuvs_env':env['LD_LIBRARY_PATH']=str(prefix/'lib')+':'+env.get('LD_LIBRARY_PATH','')
            cmd=[str(prefix/'bin/python'),'-u','-m',f'baseline.partition_ablation.{module}',*args]
            with (RUN/f'{name}.log').open('x') as log, (RUN/f'{name}.gpu.jsonl').open('x') as trace:
                child=subprocess.Popen(cmd,cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
                dump(RUN/'PROGRESS.json',dict(status='running',job=name,pid=child.pid,gpu=a.gpu))
                contamination=[];peak=0
                try:
                    while child.poll() is None:
                        state=nv.state(a.gpu);state['epoch']=time.time()
                        phase=RUN/f'{name}_PHASE.json'
                        state['phase']=json.loads(phase.read_text())['phase'] if phase.exists() else 'startup'
                        if state['phase']=='partition':peak=max(peak,state['memory_used'])
                        trace.write(json.dumps(state)+'\n');trace.flush()
                        if any(v['pid']!=child.pid for v in state['processes']):
                            contamination.append(state);child.terminate();break
                        time.sleep(.2)
                    rc=child.wait()
                except BaseException:
                    child.terminate();child.wait();raise
            dump(RUN/f'{name}_EXECUTION.json',dict(exit_code=rc,command=cmd,contamination=contamination,
                 sampled_partition_device_peak_bytes=peak,sampling_interval_s=.2,
                 peak_note='NVML sampled device usage incl CUDA context/pools; not exact active allocations'))
            assert rc==0 and not contamination,name
            assert sources()==frozen,'Source files changed during job'
            assert json.loads(result.read_text())['status']=='complete'
        subprocess.run([str(ROOT/'.conda/envs/TCR/bin/python'),'-m','baseline.partition_ablation.summarize'],cwd=ROOT,check=True)
        dump(RUN/'PROGRESS.json',dict(status='complete'))
    except BaseException as e:
        dump(RUN/'PROGRESS.json',dict(status='failed',error=repr(e)));raise


if __name__=='__main__':main()
