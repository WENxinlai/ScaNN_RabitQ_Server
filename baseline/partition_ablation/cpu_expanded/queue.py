"""Detached sequential CPU queue; complete partitions and point files are resumable."""
import fcntl
import json
import os
import re
import subprocess
import time
from .common import ROOT,RUN,SCANN_PY,FAISS_PY,dump,digest,affinity

def main():
    RUN.mkdir(parents=True,exist_ok=True);affinity()
    lock=(RUN/'queue.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    fixed=json.loads((RUN/'SOURCE_LOCK.json').read_text())
    for path,sha in fixed['files'].items():assert digest(path)==sha,path
    jobs=[]
    # Finish inexpensive/reference branches first. Native sequential Revisited
    # is last so its long training does not hold up other completed results.
    for ds in ('T2I','SIFT'):
        for method in ('ordinary','spherical','avq','faiss_penalty'):
            jobs.extend([(ds,method,'build'),(ds,method,'quality')])
    for method in ('ordinary','spherical','anisotropic','balanced'):
        jobs.append(('T2I','gpu_'+method,'quality'))
    for ds in ('T2I','SIFT'):
        jobs.extend([(ds,'revisited','build'),(ds,'revisited','quality')])
    done=[]
    for ds,method,action in jobs:
        for path,sha in fixed['files'].items():assert digest(path)==sha,path
        job=f'{ds}_{method}_{action}'
        dump(RUN/'PROGRESS.json',dict(status='running',job=job,pid=os.getpid(),completed=done,
                                    total_jobs=len(jobs),cpu_affinity=sorted(os.sched_getaffinity(0))))
        py=FAISS_PY if method=='faiss_penalty' and action=='build' else SCANN_PY
        env=os.environ.copy();env.update(OPENBLAS_NUM_THREADS='8',OMP_NUM_THREADS='8',MKL_NUM_THREADS='8',PYTHONUNBUFFERED='1')
        if py==SCANN_PY:env['LD_LIBRARY_PATH']=str(ROOT/'.conda/envs/cuvs_env/lib')
        else:env.pop('LD_LIBRARY_PATH',None)
        logfile=RUN/'logs'/f'{job}.log';logfile.parent.mkdir(exist_ok=True)
        start=time.time();peak=0;samples=0
        with logfile.open('a') as log:
            proc=subprocess.Popen([str(py),'-m','baseline.partition_ablation.cpu_expanded.worker',
                                   '--dataset',ds,'--method',method,'--action',action],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
            while proc.poll() is None:
                try:
                    text=open(f'/proc/{proc.pid}/status').read()
                    match=re.search(r'^VmRSS:\s+(\d+)',text,re.M)
                    if match:peak=max(peak,int(match[1]));samples+=1
                except FileNotFoundError:pass
                time.sleep(.5)
        dump(RUN/'jobs'/f'{job}.json',dict(returncode=proc.returncode,wall_s=time.time()-start,
             pid=proc.pid,python=str(py),sampled_process_rss_peak_kib=peak,samples=samples,
             memory_scope='Entire worker including data loading and audit; 500ms sampled lower bound'))
        if proc.returncode:
            dump(RUN/'PROGRESS.json',dict(status='failed',job=job,completed=done,returncode=proc.returncode));return
        if method=='revisited' and action=='build':
            rounds=re.findall(r'iterations=(\d+)',logfile.read_text())
            p=RUN/ds/'revisited_build.json';b=json.loads(p.read_text())
            b['native_reported_iterations']=int(rounds[-1]) if rounds else None;dump(p,b)
        done.append(job)
        result=subprocess.run([str(SCANN_PY),'-m','baseline.partition_ablation.cpu_expanded.summary'],cwd=ROOT,
                              env=dict(env,LD_LIBRARY_PATH=str(ROOT/'.conda/envs/cuvs_env/lib')))
        if result.returncode:raise RuntimeError('summary failed')
    dump(RUN/'PROGRESS.json',dict(status='complete',completed=done,total_jobs=len(jobs)))

if __name__=='__main__':main()
