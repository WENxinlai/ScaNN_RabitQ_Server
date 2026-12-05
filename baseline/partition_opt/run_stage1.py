"""Detached serial queue with durable per-method progress and a single GPU."""
import argparse
import fcntl
import hashlib
import os
from pathlib import Path
import subprocess
import sys
from .bench_solvers import ROOT, OUT, dump


def main():
    p=argparse.ArgumentParser(); p.add_argument('--gpu',default='6');args=p.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    lock=open(OUT/'stage1.lock','w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    production={name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in ('scann_indexing.py','gemini_quantize.py','integration_copy.py')}
    sources={str(path.relative_to(ROOT)):hashlib.sha256(path.read_bytes()).hexdigest() for path in (ROOT/'baseline/partition_opt').glob('*.py')}
    for name in ('baseline/index_build_kernels/optimized.py','baseline/index_build_kernels/incremental.py','baseline/index_build_kernels/ops.cu'):
        sources[name]=hashlib.sha256((ROOT/name).read_bytes()).hexdigest()
    dump(OUT/'SOURCE_LOCK.json',dict(production=production,implementation=sources))
    jobs=[]
    for group,cases,methods in [('A2',['SIFT','LAION','GIST'],['chol_grouped','chol_cached','cg1','cg2','cg3','cg5','rank1']),
                                ('A5',['128','256','512','960','1536'],['chol_grouped','chol_cached','cg3'])]:
        jobs.extend((group,case,m) for case in cases for m in methods)
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=args.gpu,OMP_NUM_THREADS='8',MKL_NUM_THREADS='8',PYTHONUNBUFFERED='1',TORCH_CUDA_ARCH_LIST='7.0',MAX_JOBS='2')
    env['PATH']=str(Path(sys.executable).parent)+':'+env['PATH']
    done=[]
    for group,case,method in jobs:
        dest=OUT/group/case/method; dest.mkdir(parents=True,exist_ok=True)
        dump(OUT/'PROGRESS.json',dict(status='running',active=[group,case,method],completed=done,total=len(jobs),pid=os.getpid(),gpu=args.gpu))
        with open(dest/'RUN.log','w') as f:
            rc=subprocess.call([sys.executable,'-m','baseline.partition_opt.bench_solvers','--group',group,'--case',case,'--method',method],cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT)
        done.append(dict(group=group,case=case,method=method,exit_code=rc))
        print(done[-1],flush=True)
        if rc: break  # do not silently continue broken numerical/data paths
    after={name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in production}
    dump(OUT/'PROGRESS.json',dict(status='complete' if len(done)==len(jobs) and all(j['exit_code']==0 for j in done) else 'failed',completed=done,total=len(jobs),production_unchanged=after==production))


if __name__=='__main__':main()
