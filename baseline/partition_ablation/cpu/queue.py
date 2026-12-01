import os,subprocess,sys,time,fcntl
from pathlib import Path
from baseline.partition_ablation.common import dump
from .run import RUN,METHODS

def main():
    lock=(RUN/'queue.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    os.sched_setaffinity(0,sorted(os.sched_getaffinity(0))[:8])
    for method in METHODS:
        dump(RUN/'PROGRESS.json',dict(status='running',method=method,pid=os.getpid(),cpu_affinity=sorted(os.sched_getaffinity(0))))
        with (RUN/f'{method}.log').open('w') as log:
            p=subprocess.run([sys.executable,'-m','baseline.partition_ablation.cpu.run','--method',method],stdout=log,stderr=subprocess.STDOUT)
        if p.returncode:
            dump(RUN/'PROGRESS.json',dict(status='failed',method=method,returncode=p.returncode));return
    p=subprocess.run([sys.executable,'-m','baseline.partition_ablation.cpu.summary'])
    dump(RUN/'PROGRESS.json',dict(status='complete' if p.returncode==0 else 'summary_failed',completed=METHODS,balanced='unsupported in installed ScaNN'))
if __name__=='__main__':main()
