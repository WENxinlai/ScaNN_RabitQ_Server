"""Detached exclusive-GPU7 queue. Never selects stage2's GPU6."""
import fcntl
import json
import os
import signal
import subprocess
import time
from .common import *
from baseline.dedup_extensions.memory import process_tree


def idle():
    data=subprocess.check_output(['nvidia-smi',f'--id={GPU}','--query-gpu=memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True).strip()
    memory,util=map(int,data.split(','))
    return memory<=16 and util==0,dict(memory_MiB=memory,utilization=util)


def main():
    OUT.mkdir(parents=True,exist_ok=True);(OUT/'logs').mkdir(exist_ok=True)
    lock=(OUT/'queue.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    jobs=[]
    for method in ['ours','original','semhash','nemo']:
        jobs.append((f'smoke_{method}',method,['smoke'],OUT/'setup'/f'{method}_CORRECTNESS.json'))
    for ds in ['SIFT','LAION','GIST']:
        for method in ['ours','original','semhash']:
            jobs.append((f'{ds}_{method}',method,['run','--dataset',ds],OUT/'runs'/f'{ds}_{method}'/'RESULT.json'))
    for k in KS:
        for ds in ['LAION','SIFT','GIST']:jobs.append((f'{ds}_nemo_k{k}','nemo',['run','--dataset',ds,'--clusters',str(k)],OUT/'runs'/f'{ds}_nemo_k{k}'/'RESULT.json'))
    failed=[]
    for name,method,args,result in jobs:
        if result.exists() and json.loads(result.read_text()).get('status') in ('complete','passed'):continue
        if not name.startswith('smoke_') and not (OUT/'setup'/f'{method}_CORRECTNESS.json').exists():
            failed.append(dict(job=name,reason='missing correctness gate'));continue
        while True:
            ready,gpu=idle()
            if ready or method=='semhash':break
            dump(OUT/'QUEUE_STATUS.json',dict(status='waiting_for_exclusive_gpu7',job=name,gpu=GPU,occupancy=gpu,pid=os.getpid()));time.sleep(15)
        command=['bash','baseline/e2e_dedup/run.sh',method,*args]
        log=OUT/'logs'/f'{name}_{time.time_ns()}.log'
        with log.open('w') as stream:
            child=subprocess.Popen(command,cwd=ROOT,stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
            overlap=False
            while child.poll() is None:
                apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,used_memory','--format=csv,noheader,nounits'],text=True)
                pids=[int(line.split(',')[1]) for line in apps.splitlines() if line.split(',')[0].strip()==GPU]
                foreign=set(pids)-process_tree(child.pid) if method!='semhash' else set()
                with (OUT/'GPU_MONITOR.jsonl').open('a') as monitor:
                    monitor.write(json.dumps(dict(time=time.time(),job=name,gpu=GPU,pids=pids,foreign=sorted(foreign)))+'\n')
                if foreign:
                    overlap=True;os.killpg(child.pid,signal.SIGTERM);child.wait()
                    dump(OUT/'runs'/name/'INVALID_RESOURCE_OVERLAP.json',dict(foreign=sorted(foreign),time=time.time()))
                    break
                dump(OUT/'QUEUE_STATUS.json',dict(status='running',job=name,gpu=GPU,pid=os.getpid(),worker_pid=child.pid,command=command,log=str(log),updated=time.time(),failed=failed))
                time.sleep(10)
        if child.returncode:
            failed.append(dict(job=name,returncode=child.returncode,log=str(log)))
            if name.startswith('smoke_') or overlap:
                dump(OUT/'QUEUE_STATUS.json',dict(status='correctness_failed',job=name,failed=failed));return
        if not name.startswith('smoke_'):
            subprocess.run([str(ROOT/'.conda/envs/TCR/bin/python'),'-m','baseline.e2e_dedup.report'],cwd=ROOT,check=True)
    dump(OUT/'QUEUE_STATUS.json',dict(status='complete_with_failures' if failed else 'complete',failed=failed,pid=os.getpid(),updated=time.time()))


if __name__=='__main__':main()
