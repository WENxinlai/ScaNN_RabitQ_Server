"""Detached serial queue; preserve partial runs and stop only owned workers."""
import fcntl
import json
import os
import signal
import subprocess
import time
from .common import *
from baseline.dedup_extensions.memory import process_tree

def occupancy():
    lines=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader,nounits'],text=True).splitlines()
    pids=[int(s.split(',')[1]) for s in lines if s.split(',')[0].strip()==GPU]
    text=subprocess.check_output(['nvidia-smi',f'--id={GPU}','--query-gpu=memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True)
    mem,util=map(int,text.strip().split(','));return pids,mem,util

def jobs():
    for ds in ['LAION','COHERE','GIST']:yield f'{ds}_ours_spherical',[ds,'ours']
    for ds in ['LAION','COHERE']:yield f'{ds}_ours_cuvs',[ds,'ours','--partition','cuvs']
    for ds in ['GIST','COHERE']:yield f'{ds}_semhash',[ds,'semhash']
    for k in KS:yield f'COHERE_nemo_k{k}',['COHERE','nemo','--clusters',str(k)]

def main():
    OUT.mkdir(parents=True,exist_ok=True);(OUT/'logs').mkdir(exist_ok=True)
    lock=(OUT/'queue.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    audit=OUT/'PROTECTED_BEFORE.json'
    if not audit.exists():dump(audit,protected())
    external=OUT/'BASELINE_WORKER.json'
    if external.exists():
        info=json.loads(external.read_text())
        process=Path('/proc')/str(info['pid'])
        while process.exists():
            try:
                if (process/'stat').read_text().split()[2]=='Z':break
                command=(process/'cmdline').read_bytes().replace(b'\0',b' ').decode()
            except FileNotFoundError:break
            if 'baseline.e2e_dedup_v3.worker' not in command:break
            dump(OUT/'QUEUE_STATUS.json',dict(status='waiting_for_confirmed_semhash_worker',job=info['job'],worker_pid=info['pid'],pid=os.getpid()))
            time.sleep(10)
        if not (OUT/'runs'/info['job']/'RESULT.json').exists():
            dump(OUT/'QUEUE_STATUS.json',dict(status='failed',job=info['job'],reason='standalone confirmed baseline failed',log=info['log']));return
    for name,args in jobs():
        result=OUT/'runs'/name/'RESULT.json'
        if result.exists():continue
        while True:
            pids,mem,util=occupancy()
            if (not pids and mem<=16 and util==0) or args[1]=='semhash':break
            dump(OUT/'QUEUE_STATUS.json',dict(status='waiting_for_exclusive_gpu',job=name,pids=pids,gpu=GPU,pid=os.getpid()));time.sleep(15)
        log=OUT/'logs'/f'{name}_{time.time_ns()}.log'
        with log.open('w') as stream:
            child=subprocess.Popen(['bash',str(HERE/'run.sh'),*args],cwd=ROOT,stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
            while child.poll() is None:
                pids,mem,util=occupancy();foreign=set(pids)-process_tree(child.pid) if args[1]!='semhash' else set()
                with (OUT/'GPU_MONITOR.jsonl').open('a') as f:f.write(json.dumps(dict(time=time.time(),job=name,worker_pid=child.pid,pids=pids,foreign=sorted(foreign),memory_MiB=mem,utilization=util))+'\n')
                if foreign:
                    os.killpg(child.pid,signal.SIGTERM);child.wait()
                    dump(OUT/'QUEUE_STATUS.json',dict(status='stopped_foreign_gpu_process',job=name,foreign=sorted(foreign)));return
                dump(OUT/'QUEUE_STATUS.json',dict(status='running',job=name,pid=os.getpid(),worker_pid=child.pid,log=str(log),updated=time.time()));time.sleep(10)
        if child.returncode or not result.exists():
            dump(OUT/'QUEUE_STATUS.json',dict(status='failed',job=name,returncode=child.returncode,log=str(log)));return
    pids,mem,util=occupancy()
    dump(OUT/'QUEUE_STATUS.json',dict(status='complete',gpu=GPU,remaining_pids=pids,memory_MiB=mem,utilization=util,pid=os.getpid()))

if __name__=='__main__':main()
