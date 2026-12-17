"""Detached serial offline jobs, no latency or QPS measurements."""
import argparse
import fcntl
import os
import signal
import subprocess
import time
import pynvml
from .common import *

def run(kind):
    lock=(OUT/'GPU.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    pynvml.nvmlInit();h=pynvml.nvmlDeviceGetHandleByUUID(GPU)
    os.sched_setaffinity(0,{24,25});(OUT/'logs').mkdir(exist_ok=True)
    if not (OUT/'PROTECTED_BEFORE.json').exists():dump(OUT/'PROTECTED_BEFORE.json',protected())
    assert protected()==json.loads((OUT/'PROTECTED_BEFORE.json').read_text())
    if kind=='spectra':
        jobs=[('spectra',r['dataset'],OUT/'spectra'/f"{r['dataset']}.json") for r in json.loads((OUT/'DATASET_INVENTORY.json').read_text())['selected_datasets']]
    else:
        assert json.loads((OUT/'PROTOCOL.json').read_text())['approved']
        jobs=[(kind,ds,OUT/kind/ds/'COMPLETE.json') for ds in DATASETS]
    env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES=GPU,OMP_NUM_THREADS='8',MKL_NUM_THREADS='8',OPENBLAS_NUM_THREADS='8',PYTHONDONTWRITEBYTECODE='1')
    dump(OUT/f'LAUNCH_{kind}.json',dict(pid=os.getpid(),sid=os.getsid(0),gpu=GPU,kind=kind,time=time.time()))
    for module,ds,done in jobs:
        if done.exists():continue
        while True:
            pids=[p.pid for p in pynvml.nvmlDeviceGetComputeRunningProcesses(h)]
            if not pids:break
            dump(OUT/'QUEUE_STATUS.json',dict(status='waiting_for_idle',kind=kind,dataset=ds,pids=pids));time.sleep(10)
        log=OUT/'logs'/f'{kind}_{ds}.log'
        with log.open('ab',buffering=0) as f:
            child=subprocess.Popen([str(PYTHON),'-B','-u','-m','V100.stpq.sec3_and_modeb_study.'+module,ds],cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
            foreign=[]
            while child.poll() is None:
                pids=[p.pid for p in pynvml.nvmlDeviceGetComputeRunningProcesses(h)];foreign=list(set(pids)-{child.pid})
                state=dict(status='running',kind=kind,dataset=ds,worker_pid=child.pid,pids=pids,log=str(log),time=time.time())
                dump(OUT/'QUEUE_STATUS.json',state)
                with (OUT/'GPU_MONITOR.jsonl').open('a') as m:m.write(json.dumps(state)+'\n')
                if foreign:os.killpg(child.pid,signal.SIGTERM);child.wait();break
                time.sleep(3)
        if child.returncode or foreign or not done.exists():
            dump(OUT/'QUEUE_STATUS.json',dict(status='failed',kind=kind,dataset=ds,returncode=child.returncode,foreign=foreign,log=str(log)));return
    assert protected()==json.loads((OUT/'PROTECTED_BEFORE.json').read_text())
    dump(OUT/f'QUEUE_{kind}_COMPLETE.json',dict(status='complete',gpu=GPU,jobs=len(jobs),remaining_pids=[p.pid for p in pynvml.nvmlDeviceGetComputeRunningProcesses(h)],time=time.time()))
    dump(OUT/'QUEUE_STATUS.json',dict(status='complete',kind=kind,time=time.time()))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('kind',choices=['spectra','offline','observations']);run(p.parse_args().kind)
