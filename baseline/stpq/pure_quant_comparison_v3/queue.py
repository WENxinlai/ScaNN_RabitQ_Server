"""Detached, one-device serial jobs; external 10 ms NVML sampling."""
import csv
import fcntl
import os
import signal
import subprocess
import sys
import threading
import time
import pynvml
from .common import *

GPU='GPU-022330b5-aa0d-d332-e9b9-37000c182b19'

def snapshot(h):
    p=[v.pid for v in pynvml.nvmlDeviceGetComputeRunningProcesses(h)]
    mem=pynvml.nvmlDeviceGetMemoryInfo(h,version=pynvml.nvmlMemory_v2)
    return dict(pids=p,memory_mib=mem.used/2**20,utilization=pynvml.nvmlDeviceGetUtilizationRates(h).gpu)

def sample(h,pid,path,stop):
    with path.open('w',buffering=1) as f:
        w=csv.writer(f);w.writerow(['monotonic','pid','used_gpu_bytes'])
        while not stop.is_set():
            now=time.monotonic()
            for p in pynvml.nvmlDeviceGetComputeRunningProcesses(h):
                if p.pid==pid:w.writerow([now,pid,p.usedGpuMemory])
            stop.wait(.01)

def main():
    OUT.mkdir(parents=True,exist_ok=True);(OUT/'logs').mkdir(exist_ok=True)
    lock=(OUT/'queue.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    os.sched_setaffinity(0,{24,25});pynvml.nvmlInit();h=pynvml.nvmlDeviceGetHandleByUUID(GPU)
    source=own_sources();prev=OUT/'SOURCE_LOCK.json'
    if prev.exists():assert json.loads(prev.read_text())==source
    else:dump(prev,source)
    before=OUT/'PROTECTED_BEFORE.json'
    if before.exists():assert json.loads(before.read_text())==protected()
    else:dump(before,protected())
    env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES=GPU,OMP_NUM_THREADS='8',MKL_NUM_THREADS='8',OPENBLAS_NUM_THREADS='8',PYTHONUNBUFFERED='1',PYTHONDONTWRITEBYTECODE='1')
    dump(OUT/'LAUNCH.json',dict(pid=os.getpid(),sid=os.getsid(0),gpu=GPU,started=time.time(),source_sha256=source))
    jobs=[('correctness',['smoke'],OUT/'setup/CORRECTNESS.json')]
    jobs += [(ds+'_'+m,['benchmark',ds,m],OUT/'runs'/ds/m/'RESULT.json') for ds in DATASETS for m in METHODS]
    for key,args,done in jobs:
        if done.exists() and json.loads(done.read_text()).get('status') in ['pass','complete']:continue
        assert own_sources()==source
        while True:
            s=snapshot(h)
            if not s['pids'] and s['memory_mib']<=16 and s['utilization']==0:break
            dump(OUT/'QUEUE_STATUS.json',dict(status='waiting_for_exclusive_gpu',job=key,**s));time.sleep(10)
        dest=done.parent;dest.mkdir(parents=True,exist_ok=True)
        log=OUT/'logs'/(key+'.log')
        with log.open('ab',buffering=0) as f:
            p=subprocess.Popen([sys.executable,'-B','-u','-m','baseline.stpq.pure_quant_comparison_v3.worker',*args],cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
            stop=threading.Event();t=threading.Thread(target=sample,args=(h,p.pid,dest/'NVML_SAMPLES.csv',stop));t.start()
            interference=False
            while p.poll() is None:
                s=snapshot(h);foreign=set(s['pids'])-{p.pid}
                state=dict(status='running',job=key,worker_pid=p.pid,log=str(log),time=time.time(),**s)
                dump(OUT/'QUEUE_STATUS.json',state)
                with (OUT/'GPU_MONITOR.jsonl').open('a') as fmon:fmon.write(json.dumps(state)+'\n')
                if foreign:
                    interference=True;os.killpg(p.pid,signal.SIGTERM);p.wait(timeout=30);break
                time.sleep(2)
            stop.set();t.join()
        if interference or p.returncode or not done.exists():
            dump(OUT/'QUEUE_STATUS.json',dict(status='failed',job=key,returncode=p.returncode,interference=interference,log=str(log)));return 1
    assert protected()==json.loads(before.read_text())
    dump(OUT/'QUEUE_STATUS.json',dict(status='complete',finished=time.time(),gpu=GPU,**snapshot(h)))
    return 0

if __name__=='__main__':
    try:raise SystemExit(main())
    except Exception as e:dump(OUT/'QUEUE_ERROR.json',dict(error=repr(e),time=time.time()));raise
