"""Detached serial GPU6 execution and independent NVML sampling process."""
import fcntl
import os
import signal
import subprocess
import sys
import threading
import time
import csv
import pynvml
from .common import *
from baseline.stpq.fixed_cuvs_partition.queue import snapshot


def sample(pid,handle,path,stop):
    with path.open('w',buffering=1) as f:
        w=csv.writer(f);w.writerow(['monotonic','pid','used_gpu_bytes'])
        while not stop.is_set():
            now=time.monotonic()
            found=[p for p in pynvml.nvmlDeviceGetComputeRunningProcesses(handle) if p.pid==pid]
            if found:w.writerow([now,pid,found[0].usedGpuMemory])
            stop.wait(.01)


def locked_sources():
    paths=list(HERE.glob('*.py'))+list((ROOT/'baseline/stpq/fixed_cuvs_partition').glob('*.py'))
    paths += [ROOT/p for p in ['scann_indexing.py','gemini_quantize.py','integration_copy.py',
              'baseline/stpq/decoupled_v2.py','baseline/stpq/cuda_v2.py','baseline/stpq/decoupled.py']]
    paths += list((ROOT/'cuvs_rabitq/cpp/src/neighbors/ivf_rabitq').rglob('*.cu'))
    paths += list((ROOT/'cuvs_rabitq/cpp/src/neighbors/ivf_rabitq').rglob('*.cuh'))
    return {str(p):file_sha(p) for p in paths if p.name not in ['report.py','audit.py']}


def main():
    OUT.mkdir(parents=True,exist_ok=True);lock=(OUT/'queue.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    hashes=locked_sources();sha=file_sha(FIXED_CACHE/'libfixed.so')
    old=OUT/'SOURCE_LOCK.json'
    source=dict(hashes=hashes,binary_sha=sha)
    if old.exists():assert json.loads(old.read_text())==source,'source lock changed'
    dump(old,source)
    allowed=os.sched_getaffinity(0);cores=sorted(set(range(16,24))&allowed);assert cores
    os.sched_setaffinity(0,cores)
    env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES='6',OMP_NUM_THREADS='8',MKL_NUM_THREADS='8',OPENBLAS_NUM_THREADS='8',PYTHONUNBUFFERED='1')
    pynvml.nvmlInit();handle=pynvml.nvmlDeviceGetHandleByIndex(6)
    launch=dict(pid=os.getpid(),sid=os.getsid(0),ppid=os.getppid(),gpu=6,cpu_cores=cores,started=time.time())
    dump(OUT/'LAUNCH.json',launch);(OUT/'PID').write_text(str(os.getpid())+'\n')
    jobs=[('correctness',['smoke'],OUT/'setup/CORRECTNESS.json')]
    jobs += [(ds+'_gt',['gt',ds],OUT/'ground_truth'/ds/'RESULT.json') for ds in CONFIG]
    jobs += [(ds+'_'+method,['benchmark',ds,method],OUT/'runs'/ds/method/'RESULT.json') for ds in CONFIG for method in METHODS]
    for key,args,done in jobs:
        if done.exists() and json.loads(done.read_text())['status'] in ['complete','pass']:continue
        assert locked_sources()==hashes and file_sha(FIXED_CACHE/'libfixed.so')==sha
        while True:
            s=snapshot(6)
            if not s['processes'] and s['used_mib']==0 and s['util']==0:break
            dump(OUT/'QUEUE_STATUS.json',dict(status='waiting_for_idle_gpu',job=key,**launch));time.sleep(10)
        log=OUT/'logs'/(key+'.log');log.parent.mkdir(exist_ok=True)
        with log.open('ab',buffering=0) as f:
            p=subprocess.Popen([sys.executable,'-B','-u','-m','baseline.stpq.pure_quant_comparison.worker',*args],cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
            dump(OUT/'QUEUE_STATUS.json',dict(status='running',job=key,worker_pid=p.pid,**launch))
            stop=threading.Event();sample_path=OUT/'logs'/(key+'_NVML.csv')
            thread=threading.Thread(target=sample,args=(p.pid,handle,sample_path,stop));thread.start()
            interference=False
            while p.poll() is None:
                snap=snapshot(6)
                with (OUT/'GPU_MONITOR.jsonl').open('a') as m:m.write(json.dumps(dict(job=key,worker=p.pid,**snap))+'\n')
                if any(x['pid']!=p.pid for x in snap['processes']):
                    interference=True;os.killpg(p.pid,signal.SIGTERM);p.wait(timeout=30);break
                time.sleep(2)
            stop.set();thread.join()
        if interference or p.returncode or not done.exists():
            dump(OUT/'QUEUE_STATUS.json',dict(status='failed',job=key,returncode=p.returncode,interference=interference,log=str(log),**launch));return 1
        if args[0]=='benchmark':
            subprocess.run([sys.executable,'-B','-m','baseline.stpq.pure_quant_comparison.report'],cwd=ROOT,env=env,check=True)
    subprocess.run([sys.executable,'-B','-m','baseline.stpq.pure_quant_comparison.audit'],cwd=ROOT,env=env,check=True)
    dump(OUT/'QUEUE_STATUS.json',dict(status='complete',finished=time.time(),**launch));return 0

if __name__=='__main__':
    try:raise SystemExit(main())
    except Exception as e:
        dump(OUT/'QUEUE_ERROR.json',dict(error=repr(e),time=time.time()));raise
