"""Detached serial queue with independent process-memory sampling."""
import csv
import fcntl
import json
import os
import signal
import subprocess
import threading
import time
import pynvml
from .common import *
from baseline.dedup_extensions.memory import process_tree
GPU=os.environ.get("P3B_GPU",GPU)


def snapshot(handle):
    pids=[p.pid for p in pynvml.nvmlDeviceGetComputeRunningProcesses(handle)]
    # v1 includes driver-reserved FB memory, unlike nvidia-smi's used field.
    # v2 exposes application usage separately; reserved memory is not a user task.
    memory=pynvml.nvmlDeviceGetMemoryInfo(handle,version=pynvml.nvmlMemory_v2)
    return pids,memory.used,pynvml.nvmlDeviceGetUtilizationRates(handle).gpu


def sample(handle,pid,path,stop):
    with path.open('w',buffering=1) as f:
        w=csv.writer(f);w.writerow(['monotonic','pid','used_gpu_bytes'])
        while not stop.is_set():
            now=time.monotonic()
            for p in pynvml.nvmlDeviceGetComputeRunningProcesses(handle):
                if p.pid==pid:w.writerow([now,pid,p.usedGpuMemory])
            stop.wait(.01)


def main():
    OUT.mkdir(parents=True,exist_ok=True);(OUT/'logs').mkdir(exist_ok=True)
    lock=(OUT/'queue.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    os.sched_setaffinity(0,{24,25});pynvml.nvmlInit();handle=pynvml.nvmlDeviceGetHandleByUUID(GPU)
    assert json.loads((OUT/'setup/PROTOCOL_APPROVAL.json').read_text())['approved']
    before=json.loads((OUT/'PROTECTED_BEFORE.json').read_text());assert protected()==before
    for name in ['UNIT_TESTS.json','TRAINER_TESTS.json']:assert json.loads((OUT/'setup'/name).read_text())['status']=='pass'
    assert (OUT/'BATCH_LOCK.json').exists()
    locked={name:file_sha(HERE/name) for name in ['ops.cu','api.py','trainer.py','worker.py','quality.py','run.sh','common.py']}
    if (OUT/'SOURCE_LOCK.json').exists():assert json.loads((OUT/'SOURCE_LOCK.json').read_text())==locked
    else:dump(OUT/'SOURCE_LOCK.json',locked)
    dump(OUT/'LAUNCH.json',dict(pid=os.getpid(),sid=os.getsid(0),ppid=os.getppid(),gpu=GPU,sources=sources()))
    for name,ds,frac,variant in jobs():
        assert all(file_sha(HERE/n)==sha for n,sha in locked.items()),'Measured implementation changed while queue active'
        dest=OUT/'runs'/name
        if (dest/'RESULT.json').exists():continue
        dest.mkdir(parents=True,exist_ok=True)
        while True:
            pids,mem,util=snapshot(handle)
            if not pids and mem<=16*2**20 and util==0:break
            dump(OUT/'QUEUE_STATUS.json',dict(status='waiting_for_exclusive_gpu',job=name,pids=pids,memory_mib=mem/2**20,utilization=util));time.sleep(15)
        log=OUT/'logs'/f'{name}_{time.time_ns()}.log'
        with log.open('w') as f:
            child=subprocess.Popen(['bash',str(HERE/'run.sh'),'baseline.spherical_cuda_p3b.dispatch',ds,str(frac),variant],cwd=ROOT,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
            stop=threading.Event();thread=threading.Thread(target=sample,args=(handle,child.pid,dest/'NVML_SAMPLES.csv',stop),daemon=True);thread.start()
            overlap=False
            while child.poll() is None:
                pids,mem,util=snapshot(handle);foreign=set(pids)-process_tree(child.pid)
                with (OUT/'GPU_MONITOR.jsonl').open('a') as m:m.write(json.dumps(dict(time=time.time(),gpu=GPU,job=name,worker_pid=child.pid,pids=pids,foreign=sorted(foreign),memory_mib=mem/2**20))+'\n')
                if foreign:
                    os.killpg(child.pid,signal.SIGTERM);child.wait();overlap=True;break
                dump(OUT/'QUEUE_STATUS.json',dict(status='running',job=name,worker_pid=child.pid,log=str(log),updated=time.time()));time.sleep(5)
            stop.set();thread.join()
        if overlap or child.returncode or not (dest/'RESULT.json').exists():
            dump(OUT/'QUEUE_STATUS.json',dict(status='stopped_foreign_gpu_process' if overlap else 'failed',job=name,returncode=child.returncode,log=str(log)));return
    pids,mem,util=snapshot(handle)
    dump(OUT/'QUEUE_STATUS.json',dict(status='complete',gpu=GPU,remaining_pids=pids,memory_mib=mem/2**20,utilization=util))


if __name__=='__main__':main()
