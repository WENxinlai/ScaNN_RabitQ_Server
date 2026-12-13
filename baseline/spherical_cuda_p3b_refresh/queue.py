"""Detached, exclusive GPU quality-only evaluation; no training or QPS."""
import json,os,signal,subprocess,time,fcntl
import pynvml
from .common import *
from baseline.spherical_cuda.queue import snapshot
from baseline.dedup_extensions.memory import process_tree

def main():
    os.sched_setaffinity(0,{24,25});lock=(OUT/'queue.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert protected()==json.loads((OUT/'PROTECTED_BEFORE.json').read_text())
    locked=sources();dump(OUT/'SOURCE_LOCK.json',locked)
    pynvml.nvmlInit();h=pynvml.nvmlDeviceGetHandleByUUID(GPU)
    for ds in DATASETS:
        for frac in FRACS:
            name=f'{ds}_f{frac:g}'
            if (OUT/'runs'/name/'RESULT.json').exists():continue
            while True:
                pids,mem,util=snapshot(h)
                if not pids and mem<=16*2**20 and util==0:break
                dump(OUT/'QUEUE_STATUS.json',dict(status='waiting_for_idle_gpu',job=name,pids=pids));time.sleep(10)
            log=OUT/f'{name}.log'
            with log.open('w') as f:
                child=subprocess.Popen(['bash',str(HERE/'run.sh'),'baseline.spherical_cuda_p3b_refresh.worker',ds,str(frac)],cwd=ROOT,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
                while child.poll() is None:
                    pids,mem,util=snapshot(h);foreign=set(pids)-process_tree(child.pid)
                    with (OUT/'GPU_MONITOR.jsonl').open('a') as m:m.write(json.dumps(dict(time=time.time(),job=name,pid=child.pid,gpu=GPU,pids=pids,foreign=sorted(foreign)))+'\n')
                    if foreign:os.killpg(child.pid,signal.SIGTERM);child.wait();dump(OUT/'QUEUE_STATUS.json',dict(status='stopped_foreign_gpu_process',job=name));return
                    dump(OUT/'QUEUE_STATUS.json',dict(status='running',job=name,pid=child.pid));time.sleep(2)
                if child.returncode:dump(OUT/'QUEUE_STATUS.json',dict(status='failed',job=name,code=child.returncode));return
    dump(OUT/'QUEUE_STATUS.json',dict(status='complete',gpu=GPU))
if __name__=='__main__':main()
