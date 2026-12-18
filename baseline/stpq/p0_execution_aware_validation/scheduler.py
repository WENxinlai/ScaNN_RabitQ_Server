import subprocess,signal,fcntl
import pynvml
from .common import *

def main():
    lock();f=(OUT/'scheduler.lock').open('a');fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
    pynvml.nvmlInit();devices=[]
    for i in range(pynvml.nvmlDeviceGetCount()):
        h=pynvml.nvmlDeviceGetHandleByIndex(i);name=pynvml.nvmlDeviceGetName(h)
        if 'V100' in str(name):devices.append((h,pynvml.nvmlDeviceGetUUID(h)))
    pending=['uniform_study','width_sensitivity'];running={};failures=[]
    while pending or running:
        for job in list(pending):
            if (OUT/job/'COMPLETE.json').exists():pending.remove(job);continue
            for handle,uuid in devices:
                if uuid in [r['uuid'] for r in running.values()]:continue
                # NVML includes ~274 MiB driver reservation even when nvidia-smi
                # reports zero application memory on this driver.
                if pynvml.nvmlDeviceGetComputeRunningProcesses(handle) or pynvml.nvmlDeviceGetMemoryInfo(handle).used>512*2**20:continue
                env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES=uuid,OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',PYTHONDONTWRITEBYTECODE='1')
                tag=f'{job}_{int(time.time())}';log=(OUT/'logs'/f'{tag}.log').open('ab',buffering=0)
                smoke=subprocess.run([str(PYTHON),'-B','-m','baseline.stpq.p0_execution_aware_validation.preflight','--device','cuda'],env=env,stdout=log,stderr=subprocess.STDOUT,cwd=ROOT)
                if smoke.returncode:failures.append(dict(job=job,stage='smoke',returncode=smoke.returncode));pending.remove(job);break
                if pynvml.nvmlDeviceGetComputeRunningProcesses(handle):continue
                p=subprocess.Popen([str(PYTHON),'-B','-u','-m','baseline.stpq.p0_execution_aware_validation.'+job],env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,cwd=ROOT,start_new_session=True)
                running[job]=dict(process=p,uuid=uuid,handle=handle,log=log,tag=tag,start=time.time());pending.remove(job)
                dump(OUT/'launches'/f'{tag}.json',dict(job=job,pid=p.pid,gpu_uuid=uuid,start=time.time(),source_hashes={p.name:sha(p) for p in HERE.glob('*.py')}));break
        for job,r in list(running.items()):
            p=r['process'];pids=[v.pid for v in pynvml.nvmlDeviceGetComputeRunningProcesses(r['handle'])];foreign=list(set(pids)-{p.pid})
            record=dict(job=job,pid=p.pid,gpu_uuid=r['uuid'],pids=pids,time=time.time())
            with (OUT/'GPU_MONITOR.jsonl').open('a') as m:m.write(json.dumps(record)+'\n')
            if foreign and p.poll() is None:
                os.killpg(p.pid,signal.SIGTERM);p.wait();pending.append(job)
                dump(OUT/'attempts'/f"{r['tag']}.json",dict(**record,reason='foreign_gpu_process_only_our_worker_stopped',returncode=p.returncode))
            if p.poll() is not None:
                if p.returncode and not foreign:failures.append(dict(job=job,returncode=p.returncode,log=str(OUT/'logs'/f"{r['tag']}.log")))
                dump(OUT/'launches'/f"{r['tag']}_end.json",dict(job=job,pid=p.pid,end=time.time(),returncode=p.returncode,gpu_uuid=r['uuid']))
                r['log'].close();del running[job]
        dump(OUT/'STATUS.json',dict(pending=pending,running={k:dict(pid=r['process'].pid,gpu_uuid=r['uuid']) for k,r in running.items()},failures=failures,time=time.time()))
        if pending or running:time.sleep(3)
    dump(OUT/'GPU_QUEUE_COMPLETE.json',dict(status='FAIL' if failures else 'PASS',failures=failures,time=time.time()))
if __name__=='__main__':main()
