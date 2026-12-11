"""Detached, memory-guarded serial quantization; never runs retrieval."""
import datetime
import json
import os
import signal
import subprocess
import time
import traceback
from .common import *

def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()

def snapshot(gpu):
    def smi(*args):return subprocess.check_output(['nvidia-smi',*args],text=True).strip()
    fields=[v.strip() for v in smi(f'--id={gpu}',
        '--query-gpu=index,uuid,name,memory.total,memory.free,utilization.gpu',
        '--format=csv,noheader,nounits').split(',')]
    processes=[]
    for line in smi('--query-compute-apps=gpu_uuid,pid,used_gpu_memory','--format=csv,noheader,nounits').splitlines():
        values=[v.strip() for v in line.split(',')]
        if values[0]==fields[1]:processes.append(dict(pid=int(values[1]),memory_mib=int(values[2])))
    return dict(time=now(),gpu=gpu,uuid=fields[1],name=fields[2],total_mib=int(fields[3]),
        free_mib=int(fields[4]),utilization=int(fields[5]),processes=processes)

def stop(child):
    if child.poll() is None:
        os.killpg(child.pid,signal.SIGTERM)
        try:child.wait(timeout=15)
        except subprocess.TimeoutExpired:
            os.killpg(child.pid,signal.SIGKILL);child.wait(timeout=15)

def main():
    audit=json.loads((OUT/'AUDIT.json').read_text())
    for name,sha in audit['source_hashes'].items():assert file_sha(ROOT/name)==sha,name
    assert protected()==audit['protected_before']
    frozen=audit['preserved_result_hashes']
    for name,sha in frozen.items():assert file_sha(OUT/name)==sha,name
    audit.update(status='shared_quantization_starting',source_hashes=sources(),shared_queue_pid=os.getpid(),
        shared_started_utc=now(),shared_session_id=os.getsid(0),shared_policy=dict(admission_free_mib=22528,
        stop_free_mib=4096,pytorch_allocator_fraction=.5,poll_seconds=1,scope='quantization_only'),shared_jobs=[])
    save=lambda:dump(OUT/'AUDIT.json',audit)
    save();dump(CACHE/'SYNC_STATUS.json',dict(status='paused_until_full_recall',reason='Pure quantization runs first under new authorization'))
    env=os.environ.copy();env.update(OMP_NUM_THREADS='8',MKL_NUM_THREADS='8',PYTHONUNBUFFERED='1')
    cpus=set(range(16,24))&os.sched_getaffinity(0)
    if len(cpus)==8:os.sched_setaffinity(0,cpus)
    child=None;validated=set()
    try:
        with (OUT/'SHARED_GPU_MONITOR.jsonl').open('a',buffering=1) as monitor:
            for ds in DATASETS:
                if (OUT/ds/'COMPLETE.json').exists() or (OUT/ds/'QUANT_COMPLETE.json').exists():continue
                done=False
                while not done:
                    assert sources()==audit['source_hashes']
                    chosen=None
                    for gpu in (6,7,1,5,0,2,3,4):
                        snap=snapshot(gpu)
                        if 'V100' in snap['name'] and snap['free_mib']>=22528:
                            chosen=gpu;break
                    if chosen is None:
                        audit.update(status='waiting_for_memory',pending_dataset=ds,last_resource_check_utc=now());save();time.sleep(15);continue
                    mode='quant' if chosen in validated else 'test'
                    command=[str(PYTHON),'-m','baseline.stpq.equal_bit_p06.shared_worker',mode]
                    if mode=='quant':command.append(ds)
                    env['CUDA_VISIBLE_DEVICES']=str(chosen)
                    job=dict(mode=mode,dataset=ds,gpu=chosen,started_utc=now(),admission=snap,command=command)
                    logpath=OUT/'logs'/f'shared_{len(audit["shared_jobs"])+1}_{mode}_{ds}.log'
                    job['log']=str(logpath);audit['shared_jobs'].append(job)
                    audit.update(status='shared_quantization_running',pending_dataset=ds)
                    with logpath.open('w') as log:
                        child=subprocess.Popen(command,cwd=ROOT,env=env,stdin=subprocess.DEVNULL,
                            stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                        job['pid']=child.pid;save();print(json.dumps(job),flush=True)
                        shortage=False
                        while child.poll() is None:
                            snap=snapshot(chosen);monitor.write(json.dumps(dict(worker_pid=child.pid,**snap))+'\n')
                            if snap['free_mib']<4096:shortage=True;stop(child);break
                            time.sleep(1)
                        job.update(returncode=child.returncode,finished_utc=now(),stopped_for_free_memory=shortage)
                    child=None;save()
                    if shortage:
                        job['status']='memory_guard_stopped_own_worker';save();time.sleep(15);continue
                    if job['returncode']==75:
                        audit.update(status='paused_allocator_limit',reason='Own worker OOM; complete configurations preserved');save();return
                    assert job['returncode']==0,f'Worker failed: {logpath}'
                    job['status']='complete'
                    if mode=='test':
                        result=json.loads((OUT/'SHARED_UNIT_TESTS_cuda.json').read_text());assert result['status']=='pass'
                        validated.add(chosen)
                    else:done=True
                    save()
        from .quant_report import main as report
        result=report()
        for name,sha in frozen.items():assert file_sha(OUT/name)==sha,name
        assert protected()==audit['protected_before'] and sources()==audit['source_hashes']
        result.update(protected_unchanged=True,preserved_results_unchanged=True,source_hashes=sources(),
            shared_gpu_tests=json.loads((OUT/'SHARED_UNIT_TESTS_cuda.json').read_text()))
        dump(OUT/'QUANT_AUDIT.json',result)
        audit.update(status='quantization_complete_recall_pending',quantization_results=result,
            protected_unchanged=True,preserved_results_unchanged=True,quantization_finished_utc=now())
        audit['output_hashes']={str(p.relative_to(OUT)):file_sha(p) for p in OUT.rglob('*') if p.is_file()
            and p.name!='AUDIT.json' and p.name!='SHARED_QUEUE.log'}
        save();print(audit['status'],flush=True)
    except BaseException as exc:
        if child is not None:stop(child)
        audit.update(status='failed_shared_quantization',error=str(exc),traceback=traceback.format_exc(),finished_utc=now());save();raise

if __name__=='__main__':main()
