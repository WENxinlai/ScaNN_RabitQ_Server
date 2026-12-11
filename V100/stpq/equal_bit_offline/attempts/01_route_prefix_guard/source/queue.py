"""Detached serial GPU queue. Abort our worker only if a foreign GPU PID appears."""
import argparse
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
    info=smi(f'--id={gpu}','--query-gpu=index,uuid,name,memory.used,utilization.gpu','--format=csv,noheader,nounits')
    fields=[x.strip() for x in info.split(',')];uuid=fields[1]
    processes=smi('--query-compute-apps=gpu_uuid,pid,process_name,used_gpu_memory','--format=csv,noheader,nounits')
    pids=[int(line.split(',')[1]) for line in processes.splitlines() if line.split(',')[0].strip()==uuid]
    return dict(time=now(),gpu=gpu,uuid=uuid,name=fields[2],memory_mib=int(fields[3]),utilization=int(fields[4]),pids=pids)

def main(gpu):
    OUT.mkdir(parents=True,exist_ok=True);(OUT/'logs').mkdir(exist_ok=True)
    audit=dict(status='running',started_utc=now(),queue_pid=os.getpid(),session_id=os.getsid(0),
        stdin=os.readlink('/proc/self/fd/0'),gpu=gpu,jobs=[],source_hashes=source_hashes())
    def save():dump(OUT/'AUDIT.json',audit)
    child=None
    try:
        initial=snapshot(gpu);audit['initial_gpu']=initial
        assert not initial['pids'] and initial['memory_mib']<100,initial
        assert 'V100' in initial['name'],initial
        audit['protected_before']=protected_hashes();save()
        env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES=str(gpu),OMP_NUM_THREADS='8',MKL_NUM_THREADS='8',PYTHONUNBUFFERED='1')
        allowed=os.sched_getaffinity(0);chosen=set(range(16,24))&allowed
        if len(chosen)==8:os.sched_setaffinity(0,chosen)
        jobs=[('gpu_tests',['-m','baseline.stpq.equal_bit_offline.tests','--device','cuda'])]
        jobs += [(mode+'_'+ds,['-m','baseline.stpq.equal_bit_offline.worker',mode,ds]) for mode in ('preflight','run') for ds in DATASETS]
        with (OUT/'GPU_MONITOR.jsonl').open('a',buffering=1) as monitor:
            for name,args in jobs:
                assert source_hashes()==audit['source_hashes'],'source changed during experiment'
                snap=snapshot(gpu);assert not snap['pids'],snap
                job=dict(name=name,started_utc=now(),command=[str(PYTHON),*args])
                print(json.dumps(job),flush=True)
                with (OUT/'logs'/f'{name}.log').open('w') as log:
                    child=subprocess.Popen(job['command'],cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                    job['pid']=child.pid;audit['jobs'].append(job);save()
                    while child.poll() is None:
                        snap=snapshot(gpu);monitor.write(json.dumps(snap)+'\n')
                        foreign=set(snap['pids'])-{child.pid}
                        if foreign:
                            os.killpg(child.pid,signal.SIGTERM)
                            raise RuntimeError(f'Foreign GPU processes detected: {foreign}; stopped our worker only')
                        time.sleep(5)
                    job.update(returncode=child.returncode,finished_utc=now());save()
                    assert child.returncode==0,f'{name} failed: see logs/{name}.log'
                child=None
        from .report import main as report
        audit['results']=report()
        audit['unit_tests']={d:json.loads((OUT/f'UNIT_TESTS_{d}.json').read_text()) for d in ('cpu','cuda')}
        after=protected_hashes();audit['protected_unchanged']=after==audit['protected_before']
        assert audit['protected_unchanged'],'protected files changed'
        assert source_hashes()==audit['source_hashes']
        audit.update(status='pass',finished_utc=now(),final_gpu=snapshot(gpu));save()
    except BaseException as exc:
        if child is not None and child.poll() is None:
            os.killpg(child.pid,signal.SIGTERM);child.wait(timeout=30)
        audit.update(status='failed',error=str(exc),traceback=traceback.format_exc(),finished_utc=now());save()
        raise

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--gpu',type=int,default=6);args=ap.parse_args();main(args.gpu)
