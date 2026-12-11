import argparse
import datetime
import json
import os
import signal
import subprocess
import time
import traceback
from .common import *
from baseline.stpq.equal_bit_offline.queue import snapshot

def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()

def main(gpu):
    OUT.mkdir(parents=True,exist_ok=True);(OUT/'logs').mkdir(exist_ok=True)
    audit=dict(status='running',started_utc=now(),queue_pid=os.getpid(),session_id=os.getsid(0),
        stdin=os.readlink('/proc/self/fd/0'),gpu=gpu,jobs=[],source_hashes=sources())
    save=lambda:dump(OUT/'AUDIT.json',audit)
    child=None
    try:
        initial=snapshot(gpu);assert not initial['pids'] and initial['memory_mib']<100 and 'V100' in initial['name'],initial
        audit['initial_gpu']=initial;audit['protected_before']=protected()
        audit['unit_tests']={'cpu':json.loads((OUT/'UNIT_TESTS_cpu.json').read_text())}
        assert audit['unit_tests']['cpu']['status']=='pass';save()
        accepted=[];excluded=[]
        for ds in DATASETS:
            a,b=grid(ds);accepted+=a;excluded+=b
        write_csv(OUT/'GRID.csv',accepted);write_csv(OUT/'GRID_EXCLUDED.csv',excluded)
        env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES=str(gpu),OMP_NUM_THREADS='8',MKL_NUM_THREADS='8',PYTHONUNBUFFERED='1')
        cpus=set(range(16,24))&os.sched_getaffinity(0)
        if len(cpus)==8:os.sched_setaffinity(0,cpus)
        jobs=[('gpu_tests',['-m','baseline.stpq.equal_bit_p05.tests','--device','cuda'])]
        jobs += [(ds,['-m','baseline.stpq.equal_bit_p05.worker',ds]) for ds in DATASETS]
        with (OUT/'GPU_MONITOR.jsonl').open('a',buffering=1) as monitor:
            for name,args in jobs:
                assert sources()==audit['source_hashes'],'sources changed during experiment'
                snap=snapshot(gpu);assert not snap['pids'],snap
                job=dict(name=name,started_utc=now(),command=[str(PYTHON),*args]);print(json.dumps(job),flush=True)
                with (OUT/'logs'/f'{name}.log').open('w') as log:
                    child=subprocess.Popen(job['command'],cwd=ROOT,env=env,stdin=subprocess.DEVNULL,
                        stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                    job['pid']=child.pid;audit['jobs'].append(job);save()
                    while child.poll() is None:
                        snap=snapshot(gpu);monitor.write(json.dumps(snap)+'\n')
                        foreign=set(snap['pids'])-{child.pid}
                        if foreign:raise RuntimeError(f'Foreign GPU PIDs {foreign}; stopping our worker only')
                        time.sleep(5)
                    job.update(returncode=child.returncode,finished_utc=now());save()
                    assert child.returncode==0,f'{name} failed; see logs/{name}.log'
                child=None
                if name=='gpu_tests':
                    audit['unit_tests']['cuda']=json.loads((OUT/'UNIT_TESTS_cuda.json').read_text());save()
        from .report import main as report
        audit['results']=report();assert protected()==audit['protected_before']
        assert sources()==audit['source_hashes']
        audit.update(status='pass',protected_unchanged=True,finished_utc=now(),final_gpu=snapshot(gpu))
        audit['output_hashes']={str(p.relative_to(OUT)):file_sha(p) for p in OUT.rglob('*')
            if p.is_file() and p.name!='AUDIT.json'}
        save()
    except BaseException as exc:
        if child is not None and child.poll() is None:
            os.killpg(child.pid,signal.SIGTERM);child.wait(timeout=30)
        audit.update(status='failed',error=str(exc),traceback=traceback.format_exc(),finished_utc=now());save();raise

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--gpu',type=int,default=6);args=ap.parse_args();main(args.gpu)
