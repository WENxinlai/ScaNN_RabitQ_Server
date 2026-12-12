import json
import os
import subprocess
import time
import traceback
from .common import *
from baseline.stpq.equal_bit_p06.shared_queue import snapshot,now,stop

def main():
    audit=dict(status='waiting_for_idle_gpu',queue_pid=os.getpid(),session_id=os.getsid(0),started_utc=now(),
        confirmed_protocol=json.loads((OUT/'CONFIRMED_PROTOCOL.json').read_text()),source_hashes=sources(),protected_before=protected(),jobs=[])
    assert audit['confirmed_protocol']['confirmed']
    save=lambda:dump(OUT/'AUDIT.json',audit)
    save();child=None;env=os.environ.copy();tcr=PYTHON.parent.parent
    env.update(OMP_NUM_THREADS='8',MKL_NUM_THREADS='8',OPENBLAS_NUM_THREADS='8',MAX_JOBS='4',PYTHONUNBUFFERED='1',
        TORCH_CUDA_ARCH_LIST='7.0',CUDA_HOME=str(tcr),TORCH_EXTENSIONS_DIR=str(CACHE/'extensions'),PATH=str(tcr/'bin')+':'+env.get('PATH',''))
    cpus=set(range(16,24))&os.sched_getaffinity(0)
    if len(cpus)==8:os.sched_setaffinity(0,cpus)
    validated=set()
    try:
        with (OUT/'GPU_MONITOR.jsonl').open('a',buffering=1) as monitor:
            for ds in DATASETS:
                done=False
                while not done:
                    assert sources()==audit['source_hashes'];chosen=None
                    for gpu in (1,2,3,6,7,0,4,5):
                        snap=snapshot(gpu)
                        if not snap['processes'] and snap['utilization']==0 and snap['free_mib']>=22528 and 'V100' in snap['name']:chosen=gpu;break
                    if chosen is None:
                        audit.update(status='waiting_for_idle_gpu',pending_dataset=ds,last_resource_check=now());save();time.sleep(15);continue
                    test=chosen not in validated;name=f'gpu{chosen}_tests' if test else ds
                    args=['-m','baseline.stpq.decoupled_sc_v3.tests'] if test else ['-m','baseline.stpq.decoupled_sc_v3.worker',ds]
                    command=[str(PYTHON),*args];env['CUDA_VISIBLE_DEVICES']=str(chosen)
                    path=OUT/'logs'/f'{len(audit["jobs"])+1}_{name}.log';path.parent.mkdir(exist_ok=True)
                    job=dict(name=name,gpu=chosen,command=command,log=str(path),started_utc=now(),admission=snap)
                    audit['jobs'].append(job);audit.update(status='running',pending_dataset=ds)
                    with path.open('w') as log:
                        child=subprocess.Popen(command,cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                        job['pid']=child.pid;save();print(json.dumps(job),flush=True)
                        while child.poll() is None:
                            snap=snapshot(chosen);monitor.write(json.dumps(dict(worker_pid=child.pid,**snap))+'\n')
                            foreign=[p['pid'] for p in snap['processes'] if p['pid']!=child.pid]
                            if foreign:
                                job['foreign_pids']=foreign;stop(child);raise RuntimeError('Foreign compute process appeared; only own worker stopped')
                            time.sleep(1)
                        job.update(returncode=child.returncode,finished_utc=now());save()
                    assert child.returncode==0,f'{name} failed: {path}';child=None
                    if test:validated.add(chosen)
                    else:done=True
            audit['gpu_end']=[snapshot(g) for g in sorted(validated)]
        from .report import main as report
        audit['results']=report()
        assert protected()==audit['protected_before'] and sources()==audit['source_hashes']
        audit.update(status='pass',protected_unchanged=True,finished_utc=now());audit.pop('pending_dataset',None)
        audit['output_hashes']={str(p.relative_to(OUT)):file_sha(p) for p in OUT.rglob('*') if p.is_file() and p.name not in ('AUDIT.json','QUEUE.log')}
        save();print('pass',flush=True)
    except BaseException as exc:
        if child is not None:stop(child)
        audit.update(status='failed',error=str(exc),traceback=traceback.format_exc(),finished_utc=now());save();raise

if __name__=='__main__':main()
