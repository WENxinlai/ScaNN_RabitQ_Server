import json
import os
import subprocess
import time
import traceback
from .common import *
from baseline.stpq.equal_bit_p06.shared_queue import snapshot,now,stop

def main():
    protocol=load_protocol();audit=dict(status='waiting_for_idle_gpu',started_utc=now(),queue_pid=os.getpid(),
        session_id=os.getsid(0),stdin=os.readlink('/proc/self/fd/0'),source_hashes=sources(),protected_before=protected(),
        confirmed_protocol=protocol,jobs=[])
    save=lambda:dump(OUT/'AUDIT.json',audit)
    save();child=None;env=os.environ.copy();env.update(OMP_NUM_THREADS='8',MKL_NUM_THREADS='8',PYTHONUNBUFFERED='1')
    cpus=set(range(16,24))&os.sched_getaffinity(0)
    if len(cpus)==8:os.sched_setaffinity(0,cpus)
    validated=set()
    try:
        with (OUT/'GPU_MONITOR.jsonl').open('a',buffering=1) as monitor:
            for ds in DATASETS:
                done=False
                while not done:
                    assert sources()==audit['source_hashes'];chosen=None
                    for gpu in (6,7,0,1,2,3,4,5):
                        snap=snapshot(gpu)
                        if not snap['processes'] and snap['utilization']==0 and snap['free_mib']>=22528 and 'V100' in snap['name']:
                            chosen=gpu;break
                    if chosen is None:
                        audit.update(status='waiting_for_idle_gpu',pending_dataset=ds,last_check_utc=now());save();time.sleep(15);continue
                    test=chosen not in validated
                    args=['-m','baseline.stpq.equal_bit_p06b.tests','--device','cuda'] if test else ['-m','baseline.stpq.equal_bit_p06b.worker',ds]
                    command=[str(PYTHON),*args];env['CUDA_VISIBLE_DEVICES']=str(chosen)
                    name=f'gpu{chosen}_tests' if test else ds;path=OUT/'logs'/f'{len(audit["jobs"])+1}_{name}.log';path.parent.mkdir(exist_ok=True)
                    job=dict(name=name,gpu=chosen,admission=snap,command=command,log=str(path),started_utc=now())
                    audit['jobs'].append(job);audit.update(status='running',pending_dataset=ds)
                    with path.open('w') as log:
                        child=subprocess.Popen(command,cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                        job['pid']=child.pid;save();print(json.dumps(job),flush=True)
                        while child.poll() is None:
                            snap=snapshot(chosen);monitor.write(json.dumps(dict(worker_pid=child.pid,**snap))+'\n')
                            foreign=[p['pid'] for p in snap['processes'] if p['pid']!=child.pid]
                            if foreign:
                                job['foreign_pids']=foreign;stop(child)
                                raise RuntimeError('Foreign GPU processes appeared; only our worker was stopped; partial evidence retained')
                            time.sleep(1)
                        job.update(returncode=child.returncode,finished_utc=now());save()
                    assert child.returncode==0,f'{name} failed: {path}';child=None
                    if test:validated.add(chosen)
                    else:done=True
            audit['gpu_end']=[snapshot(g) for g in sorted(validated)]
        from .report import main as report
        audit['results']=report()
        assert protected()==audit['protected_before'] and sources()==audit['source_hashes']
        audit['unit_tests']={d:json.loads((OUT/f'UNIT_TESTS_{d}.json').read_text()) for d in ('cpu','cuda')}
        assert all(t['status']=='pass' for t in audit['unit_tests'].values())
        audit.update(status='pass',protected_unchanged=True,finished_utc=now());audit.pop('pending_dataset',None)
        audit['output_hashes']={str(p.relative_to(OUT)):file_sha(p) for p in OUT.rglob('*') if p.is_file() and p.name not in ('AUDIT.json','QUEUE.log')}
        save();print('pass',flush=True)
    except BaseException as exc:
        if child is not None:stop(child)
        audit.update(status='failed',error=str(exc),traceback=traceback.format_exc(),finished_utc=now());save();raise

if __name__=='__main__':main()
