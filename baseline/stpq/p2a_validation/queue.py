import json
import os
import subprocess
import time
import traceback
from .common import *
from baseline.stpq.equal_bit_p06.shared_queue import snapshot,now,stop

def main():
    protocol=json.loads((OUT/'CONFIRMED_PROTOCOL.json').read_text());assert protocol['confirmed']
    lock=OUT/'allocator/SELECTION_LOCK.json';assert file_sha(lock)==lock.with_suffix('.sha256').read_text().strip()
    a=dict(status='waiting_for_idle_gpu',started_utc=now(),queue_pid=os.getpid(),sid=os.getsid(0),protocol=protocol,
        source_hashes=sources(),protected_before=protected(),selection_lock_sha256=file_sha(lock),
        native_library_sha256=file_sha(ROOT/'.cache/stpq/fixed_cuvs_partition_ablation/libfixed.so'),jobs=[])
    save=lambda:dump(OUT/'AUDIT.json',a);save();child=None
    env=os.environ.copy();tcr=PYTHON.parent.parent
    env.update(OMP_NUM_THREADS='8',OPENBLAS_NUM_THREADS='8',MKL_NUM_THREADS='8',MAX_JOBS='4',PYTHONUNBUFFERED='1',TORCH_CUDA_ARCH_LIST='7.0',CUDA_HOME=str(tcr),TORCH_EXTENSIONS_DIR=str(CACHE/'extensions'),PATH=str(tcr/'bin')+':'+env.get('PATH',''))
    cpus=set(range(16,24))&os.sched_getaffinity(0)
    if len(cpus)==8:os.sched_setaffinity(0,cpus)
    try:
        chosen=None
        while chosen is None:
            for gpu in (1,6,7,2,3,4,5,0):
                snap=snapshot(gpu)
                if not snap['processes'] and snap['utilization']==0 and snap['free_mib']>=24576 and 'V100' in snap['name']:chosen=gpu;break
            if chosen is None:time.sleep(15)
        a['gpu']=chosen;env['CUDA_VISIBLE_DEVICES']=str(chosen)
        with (OUT/'GPU_MONITOR.jsonl').open('a',buffering=1) as monitor:
            for kind in ('validate','bench'):
                for ds in DATASETS:
                    assert sources()==a['source_hashes'] and file_sha(lock)==a['selection_lock_sha256']
                    while True:
                        snap=snapshot(chosen)
                        if not snap['processes'] and snap['utilization']==0 and snap['free_mib']>=24576:break
                        a.update(status='waiting_for_same_gpu',pending=f'{kind}/{ds}');save();time.sleep(15)
                    command=[str(PYTHON),'-m',f'baseline.stpq.p2a_validation.{kind}',ds]
                    path=OUT/'logs'/f'{len(a["jobs"])+1}_{kind}_{ds}.log';path.parent.mkdir(exist_ok=True)
                    job=dict(kind=kind,dataset=ds,gpu=chosen,admission=snap,command=command,log=str(path),started_utc=now());a['jobs'].append(job)
                    with path.open('w') as log:
                        child=subprocess.Popen(command,cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                        job['pid']=child.pid;a['status']='running';save();print(json.dumps(job),flush=True)
                        while child.poll() is None:
                            snap=snapshot(chosen);monitor.write(json.dumps(dict(worker_pid=child.pid,**snap))+'\n')
                            foreign=[r['pid'] for r in snap['processes'] if r['pid']!=child.pid]
                            if foreign:stop(child);raise RuntimeError('Foreign GPU process appeared; stopped only own worker '+str(foreign))
                            time.sleep(1)
                        job.update(returncode=child.returncode,finished_utc=now());save()
                    assert child.returncode==0,f'{kind}/{ds} failed: {path}';child=None
        a['gpu_end']=snapshot(chosen)
        from .report import main as report
        a['results']=report()
        assert protected()==a['protected_before'] and sources()==a['source_hashes'] and file_sha(lock)==a['selection_lock_sha256']
        assert file_sha(ROOT/'.cache/stpq/fixed_cuvs_partition_ablation/libfixed.so')==a['native_library_sha256']
        a.update(status='pass',protected_unchanged=True,finished_utc=now());a['output_hashes']={str(p.relative_to(OUT)):file_sha(p) for p in OUT.rglob('*') if p.is_file() and p.name not in ('AUDIT.json','QUEUE.log')};save();print('pass',flush=True)
    except BaseException as e:
        if child is not None:stop(child)
        a.update(status='failed',error=str(e),traceback=traceback.format_exc(),finished_utc=now());save();raise
if __name__=='__main__':main()
