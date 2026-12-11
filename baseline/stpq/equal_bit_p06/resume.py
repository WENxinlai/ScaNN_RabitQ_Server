"""Resume after resource contention, never sharing a GPU with foreign compute PIDs."""
import datetime
import json
import os
import shutil
import signal
import subprocess
import time
import traceback
from .common import *
from baseline.stpq.equal_bit_offline.queue import snapshot

def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()

def hashes(directory):
    return {str(p.relative_to(OUT)):file_sha(p) for p in directory.rglob('*') if p.is_file()}

def main():
    audit=json.loads((OUT/'AUDIT.json').read_text());assert audit['status']=='failed'
    old_sources=audit['source_hashes'].copy()
    for name,sha in old_sources.items():assert file_sha(ROOT/name)==sha,name
    assert protected()==audit['protected_before']
    archive=OUT/'attempts/01_gpu6_contention';assert not archive.exists();archive.mkdir(parents=True)
    for name in ('AUDIT.json','QUEUE.log','GPU_MONITOR.jsonl'):
        shutil.copy2(OUT/name,archive/name)
    shutil.copytree(OUT/'logs',archive/'logs')
    completed=[ds for ds in DATASETS if (OUT/ds/'COMPLETE.json').exists()]
    frozen={name:sha for ds in completed for name,sha in hashes(OUT/ds).items()}
    for ds in DATASETS:
        if ds not in completed and (OUT/ds).exists():shutil.move(str(OUT/ds),str(archive/ds))
    for job in audit['jobs']:
        job['gpu']=6
        if 'returncode' not in job:job.update(status='interrupted_resource_contention',finished_utc=audit['finished_utc'])
    audit['initial_interruption']=dict(error=audit.pop('error'),audit_file=str(archive/'AUDIT.json'),
        audit_sha256=file_sha(archive/'AUDIT.json'),completed_datasets_preserved=completed)
    audit.pop('traceback',None);audit.pop('finished_utc',None)
    audit.update(status='waiting_for_gpu',resume_pid=os.getpid(),resume_session_id=os.getsid(0),
        resumed_utc=now(),measurement_source_hashes=old_sources,source_hashes=sources(),preserved_result_hashes=frozen)
    save=lambda:dump(OUT/'AUDIT.json',audit)
    save();child=None;counter=0;validated_gpus=set()
    env=os.environ.copy();env.update(OMP_NUM_THREADS='8',MKL_NUM_THREADS='8',PYTHONUNBUFFERED='1')
    cpus=set(range(16,24))&os.sched_getaffinity(0)
    if len(cpus)==8:os.sched_setaffinity(0,cpus)
    try:
        with (OUT/'RESOURCE_WAIT.jsonl').open('a',buffering=1) as waiting,(OUT/'GPU_MONITOR.jsonl').open('a',buffering=1) as monitoring:
            for ds in DATASETS:
                if ds in completed:continue
                done=False
                while not done:
                    assert sources()==audit['source_hashes'],'sources changed while waiting/running'
                    chosen=None;snapshots=[]
                    for gpu in (6,7,0,1,2,3,4,5):
                        snap=snapshot(gpu);snapshots.append(snap)
                        if not snap['pids'] and snap['memory_mib']<100 and snap['utilization']==0 and 'V100' in snap['name']:
                            chosen=gpu;break
                    waiting.write(json.dumps(dict(time=now(),pending_dataset=ds,snapshots=snapshots))+'\n')
                    if chosen is None:
                        audit.update(status='waiting_for_gpu',pending_dataset=ds,last_resource_check_utc=now());save();time.sleep(15);continue
                    # Validate the new physical device before a dataset worker is admitted.
                    if chosen not in validated_gpus:
                        name=f'gpu_tests_gpu{chosen}';args=['-m','baseline.stpq.equal_bit_p06.tests','--device','cuda']
                    else:name=ds;args=['-m','baseline.stpq.equal_bit_p06.worker',ds]
                    env['CUDA_VISIBLE_DEVICES']=str(chosen);counter+=1
                    logpath=OUT/'logs'/f'resume_{counter}_{name}.log'
                    job=dict(name=name,gpu=chosen,started_utc=now(),log=str(logpath),command=[str(PYTHON),*args])
                    audit.update(status='running',gpu=chosen,pending_dataset=ds);audit['jobs'].append(job)
                    print(json.dumps(job),flush=True)
                    conflict=None
                    with logpath.open('w') as log:
                        child=subprocess.Popen(job['command'],cwd=ROOT,env=env,stdin=subprocess.DEVNULL,
                            stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                        job['pid']=child.pid;save()
                        while child.poll() is None:
                            snap=snapshot(chosen);monitoring.write(json.dumps(snap)+'\n')
                            foreign=set(snap['pids'])-{child.pid}
                            if foreign:
                                conflict=sorted(foreign)
                                if child.poll() is None:os.killpg(child.pid,signal.SIGTERM)
                                child.wait(timeout=30);break
                            time.sleep(5)
                        job.update(returncode=child.returncode,finished_utc=now())
                    child=None
                    if conflict:
                        job.update(status='interrupted_resource_contention',foreign_pids=conflict)
                        target=OUT/'attempts'/f'resume_{counter}_{name}_contention';target.mkdir(parents=True)
                        shutil.copy2(logpath,target/logpath.name)
                        if name==ds and (OUT/ds).exists():shutil.move(str(OUT/ds),str(target/ds))
                        audit['status']='waiting_for_gpu';save();continue
                    assert job['returncode']==0,f'{name} failed; see {logpath}'
                    job['status']='complete';save()
                    if name.startswith('gpu_tests'):
                        test=json.loads((OUT/'UNIT_TESTS_cuda.json').read_text());assert test['status']=='pass'
                        audit.setdefault('resumed_gpu_tests',{})[str(chosen)]=test;validated_gpus.add(chosen)
                    else:done=True;completed.append(ds)
            # End-of-run GPU snapshots describe resource ownership, never a claim that foreign jobs were stopped.
            audit['gpu_end_snapshots']=[snapshot(g) for g in sorted(validated_gpus)]
        from .report import main as report
        audit['results']=report()
        for name,sha in frozen.items():assert file_sha(OUT/name)==sha,name
        assert protected()==audit['protected_before'] and sources()==audit['source_hashes']
        assignment={ds:next(j['gpu'] for j in reversed(audit['jobs']) if j['name']==ds and j.get('returncode')==0) for ds in DATASETS}
        with (OUT/'REPORT.md').open('a') as f:
            f.write('\n## 资源中断与续跑\n\nGPU6 出现其他用户进程时，仅停止了我们的未完成 Cohere 子任务；中断现场在 attempts/01_gpu6_contention。完成的 LAION 逐文件哈希保留。剩余任务后台等待空闲 V100 后串行续跑，未操作其他用户任务。正式数据集 GPU 分配：'+str(assignment)+'。失败/中断尝试不进入正式统计。\n')
        audit.update(status='pass',protected_unchanged=True,preserved_results_unchanged=True,finished_utc=now(),dataset_gpus=assignment)
        audit['output_hashes']={str(p.relative_to(OUT)):file_sha(p) for p in OUT.rglob('*') if p.is_file() and p.name!='AUDIT.json'}
        save()
    except BaseException as exc:
        if child is not None and child.poll() is None:
            os.killpg(child.pid,signal.SIGTERM);child.wait(timeout=30)
        audit.update(status='failed',error=str(exc),traceback=traceback.format_exc(),finished_utc=now());save();raise

if __name__=='__main__':main()
