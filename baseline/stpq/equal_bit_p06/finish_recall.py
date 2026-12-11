"""Finish previously confirmed recall checks only on an idle V100."""
import json
import os
import shutil
import subprocess
import time
import traceback
from .common import *
from .shared_queue import now,snapshot,stop

def main():
    audit=json.loads((OUT/'AUDIT.json').read_text())
    assert audit['status']=='quantization_complete_recall_pending'
    for name,sha in audit['source_hashes'].items():assert file_sha(ROOT/name)==sha,name
    assert protected()==audit['protected_before']
    frozen=audit['preserved_result_hashes']
    quant_hashes={str(p.relative_to(OUT)):file_sha(p) for ds in DATASETS for p in (OUT/ds/'configs').rglob('*') if p.is_file()}
    for ds in DATASETS:quant_hashes[str((OUT/ds/'INPUTS.json').relative_to(OUT))]=file_sha(OUT/ds/'INPUTS.json')
    shutil.copy2(OUT/'REPORT.md',OUT/'QUANT_REPORT.md')
    audit.update(status='waiting_for_idle_recall',source_hashes=sources(),recall_queue_pid=os.getpid(),
        recall_started_utc=now(),recall_jobs=[],quantization_record_hashes=quant_hashes)
    save=lambda:dump(OUT/'AUDIT.json',audit)
    save();child=None
    env=os.environ.copy();env.update(OMP_NUM_THREADS='8',MKL_NUM_THREADS='8',PYTHONUNBUFFERED='1')
    cpus=set(range(16,24))&os.sched_getaffinity(0)
    if len(cpus)==8:os.sched_setaffinity(0,cpus)
    try:
        with (OUT/'RECALL_GPU_MONITOR.jsonl').open('a',buffering=1) as monitor:
            for ds in DATASETS:
                if (OUT/ds/'COMPLETE.json').exists():continue
                while True:
                    assert sources()==audit['source_hashes']
                    chosen=None
                    for gpu in (6,7,0,1,2,3,4,5):
                        snap=snapshot(gpu)
                        if not snap['processes'] and snap['utilization']==0 and snap['free_mib']>=22528 and 'V100' in snap['name']:
                            chosen=gpu;break
                    if chosen is None:
                        audit.update(status='waiting_for_idle_recall',pending_dataset=ds,last_resource_check_utc=now());save();time.sleep(15);continue
                    command=[str(PYTHON),'-m','baseline.stpq.equal_bit_p06.shared_worker','recall',ds]
                    env['CUDA_VISIBLE_DEVICES']=str(chosen)
                    logpath=OUT/'logs'/f'idle_recall_{len(audit["recall_jobs"])+1}_{ds}.log'
                    job=dict(dataset=ds,gpu=chosen,started_utc=now(),admission=snap,command=command,log=str(logpath))
                    audit['recall_jobs'].append(job);audit.update(status='idle_recall_running',pending_dataset=ds)
                    conflict=None
                    with logpath.open('w') as log:
                        child=subprocess.Popen(command,cwd=ROOT,env=env,stdin=subprocess.DEVNULL,
                            stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                        job['pid']=child.pid;save();print(json.dumps(job),flush=True)
                        while child.poll() is None:
                            snap=snapshot(chosen);monitor.write(json.dumps(dict(worker_pid=child.pid,**snap))+'\n')
                            foreign=[p['pid'] for p in snap['processes'] if p['pid']!=child.pid]
                            if foreign:conflict=foreign;stop(child);break
                            time.sleep(1)
                        job.update(returncode=child.returncode,finished_utc=now(),foreign_pids=conflict or [])
                    child=None;save()
                    if conflict:
                        job['status']='interrupted_foreign_process';save();time.sleep(15);continue
                    assert job['returncode']==0,f'Recall failed: {logpath}'
                    job['status']='complete';save();break
        from .report import main as report
        result=report()
        for name,sha in {**frozen,**quant_hashes}.items():assert file_sha(OUT/name)==sha,name
        assert sources()==audit['source_hashes'] and protected()==audit['protected_before']
        with (OUT/'REPORT.md').open('a') as f:
            f.write('\n## 运行资源与续跑审计\n\nLAION 保留原独占 GPU6 结果；Cohere/GIST 纯量化采用用户批准的显存保护策略（22 GiB 入场余量、PyTorch 16 GiB 上限、4 GiB 余量停止自己的 worker）。Cohere 在 GPU7 上开始时有其他进程，随后该进程自行结束；GIST 在恢复空闲的 GPU6 上执行。全部纯量化记录已固定哈希，未因后续召回重算或替换。没有 QPS、构建计时或 NVML 峰值比较。\n\n后续召回仅在无其他计算进程的空闲 V100 上串行执行，使用此前已确认的单点预算。P1 结论只适用于已核查的最优配置，不能推及未做召回的其他通过点。原始共享/独占监控及中断记录全部保留。\n')
        audit.update(status='pass',results=result,protected_unchanged=True,preserved_results_unchanged=True,
            quantization_records_unchanged=True,finished_utc=now())
        audit['output_hashes']={str(p.relative_to(OUT)):file_sha(p) for p in OUT.rglob('*') if p.is_file()
            and p.name!='AUDIT.json' and p.name!='RECALL_QUEUE.log'}
        save();print('pass',flush=True)
    except BaseException as exc:
        if child is not None:stop(child)
        audit.update(status='failed_idle_recall',error=str(exc),traceback=traceback.format_exc());save();raise

if __name__=='__main__':main()
