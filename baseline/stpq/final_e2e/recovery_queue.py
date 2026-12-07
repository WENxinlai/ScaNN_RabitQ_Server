"""Authorized recovery -> text 2A/2B -> provenance-linked five-dataset report."""
import argparse,fcntl,json,os,shutil,subprocess,time
from pathlib import Path
from .common import ROOT,dump
from .queue import idle,TCR,CUVS
CONTROL=ROOT/'V100/e2e_final/recovery_text_20261207'
LOCAL=ROOT/'V100/e2e_final/stage2_local'
TEXT=ROOT/'V100/e2e_final/stage2_text'

def main(gpu):
    CONTROL.mkdir(parents=True,exist_ok=True)
    lock=(CONTROL/'queue.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    os.sched_setaffinity(0,sorted(os.sched_getaffinity(0))[:8])
    env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES=str(gpu),OMP_NUM_THREADS='8',MKL_NUM_THREADS='8',OPENBLAS_NUM_THREADS='8',PYTHONUNBUFFERED='1',MAX_JOBS='2',TORCH_CUDA_ARCH_LIST='7.0')
    errors=[]
    if (CONTROL/'FAILURES.json').exists():
        shutil.copy2(CONTROL/'FAILURES.json',CONTROL/f'FAILURES_previous_{time.time_ns()}.json')
    dump(CONTROL/'FAILURES.json',errors)
    def job(name,module,args=(),scope='stage2_local',native=False):
        while not idle(gpu):
            dump(CONTROL/'STATUS.json',dict(status='waiting_for_idle_gpu',gpu=gpu,job=name,pid=os.getpid(),updated=time.time()));time.sleep(20)
        prefix=CUVS if native else TCR;ee=env.copy();ee.update(FINAL_E2E_SCOPE=scope,PATH=str(prefix/'bin')+':'+env.get('PATH',''),CUDA_HOME=str(prefix))
        if native:ee['LD_LIBRARY_PATH']=str(CUVS/'lib')+':'+env.get('LD_LIBRARY_PATH','')
        log=CONTROL/(name+'.log');cmd=[str(prefix/'bin/python'),'-u','-m',module,*map(str,args)]
        with log.open('ab',buffering=0) as f:
            p=subprocess.Popen(cmd,cwd=ROOT,env=ee,stdout=f,stderr=subprocess.STDOUT)
            dump(CONTROL/'STATUS.json',dict(status='running',job=name,gpu=gpu,pid=os.getpid(),worker_pid=p.pid,command=cmd,updated=time.time()))
            while p.poll() is None:
                snapshot=subprocess.run(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,used_gpu_memory','--format=csv,noheader'],capture_output=True,text=True).stdout
                with (CONTROL/'GPU_MONITOR.jsonl').open('a') as m:m.write(json.dumps(dict(time=time.time(),job=name,worker=p.pid,processes=snapshot))+'\n')
                time.sleep(5)
        if p.returncode:
            errors.append(dict(job=name,returncode=p.returncode,log=str(log)));dump(CONTROL/'FAILURES.json',errors)
        return p.returncode==0
    # This gate was run interactively on the chosen card before submission.
    gate=LOCAL/'setup/RECOVERY_CORRECTNESS.json'
    assert json.loads(gate.read_text())['status']=='passed'
    archive=LOCAL/'attempts/pre_recovery_20261207'
    if not archive.exists():
        archive.mkdir(parents=True)
        for filename in ['REPORT.md','QPS_RECALL.png','BUILD_TIME.png','INDEX_MEMORY.png','FAILURES.json']:
            if (LOCAL/filename).exists():shutil.copy2(LOCAL/filename,archive/filename)
        for ds in ['LAION','GIST']:
            for method in ['ours','emeans']:
                src=LOCAL/'query'/ds/method
                if src.exists():shutil.copytree(src,archive/'query'/ds/method)
    for ds in ['LAION','GIST']:
        for method in ['ours','emeans']:
            dest=LOCAL/'query'/ds/method
            if not (dest/'RESULT.json').exists():
                job(f'recovery_{ds}_{method}','baseline.stpq.final_e2e.query',[ds,method])
        job(f'report_local_{ds}','baseline.stpq.final_e2e.report')
    # Native new-dimensional smoke gates; failed methods remain explicit failures.
    for ds in ['COHERE','OPENAI']:
        for method in ['flat','pq','cagra','rabitq_fast','rabitq_individual']:
            if (TEXT/'setup/native_smoke'/ds/method/'RESULT.json').exists():continue
            rb=method.startswith('rabitq_');mod='rabitq_query' if rb else 'native_query';arg=method.split('_',1)[1] if rb else method
            ok=job(f'smoke_{ds}_{method}',f'baseline.stpq.final_e2e.{mod}',[ds,arg,'--smoke'],'stage2_text',not rb)
            if not ok:
                dump(TEXT/'query'/ds/method/'RESULT.json',dict(status='failed_correctness_gate',dataset=ds,method=method,reason='See recovery_text_20261207 smoke log; no formal measurements'))
    TEXT.joinpath('setup').mkdir(parents=True,exist_ok=True)
    shutil.copy2(gate,TEXT/'setup/RECOVERY_CORRECTNESS.json')
    dump(TEXT/'setup/QUERY_READY.json',dict(status='passed_for_enabled_methods',source=str(gate),unsupported_original_1536=True))
    dump(TEXT/'query/OPENAI/original/RESULT.json',dict(status='unsupported_dimension',dataset='OPENAI',method='original',reason='Original pre-STPQ full-D RaBitQ scanner <=1024D; q32 at1536 requires144KiB shared memory. No altered baseline substituted.'))
    job('stage2_text','baseline.stpq.final_e2e.queue',['--gpu',gpu],'stage2_text')
    job('five_dataset_summary','baseline.stpq.final_e2e.aggregate')
    dump(CONTROL/'STATUS.json',dict(status='queue_finished_review_required',pid=os.getpid(),failures=errors,finished=time.time(),text_status=str(TEXT/'QUEUE_STATUS.json')))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--gpu',required=True,type=int);main(p.parse_args().gpu)
