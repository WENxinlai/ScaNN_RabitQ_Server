"""Resumable detached serial queue. Never alters stage-1 files/processes."""
import argparse,fcntl,os,subprocess,sys,time,json,hashlib
from .common import ROOT,OUT,CACHE,DATASETS,METHODS,dump
TCR=ROOT/'.conda/envs/TCR';CUVS=ROOT/'.conda/envs/cuvs_env'

def idle(gpu):
    rows=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.free,utilization.gpu','--format=csv,noheader,nounits'],text=True)
    for line in rows.splitlines():
        i,free,util=map(int,line.split(','))
        if i==gpu:return free>=30000 and util==0
    return False

def main(gpu):
    OUT.mkdir(parents=True,exist_ok=True);lock=(OUT/'queue.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    failures=[];env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES=str(gpu),OMP_NUM_THREADS='8',MKL_NUM_THREADS='8',OPENBLAS_NUM_THREADS='8',PYTHONUNBUFFERED='1',MAX_JOBS='4',TORCH_CUDA_ARCH_LIST='7.0')
    allowed=sorted(os.sched_getaffinity(0));env['FINAL_CPU_CORES']=','.join(map(str,allowed[:8]))
    os.sched_setaffinity(0,allowed[:8])
    dump(OUT/'LAUNCH.json',dict(pid=os.getpid(),gpu=gpu,cpu_cores=allowed[:8],started=time.time(),protocol='baseline/stpq/FINAL_STAGE2_PROTOCOL.md'))
    def job(key,module,args,done,native=False):
        if done.exists():return True
        while not idle(gpu):
            dump(OUT/'QUEUE_STATUS.json',dict(status='waiting_for_idle_gpu',job=key,gpu=gpu,pid=os.getpid(),updated=time.time()));time.sleep(20)
        ee=env.copy();prefix=CUVS if native else TCR
        ee['PATH']=str(prefix/'bin')+':'+ee.get('PATH','');ee['CUDA_HOME']=str(prefix)
        if native:ee['LD_LIBRARY_PATH']=str(CUVS/'lib')+':'+ee.get('LD_LIBRARY_PATH','')
        log=OUT/'logs'/f'{key}.log';log.parent.mkdir(parents=True,exist_ok=True)
        cmd=[str(prefix/'bin/python'),'-u','-m',module,*map(str,args)]
        with log.open('ab',buffering=0) as f:
            p=subprocess.Popen(cmd,cwd=ROOT,env=ee,stdout=f,stderr=subprocess.STDOUT)
            dump(OUT/'QUEUE_STATUS.json',dict(status='running',job=key,gpu=gpu,pid=os.getpid(),worker_pid=p.pid,command=cmd,updated=time.time()))
            while p.poll() is None:
                snapshot=subprocess.run(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,used_gpu_memory','--format=csv,noheader'],capture_output=True,text=True).stdout
                with (OUT/'GPU_MONITOR.jsonl').open('a') as monitor:monitor.write(json.dumps(dict(time=time.time(),job=key,worker=p.pid,processes=snapshot))+'\n')
                time.sleep(5)
        if p.returncode!=0 or not done.exists():
            failures.append(dict(job=key,exit_code=p.returncode,log=str(log)));dump(OUT/'FAILURES.json',failures);return False
        return True
    for ds in DATASETS:
        if not job(f'prepare_{ds}','baseline.stpq.final_e2e.prepare',[ds],CACHE/'input'/ds/'MANIFEST.json'):continue
        for method in METHODS:
            dest=OUT/'partition'/ds/method
            if method=='balanced':
                cp=CACHE/'partition'/ds/method
                if not job(f'2A_{ds}_balanced_native','baseline.stpq.final_e2e.balanced',['--input',CACHE/'input'/ds/'base.npy','--out',dest,'--cache',cp],dest/'NATIVE.json',True):continue
            job(f'2A_{ds}_{method}','baseline.stpq.final_e2e.partition',[ds,method],dest/'RESULT.json')
        subprocess.run([str(TCR/'bin/python'),'-m','baseline.stpq.final_e2e.report'],cwd=ROOT,env=env)
    dump(OUT/'STAGE2A_FINISHED.json',dict(finished=time.time(),failures=failures))
    # Implementation gate only; performance protocol has already been approved.
    while not (OUT/'setup/QUERY_READY.json').exists():
        dump(OUT/'QUEUE_STATUS.json',dict(status='2A_finished_waiting_for_query_correctness',failures=failures,pid=os.getpid(),updated=time.time()));time.sleep(20)
    for ds in DATASETS:
        for method in ['ours','fp16','emeans','original']:
            job(f'2B_{ds}_{method}','baseline.stpq.final_e2e.query',[ds,method],OUT/'query'/ds/method/'RESULT.json')
        for method in ['flat','pq','cagra']:
            job(f'2B_{ds}_{method}','baseline.stpq.final_e2e.native_query',[ds,method],OUT/'query'/ds/method/'RESULT.json',True)
        for fast in ['fast','individual']:
            job(f'2B_{ds}_rabitq_{fast}','baseline.stpq.final_e2e.rabitq_query',[ds,fast],OUT/'query'/ds/f'rabitq_{fast}'/'RESULT.json')
        subprocess.run([str(TCR/'bin/python'),'-m','baseline.stpq.final_e2e.report'],cwd=ROOT,env=env)
    dump(OUT/'QUEUE_STATUS.json',dict(status='finished_with_failures' if failures else 'complete',failures=failures,pid=os.getpid(),finished=time.time()))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--gpu',type=int,required=True);a=p.parse_args();main(a.gpu)
