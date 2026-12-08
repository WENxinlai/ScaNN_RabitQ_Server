"""Detached single-GPU serial queue with source locks and foreign-process guard."""
import argparse
import fcntl
import signal
import subprocess
from .common import *

def snapshot(gpu):
    rows=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True)
    card=next(x.split(', ') for x in rows.splitlines() if int(x.split(',')[0])==gpu)
    raw=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,used_memory','--format=csv,noheader,nounits'],text=True)
    processes=[dict(pid=int(x.split(',')[1]),memory=x.split(',')[2].strip()) for x in raw.splitlines() if x.split(',')[0].strip()==card[1]]
    return dict(gpu=gpu,uuid=card[1],used_mib=int(card[2]),util=int(card[3]),processes=processes,time=time.time())

def main(gpu):
    OUT.mkdir(parents=True,exist_ok=True);lock=(OUT/'queue.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    sources=list(HERE.glob('*.py'))+list(HERE.glob('*.cu'))
    sources+=list((ROOT/'baseline/stpq').glob('*.cu'))+list((ROOT/'baseline/stpq').glob('*.cpp'))+list((ROOT/'baseline/stpq').glob('*.py'))
    sources+=[ROOT/f for f in ['scann_indexing.py','gemini_quantize.py','integration_copy.py','baseline/stpq/cuda_v2.py','baseline/stpq/decoupled.py','baseline/stpq/decoupled_v2.py','baseline/query_kernels/routing.py']]
    hashes={str(p):file_sha(p) for p in sources}
    previous=OUT/'SOURCE_LOCK.json'
    if previous.exists():
        old=json.loads(previous.read_text())
        assert old['hashes']==hashes and old['binary_sha']==file_sha(CACHE/'libfixed.so'),'source lock changed; inspect/archive prior runs before resuming'
    for rel,row in json.loads((OUT/'setup/BUILD.json').read_text())['changes'].items():
        p=ROOT/'cuvs_rabitq/cpp/src/neighbors'/rel
        assert file_sha(p)==row['original_sha'],'original cuVS source changed since isolated compile'
    dump(OUT/'SOURCE_LOCK.json',dict(hashes=hashes,binary_sha=file_sha(CACHE/'libfixed.so')))
    allowed=sorted(os.sched_getaffinity(0));cores=[c for c in range(16,24) if c in allowed] or allowed[:8]
    os.sched_setaffinity(0,cores)
    env=os.environ.copy();tcr=ROOT/'.conda/envs/TCR'
    env.update(CUDA_VISIBLE_DEVICES=str(gpu),OMP_NUM_THREADS='8',MKL_NUM_THREADS='8',OPENBLAS_NUM_THREADS='8',PYTHONUNBUFFERED='1',MAX_JOBS='4',TORCH_CUDA_ARCH_LIST='7.0',CUDA_HOME=str(tcr),PATH=str(tcr/'bin')+':'+env.get('PATH',''))
    dump(OUT/'LAUNCH.json',dict(pid=os.getpid(),gpu=gpu,cpu_cores=cores,time=time.time(),protocol=str(HERE/'PROTOCOL.md')))
    failures=[]
    jobs=[('correctness',['smoke'],OUT/'setup/CORRECTNESS.json')]
    for ds in CONFIG:
        jobs.append((ds+'_partition',['partition',ds],OUT/'partition'/ds/'RESULT.json'))
        jobs.extend((ds+'_'+method,['benchmark',ds,method],OUT/'runs'/ds/method/'RESULT.json') for method in METHODS)
    for key,args,done in jobs:
        if done.exists() and json.loads(done.read_text()).get('status') in ('complete','pass'):continue
        for path,h in hashes.items():assert file_sha(path)==h,('source changed',path)
        while True:
            snap=snapshot(gpu)
            if not snap['processes'] and snap['used_mib']==0 and snap['util']==0:break
            dump(OUT/'QUEUE_STATUS.json',dict(status='waiting_for_idle_gpu',job=key,pid=os.getpid(),snapshot=snap));time.sleep(15)
        log=OUT/'logs'/(key+'.log');log.parent.mkdir(parents=True,exist_ok=True)
        cmd=[str(tcr/'bin/python'),'-B','-u','-m','baseline.stpq.fixed_cuvs_partition.worker',*args]
        with log.open('ab',buffering=0) as f:
            proc=subprocess.Popen(cmd,cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
            dump(OUT/'QUEUE_STATUS.json',dict(status='running',job=key,pid=os.getpid(),worker_pid=proc.pid,gpu=gpu,command=cmd,updated=time.time()))
            invalid=False
            while proc.poll() is None:
                snap=snapshot(gpu)
                with (OUT/'GPU_MONITOR.jsonl').open('a') as m:m.write(json.dumps(dict(job=key,worker=proc.pid,**snap))+'\n')
                foreign=[p for p in snap['processes'] if p['pid']!=proc.pid]
                if foreign:
                    invalid=True;os.killpg(proc.pid,signal.SIGTERM);proc.wait(timeout=30);break
                time.sleep(3)
        if invalid or proc.returncode or not done.exists():
            failures.append(dict(job=key,returncode=proc.returncode,foreign_gpu_interference=invalid,log=str(log)))
            dump(OUT/'QUEUE_STATUS.json',dict(status='failed',failures=failures,pid=os.getpid(),updated=time.time()))
            return 1
        subprocess.run([str(tcr/'bin/python'),'-B','-m','baseline.stpq.fixed_cuvs_partition.report'],cwd=ROOT,env=env,check=True)
    dump(OUT/'QUEUE_STATUS.json',dict(status='complete',failures=[],pid=os.getpid(),finished=time.time()))
    return 0

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--gpu',type=int,required=True);a=p.parse_args();raise SystemExit(main(a.gpu))
