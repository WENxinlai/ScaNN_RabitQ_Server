"""SSH-independent serial GPU queue; only owned process groups may be stopped."""
import argparse
import fcntl
import signal
import subprocess
from .common import *
from .profiler import summarize
from baseline.stpq.fixed_cuvs_partition.queue import snapshot


def owned(pid,ancestor):
    for _ in range(32):
        if pid==ancestor:return True
        try:pid=int(Path('/proc',str(pid),'stat').read_text().split(') ')[1].split()[1])
        except (FileNotFoundError,ValueError,ProcessLookupError):return False
        if pid<=1:return False
    return False


def main(gpu,setup_only):
    OUT.mkdir(parents=True,exist_ok=True);CACHE.mkdir(parents=True,exist_ok=True)
    flock=(OUT/'queue.lock').open('a');fcntl.flock(flock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    sources=[p for p in HERE.iterdir() if p.suffix in ('.py','.cu','.cpp') and p.name not in ('report.py','audit.py')]
    previous=json.loads((PREV/'SOURCE_LOCK.json').read_text())
    hashes={**previous['hashes'],**{str(p):file_sha(p) for p in sources}}
    assert all(file_sha(p)==h for p,h in previous['hashes'].items())
    assert file_sha(PART_CACHE/'libfixed.so')==previous['binary_sha']
    partitions={ds:verify_partition(ds)[1] for ds in CONFIG}
    lock=dict(hashes=hashes,binary_sha=previous['binary_sha'],partitions=partitions)
    if (OUT/'SOURCE_LOCK.json').exists():assert json.loads((OUT/'SOURCE_LOCK.json').read_text())==lock
    dump(OUT/'SOURCE_LOCK.json',lock)
    cores=[i for i in range(16,24) if i in os.sched_getaffinity(0)];assert cores;os.sched_setaffinity(0,cores)
    tcr=ROOT/'.conda/envs/TCR';env=os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES=str(gpu),OMP_NUM_THREADS='8',MKL_NUM_THREADS='8',OPENBLAS_NUM_THREADS='8',MAX_JOBS='4',PYTHONUNBUFFERED='1',TORCH_CUDA_ARCH_LIST='7.0',CUDA_HOME=str(tcr),PATH=str(tcr/'bin')+':'+env.get('PATH',''))
    base=[str(tcr/'bin/python'),'-B','-u','-m','baseline.stpq.why_faster_than_cuvs.worker']
    dump(OUT/'LAUNCH.json',dict(pid=os.getpid(),gpu=gpu,cpu_cores=cores,time=time.time(),setup_only=setup_only,detached_session=os.getsid(0)))
    jobs=[('correctness',base+['smoke'],OUT/'setup/CORRECTNESS.json',None,None)]
    def profile_job(key,args,dest,method):
        rep=CACHE/key
        cmd=['/usr/local/bin/nsys','profile','--trace=cuda,nvtx','--sample=none','--cpuctxsw=none','--capture-range=cudaProfilerApi','--capture-range-end=stop','--force-overwrite=true','--output',str(rep),*base,*args]
        return key,cmd,dest/'RESULT.json',rep.with_suffix('.nsys-rep'),method
    jobs.append(profile_job('nsys_smoke',['nsys_smoke'],OUT/'setup/nsys_smoke','smoke'))
    if not setup_only:
        for ds in CONFIG:
            for m in METHODS:
                if ds=='GIST' and m=='rabitq_fast':continue
                jobs.append((ds+'_'+m,base+['run',ds,m],OUT/'runs'/ds/m/'RESULT.json',None,None))
        for ds in CONFIG:
            for m in ('ours','rabitq_individual'):
                jobs.append(profile_job(ds+'_'+m+'_profile',['profile',ds,m],OUT/'profiles'/ds/m,m))
    for key,cmd,done,rep,method in jobs:
        if done.exists() and json.loads(done.read_text())['status'] in ('pass','complete'):continue
        assert all(file_sha(p)==h for p,h in hashes.items()),'source lock changed'
        while True:
            snap=snapshot(gpu)
            if not snap['processes'] and snap['used_mib']==0 and snap['util']==0:break
            dump(OUT/'QUEUE_STATUS.json',dict(status='waiting_for_idle_gpu',job=key,pid=os.getpid(),snapshot=snap));time.sleep(15)
        log=OUT/'logs'/(key+'.log');log.parent.mkdir(parents=True,exist_ok=True)
        with log.open('ab',buffering=0) as f:
            proc=subprocess.Popen(cmd,cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
            dump(OUT/'QUEUE_STATUS.json',dict(status='running',job=key,pid=os.getpid(),worker_pid=proc.pid,gpu=gpu,command=cmd,updated=time.time()))
            invalid=False
            while proc.poll() is None:
                snap=snapshot(gpu)
                foreign=[p for p in snap['processes'] if not owned(p['pid'],proc.pid)]
                with (OUT/'GPU_MONITOR.jsonl').open('a') as f:f.write(json.dumps(dict(job=key,worker=proc.pid,foreign=foreign,**snap))+'\n')
                if foreign:
                    invalid=True;os.killpg(proc.pid,signal.SIGTERM);proc.wait(timeout=30);break
                time.sleep(3)
        if proc.returncode or invalid:
            dump(OUT/'QUEUE_STATUS.json',dict(status='failed',job=key,returncode=proc.returncode,foreign_interference=invalid,log=str(log)));return 1
        if rep:
            try:summarize(rep,done.parent,method)
            except Exception as e:
                dump(OUT/'QUEUE_STATUS.json',dict(status='failed',job=key,error=repr(e)));raise
        assert done.exists(),key
        if not setup_only and (HERE/'report.py').exists():
            subprocess.run([str(tcr/'bin/python'),'-B','-m','baseline.stpq.why_faster_than_cuvs.report'],cwd=ROOT,env=env,check=True)
    dump(OUT/'QUEUE_STATUS.json',dict(status='setup_complete' if setup_only else 'complete',pid=os.getpid(),finished=time.time()))
    return 0

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--gpu',type=int,required=True);p.add_argument('--setup-only',action='store_true');a=p.parse_args()
    try:raise SystemExit(main(a.gpu,a.setup_only))
    except Exception as e:
        dump(OUT/'QUEUE_EXCEPTION.json',dict(error=repr(e),time=time.time()));raise
