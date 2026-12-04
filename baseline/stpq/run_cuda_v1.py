"""Serial detached queue, explicit failures retained; never changes the grid."""
import fcntl,json,os,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'V100/stpq/cuda_v1';OUT.mkdir(parents=True,exist_ok=True)
lock=(OUT/'queue.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES='4',TORCH_CUDA_ARCH_LIST='7.0',MAX_JOBS='2',PYTHONUNBUFFERED='1')
env['PATH']='/home/lwx/.conda/envs/TCR/bin:/usr/local/cuda/bin:'+env['PATH']
status=[]
for ds in ('SIFT','GIST','LAION'):
    with (OUT/(ds+'.log')).open('w') as log:
        proc=subprocess.Popen([sys.executable,str(ROOT/'baseline/stpq/bench_decoupled.py'),'--dataset',ds],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
        (OUT/'QUEUE.json').write_text(json.dumps(dict(state='running',dataset=ds,pid=proc.pid,finished=status),indent=2))
        rc=proc.wait();status.append(dict(dataset=ds,returncode=rc))
(OUT/'QUEUE.json').write_text(json.dumps(dict(state='complete' if all(v['returncode']==0 for v in status) else 'failed',finished=status),indent=2))
