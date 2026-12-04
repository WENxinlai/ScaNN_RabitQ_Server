"""Detached serial GPU4 queue; resume explicitly, retain failure state."""
import fcntl,json,os,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'V100/stpq/cuda_v2';OUT.mkdir(parents=True,exist_ok=True)
lock=(OUT/'queue.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES='4',TORCH_CUDA_ARCH_LIST='7.0',MAX_JOBS='2',PYTHONUNBUFFERED='1');env['PATH']='/home/lwx/.conda/envs/TCR/bin:'+env['PATH']
status=[]
jobs=[('SIFT',['bench_cuda_v2.py','SIFT']),('GIST',['bench_cuda_v2.py','GIST']),('LAION_prepare',['prepare_cuda_v2.py']),('LAION',['bench_cuda_v2.py','LAION'])]
for ds,args in jobs:
 with (OUT/(ds+'.log')).open('w') as log:
  proc=subprocess.Popen([sys.executable,str(ROOT/'baseline/stpq'/args[0]),*args[1:]],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
  (OUT/'QUEUE.json').write_text(json.dumps(dict(state='running',job=ds,pid=proc.pid,finished=status),indent=2))
  rc=proc.wait();status.append(dict(job=ds,returncode=rc))
  if rc:break
(OUT/'QUEUE.json').write_text(json.dumps(dict(state='complete' if len(status)==4 and all(v['returncode']==0 for v in status) else 'failed',finished=status),indent=2))
