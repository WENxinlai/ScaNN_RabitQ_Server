"""Detached serial-per-dataset workers with device reservation and strict resume."""
from .common import *
import fcntl,sys

def main():
 kind=sys.argv[1];args=sys.argv[2:];require_approval();logs=OUT/'logs';logs.mkdir(exist_ok=True)
 guard=(OUT/'launch.lock').open('a');fcntl.flock(guard,fcntl.LOCK_EX)
 import pynvml as nv
 nv.nvmlInit();reserved=set()
 for p in logs.glob('*_LAUNCH.json'):
  r=read(p);proc=Path('/proc')/str(r['pid'])
  try:
   if proc.joinpath('stat').read_text().split(') ')[1].split()[0]!='Z' and b'baseline.stpq.p4_mode_a' in proc.joinpath('cmdline').read_bytes():reserved.add(r['gpu_uuid'])
  except OSError:pass
 choices=[]
 for i in range(nv.nvmlDeviceGetCount()):
  h=nv.nvmlDeviceGetHandleByIndex(i);u=nv.nvmlDeviceGetUUID(h)
  if isinstance(u,bytes):u=u.decode()
  if u not in reserved and not nv.nvmlDeviceGetComputeRunningProcesses(h) and nv.nvmlDeviceGetMemoryInfo(h).used<512*2**20:choices.append(u)
 name='_'.join([kind]+args);prior=logs/(name+'_LAUNCH.json')
 if prior.exists() and kind=='worker' and any((OUT/args[0]/'curves').glob('*/RAW.json')):
  u=read(prior)['gpu_uuid'];assert u in choices,'Original timing device not free';choices=[u]
 assert choices,'No exclusive idle GPU; wait without touching other tasks'
 env=dict(os.environ,CUDA_VISIBLE_DEVICES=choices[0],PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',CUDA_HOME=str(PY.parent.parent),PATH=str(PY.parent)+':'+os.environ.get('PATH',''),TORCH_CUDA_ARCH_LIST='7.0',MAX_JOBS='2',TORCH_EXTENSIONS_DIR=str(TMP/'extensions'))
 log=logs/(name+'_'+str(time.time_ns())+'.log')
 with log.open('x') as f:p=subprocess.Popen([str(PY),'-u','-m','baseline.stpq.p4_mode_a.'+kind,*args],cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
 r=dict(pid=p.pid,gpu_uuid=choices[0],log=str(log),started=time.time(),args=args,module=kind)
 dump(prior,r);dump(log.with_suffix('.launch.json'),r);print(json.dumps(r))
if __name__=='__main__':main()
