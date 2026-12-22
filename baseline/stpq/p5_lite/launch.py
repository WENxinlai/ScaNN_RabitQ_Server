"""Detached workers with per-GPU advisory locks and dynamic idle checks."""
from .common import *
import subprocess,argparse,fcntl
def launch(module,extra):
 import pynvml as nv
 nv.nvmlInit();CACHE.mkdir(parents=True,exist_ok=True);(OUT/'logs').mkdir(parents=True,exist_ok=True)
 for j in range(nv.nvmlDeviceGetCount()):
  h=nv.nvmlDeviceGetHandleByIndex(j);uuid=nv.nvmlDeviceGetUUID(h);uuid=uuid.decode() if isinstance(uuid,bytes) else uuid
  if '--dataset' in extra and module in ['worker','cost','partition_cost']:
   ds=extra[extra.index('--dataset')+1];aff=OUT/ds/'FORMAL_AFFINITY.json'
   if aff.exists() and read(aff)['gpu_uuid']!=uuid:continue
  f=open(CACHE/(uuid+'.lock'),'a+')
  try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
  except BlockingIOError:f.close();continue
  if nv.nvmlDeviceGetComputeRunningProcesses(h) or nv.nvmlDeviceGetMemoryInfo(h).used>512*2**20:f.close();continue
  env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES=uuid,PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',STPQ_P5_RUN=RUN,CUDA_HOME=str(PY.parent.parent),PATH=str(PY.parent)+':'+env.get('PATH',''),TORCH_CUDA_ARCH_LIST='7.0',TORCH_EXTENSIONS_DIR=str(CACHE/'extensions'),MAX_JOBS='2')
  name=module+'_'+'_'.join(extra).replace('/','_').replace('--','');name=name.strip('_')
  path=OUT/'logs'/(name+'_'+str(time.time_ns())+'.log')
  with path.open('w') as out:
   p=subprocess.Popen([str(PY),'-m','baseline.stpq.p5_lite.'+module,*extra],cwd=ROOT,env=env,stdout=out,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True,pass_fds=[f.fileno()])
  f.close();data=dict(pid=p.pid,gpu_index=j,gpu_uuid=uuid,log=str(path),module=module,args=extra,time=time.time());dump(OUT/'logs'/(name+'_LAUNCH.json'),data);print(json.dumps(data),flush=True);return
 raise RuntimeError('No idle unreserved V100; retry later without interrupting any process')
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('module');a.add_argument('args',nargs=argparse.REMAINDER);args=a.parse_args();launch(args.module,args.args)
