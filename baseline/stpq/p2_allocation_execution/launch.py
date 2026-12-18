"""Detach only our workers after an idle-device check; never kill foreign jobs."""
import argparse,os,subprocess,time
from .common import *
def launch(kind,ds=None):
 import pynvml as nv
 nv.nvmlInit();available=[];reserved=set()
 for f in (OUT/'launches').glob('*.json'):
  z=read(f)
  try:
   stat=Path(f'/proc/{z["pid"]}/stat').read_text().split(') ')[1].split()[0]
   command=Path(f'/proc/{z["pid"]}/cmdline').read_bytes()
   if stat!='Z' and b'baseline.stpq.p2_allocation_execution.worker' in command:reserved.add(z['gpu_uuid'])
  except (FileNotFoundError,ProcessLookupError):pass
 for i in range(nv.nvmlDeviceGetCount()):
  h=nv.nvmlDeviceGetHandleByIndex(i)
  if nv.nvmlDeviceGetUUID(h) not in reserved and not nv.nvmlDeviceGetComputeRunningProcesses(h) and nv.nvmlDeviceGetMemoryInfo(h).used<512*2**20:available.append(nv.nvmlDeviceGetUUID(h))
 if not available:raise RuntimeError('No idle GPU; no worker started')
 group=('allocation' if kind in ['calibrate','a3','cost','oracle','lodo_validate'] else kind)+'_'+str(ds)
 affinity=OUT/'affinity'/ (group+'.json')
 if affinity.exists():
  uuid=read(affinity)['gpu_uuid']
  if uuid not in available:raise RuntimeError('Assigned comparison GPU is busy; queue safely')
 else:
  uuid=available[0];dump(affinity,dict(gpu_uuid=uuid))
 name=kind+('_'+ds if ds else '');dest=OUT/'logs';dest.mkdir(exist_ok=True)
 stamp=str(int(time.time()));path=dest/(name+'_'+stamp+'.log');env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES=uuid,OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',PYTHONUNBUFFERED='1')
 cmd=[str(PYTHON),'-m','baseline.stpq.p2_allocation_execution.worker',kind]+([ds] if ds else [])
 with path.open('w') as f:p=subprocess.Popen(cmd,cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
 info=dict(pid=p.pid,gpu_uuid=uuid,command=cmd,log=str(path),started=time.time());dump(OUT/'launches'/(name+'_'+stamp+'.json'),info);print(info,flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('kind');p.add_argument('dataset',nargs='?');a=p.parse_args();launch(a.kind,a.dataset)
