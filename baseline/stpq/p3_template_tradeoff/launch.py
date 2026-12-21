"""Detach only our workers; refuse occupied cards. No foreign process control."""
from .common import *
import sys

def main():
 import fcntl
 reservation=ROOT/'V100/stpq/p3_template_tradeoff/.launch.lock'
 reservation.parent.mkdir(parents=True,exist_ok=True)
 guard=reservation.open('a');fcntl.flock(guard,fcntl.LOCK_EX)
 import pynvml as nv
 nv.nvmlInit();kind=sys.argv[1];dest=OUT/'logs';dest.mkdir(parents=True,exist_ok=True)
 reserved=set()
 for p in reservation.parent.rglob('*_LAUNCH.json'):
  try:
   r=read(p);proc=Path('/proc')/str(r['pid'])
   state=(proc/'stat').read_text().split(') ',1)[1].split()[0]
   command=(proc/'cmdline').read_bytes()
   if state!='Z' and b'baseline.stpq.p3_template_tradeoff.' in command:reserved.add(r['gpu_uuid'])
  except (OSError,KeyError,ValueError):pass
 choices=[]
 for i in range(nv.nvmlDeviceGetCount()):
  h=nv.nvmlDeviceGetHandleByIndex(i)
  # This driver's NVML includes 274 MiB of idle reserved memory (nvidia-smi: 0).
  uuid=nv.nvmlDeviceGetUUID(h);uuid=uuid.decode() if isinstance(uuid,bytes) else uuid
  if uuid not in reserved and not nv.nvmlDeviceGetComputeRunningProcesses(h) and nv.nvmlDeviceGetMemoryInfo(h).used<512*2**20:
   choices.append(uuid)
 assert choices,'No idle V100 available; retry later without touching other processes'
 prior=dest/(kind+'_LAUNCH.json')
 if prior.exists() and any((OUT/'curves').glob('*/RAW.json')):
  original=read(prior)['gpu_uuid']
  assert original in choices,'Resume must wait for its original exclusive GPU: '+original
  choices=[original]
 env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES=choices[0],STPQ_P3_OUTPUT=str(OUT),
  STPQ_P3_CACHE=str(CACHE),PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',
  TORCH_CUDA_ARCH_LIST='7.0',MAX_JOBS='2',TORCH_EXTENSIONS_DIR=str(CACHE/'extensions'),
  CUDA_HOME=str(PYTHON.parent.parent),PATH=str(PYTHON.parent)+':'+env.get('PATH',''))
 env['STPQ_P3_WORKER_NAME']=kind+'_'+str(time.time_ns())
 path=dest/(kind+'_'+str(time.time_ns())+'.log')
 with path.open('w') as log:
  p=subprocess.Popen([str(PYTHON),'-u','-m','baseline.stpq.p3_template_tradeoff.'+kind,*sys.argv[2:]],
    cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
 row=dict(kind=kind,pid=p.pid,gpu_uuid=choices[0],log=str(path),started=time.time(),
  code_sha256={str(f.relative_to(ROOT)):sha(f) for f in HERE.rglob('*') if f.suffix in ('.py','.cu','.cpp')})
 dump(dest/(kind+'_LAUNCH.json'),row);dump(path.with_suffix('.launch.json'),row)
 print(json.dumps({k:v for k,v in row.items() if k!='code_sha256'}))

if __name__=='__main__':main()
