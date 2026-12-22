"""Detached continuation after download; serial numeric work on an idle GPU."""
from .common import *
def main():
 import pynvml as nv
 nv.nvmlInit()
 while not (OUT/'SOURCE_INVENTORY.json').exists():
  pid=read(OUT/'PREPARE_PROCESS.json')['pid'];p=Path('/proc')/str(pid)/'stat'
  if not p.exists() or p.read_text().split()[2]=='Z':raise RuntimeError('Data preparation exited before inventory; inspect prepare.log')
  time.sleep(20)
 while True:
  free=[]
  for i in range(nv.nvmlDeviceGetCount()):
   h=nv.nvmlDeviceGetHandleByIndex(i)
   if not nv.nvmlDeviceGetComputeRunningProcesses(h) and nv.nvmlDeviceGetMemoryInfo(h).used<512*2**20:free.append(nv.nvmlDeviceGetUUID(h))
  if free:break
  time.sleep(20)
 env=dict(os.environ,CUDA_VISIBLE_DEVICES=free[0],PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4')
 with (OUT/'deep256_spectra.log').open('x') as f:
  p=subprocess.Popen([str(PY),'-m','baseline.stpq.deep256_spectrum_check.study'],cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT)
  dump(OUT/'STUDY_PROCESS.json',dict(pid=p.pid,gpu_uuid=free[0],started=time.time(),formal_benchmark=False))
  assert p.wait()==0,'Spectrum worker failed; original log retained'
 for module in ['report','audit']:
  subprocess.run([str(PY),'-m','baseline.stpq.deep256_spectrum_check.'+module],cwd=ROOT,env=env,check=True)
 assert read(OUT/'AUDIT.json')['status']=='PASS'
 dump(OUT/'STATUS.json',dict(status='COMPLETE_AUDITED',finished=time.time(),gpu_released=True,performance_benchmark=False))
if __name__=='__main__':main()
