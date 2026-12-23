from .common import *
import argparse
def idle():
 raw=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True)
 used=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid','--format=csv,noheader'],text=True)
 return [r.split(',')[1].strip() for r in raw.splitlines() if int(r.split(',')[2])<100 and int(r.split(',')[3])==0 and r.split(',')[1].strip() not in used]
def main():
 p=argparse.ArgumentParser();p.add_argument('kind',choices=['smoke','all','profile']);a=p.parse_args();free=idle()
 jobs=[('smoke',None)] if a.kind=='smoke' else [(a.kind,d) for d in DATASETS]
 if a.kind=='all':assert read(OUT/'SMOKE_TEST.json')['status']=='PASS'
 for kind,ds in jobs:
  done=OUT/str(ds)/('FORMAL_COMPLETE.json' if kind=='all' else 'PROFILE_COMPLETE.json')
  if ds and done.exists() and read(done)['status']=='PASS':continue
  previous=OUT/'logs'/('all_'+str(ds)+'_LAUNCH.json')
  uuid=read(previous)['gpu_uuid'] if previous.exists() else (free[0] if free else None)
  if uuid not in free:
   print('WAIT',kind,ds,uuid,flush=True);continue
  free.remove(uuid)
  env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES=uuid,CUDA_HOME=str(PY.parent.parent),PATH=str(PY.parent)+':'+env.get('PATH',''),PYTHONDONTWRITEBYTECODE='1',TORCH_EXTENSIONS_DIR=str(CACHE/'extensions'),OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',MAX_JOBS='2')
  command=[str(PY),'-m','baseline.stpq.p6_build_profile.smoke'] if kind=='smoke' else [str(PY),'-m','baseline.stpq.p6_build_profile.worker','--dataset',ds,'--kind','formal' if kind=='all' else 'profile']
  name=kind+'_'+str(ds);log=OUT/'logs'/(name+'_'+str(time.time_ns())+'.log')
  with log.open('w') as f:proc=subprocess.Popen(command,stdout=f,stderr=subprocess.STDOUT,env=env,start_new_session=True,cwd=ROOT)
  dump(OUT/'logs'/(name+'_LAUNCH.json'),dict(pid=proc.pid,gpu_uuid=uuid,command=command,log=str(log),time=time.time()));print(name,proc.pid,uuid,flush=True)
if __name__=='__main__':main()
