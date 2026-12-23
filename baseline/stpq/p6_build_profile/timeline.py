"""Run only after the corresponding worker has released its device."""
from .launch import *
import shutil

def main():
 import sys
 for ds in sys.argv[1:] or ['DEEP256','COHERE','DBPEDIA']:
  if all((OUT/ds/(ds+'_'+m+'_NSYS_DONE.json')).exists() for m in ['STPQ','cuVS_individual']):continue
  uuid=read(OUT/'logs'/('all_'+ds+'_LAUNCH.json'))['gpu_uuid']
  if not (OUT/ds/'PROFILE_COMPLETE.json').exists() or uuid not in idle():
   print('pending',ds);continue
  tmp=CACHE/('tmp_'+ds);tmp.mkdir(exist_ok=True)
  env=dict(os.environ,CUDA_VISIBLE_DEVICES=uuid,CUDA_HOME=str(PY.parent.parent),PATH=str(PY.parent)+':'+os.environ['PATH'],PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',TMPDIR=str(tmp))
  command=[str(PY),'-m','baseline.stpq.p6_build_profile.trace_run','--dataset',ds]
  f=OUT/'logs'/('timeline_'+ds+'_'+str(time.time_ns())+'.log')
  with f.open('w') as log:
   p=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,env=env)
  print(ds,p.pid)
  dump(f.with_suffix('.json'),dict(pid=p.pid,uuid=uuid,time=time.time(),cmd=command))

if __name__=='__main__':main()
