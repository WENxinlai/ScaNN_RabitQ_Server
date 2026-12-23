from .launch import *
import sys
for ds in sys.argv[1:] or DATASETS:
 root=OUT/ds
 uuid=read(root/'ENVIRONMENT_formal.json')['gpu_uuid']
 if (root/'EXTRA_AUDIT.json').exists():continue
 if not (root/'PROFILE_COMPLETE.json').exists() or uuid not in idle():
  print('pending',ds);continue
 if ds in read(OUT/'EXPERIMENT_LOCK.json')['profile']['nsys_datasets'] and len(list(root.glob('*NSYS_DONE.json')))!=2:
  print('pending trace',ds);continue
 env=dict(os.environ,CUDA_VISIBLE_DEVICES=uuid,OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',PYTHONDONTWRITEBYTECODE='1',P6_DATASET=ds)
 with (OUT/'logs'/('check_'+ds+'_'+str(time.time_ns())+'.log')).open('w') as f:
  print(ds,subprocess.Popen([str(PY),'-m','baseline.stpq.p6_build_profile.extra_audit'],env=env,stdout=f,stderr=subprocess.STDOUT,start_new_session=True).pid)
