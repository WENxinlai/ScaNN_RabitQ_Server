"""Resumable detached experiment queue; existing completed results are not rerun."""
import os,time,subprocess
from .common import *
from .launch import launch

def alive(pid):
 try:os.kill(pid,0);return True
 except ProcessLookupError:return False

def main():
 if not (OUT/'EXPERIMENT_LOCK.json').exists():subprocess.run([str(PYTHON),'-m',__package__+'.protocol'],cwd=ROOT,check=True)
 lock();jobs=[('smoke',None)]+[('formal',d) for d in PRIMARY]+[('calibrate',d) for d in DATASETS]+[('attribution',None),('clean_bias',None),('rmse_ci',None)]+[(k,d) for k in ['diagnostics','decode_cost','oracle','lodo_validate'] for d in (DATASETS if k in ['oracle','lodo_validate'] else PRIMARY)]
 attempts={}
 def name(k,d):return k+('_'+d if d else '')
 def status(k,d):
  p=OUT/'worker_status'/(name(k,d)+'.json');return read(p) if p.exists() else {}
 while True:
  if all(status('calibrate',d).get('status')=='PASS' for d in DATASETS) and not (OUT/'p1_3/LODO_LOCK.json').exists():
   subprocess.run([str(PYTHON),'-m',__package__+'.lodo_lock'],cwd=ROOT,check=True);p=OUT/'p1_3/LODO_LOCK.json';p.with_suffix('.sha256').write_text(sha(p)+'\n')
  pending=[]
  for k,d in jobs:
   st=status(k,d)
   if st.get('status')=='PASS':continue
   pending.append(name(k,d))
   if st.get('status')=='RUNNING' and alive(st['pid']):continue
   if k!='smoke' and status('smoke',None).get('status')!='PASS':continue
   if k=='clean_bias' and status('attribution',None).get('status')!='PASS':continue
   if k=='oracle' and status('calibrate',d).get('status')!='PASS':continue
   if k=='lodo_validate' and not (OUT/'p1_3/LODO_LOCK.sha256').exists():continue
   key=name(k,d)
   if attempts.get(key,0)>=2:raise RuntimeError('Worker needs diagnosis before retry: '+key)
   # A launched process can still be importing before worker_status is written.
   if any(read(p)['command'][-(1 if d is None else 2):]==([k] if d is None else [k,d]) and alive(read(p)['pid']) for p in (OUT/'launches').glob('*.json')):continue
   try:launch(k,d);attempts[key]=attempts.get(key,0)+1
   except RuntimeError as e:
    if 'No idle GPU' not in str(e):raise
  if not pending:break
  print('Pending:',pending,flush=True);time.sleep(10)
 for mod in ['statistics','plot','report','audit']:subprocess.run([str(PYTHON),'-m',__package__+'.'+mod],cwd=ROOT,check=True)
if __name__=='__main__':main()
