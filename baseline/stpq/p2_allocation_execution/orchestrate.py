"""Detached dependency scheduler; no foreign-process termination."""
import time,subprocess
from .common import *
from .launch import launch

def state(name):
 p=OUT/'worker_status'/(name+'.json')
 return read(p)['status'] if p.exists() else 'PENDING'
def main():
 tasks=[('calibrate',d,[]) for d in DATASETS]+[('budgets',d,[]) for d in PRIMARY]+[('partition',d,[]) for d in PRIMARY]
 for d in DATASETS:
  tasks += [('a3',d,['calibrate_'+d]),('cost',d,['a3_'+d]),('oracle',d,['cost_'+d,'LODO'])]
 tasks += [('budgets','DEEP',['extended_smoke']),('budgets','OPENAI',['oracle_OPENAI'])]
 tasks += [('pairing',d,['budgets_'+d]) for d in PRIMARY]
 tasks += [('fallback','DEEP',['budgets_DEEP','extended_smoke'])]
 for d in PRIMARY:tasks += [('auto_calibrate',d,['partition_'+d,'calibrate_'+d]),('auto_evaluate',d,['auto_calibrate_'+d])]
 while True:
  if all(state('calibrate_'+d)=='PASS' for d in DATASETS) and not (OUT/'p2_1/LODO_LOCK.json').exists():
   subprocess.run([str(PYTHON),'-m',__package__+'.lodo'],cwd=ROOT,check=True)
  for kind,ds,deps in tasks:
   name=kind+'_'+ds
   if state(name)!='PENDING':continue
   ready=all((OUT/'p2_1/LODO_LOCK.json').exists() if x=='LODO' else state(x)=='PASS' for x in deps)
   if not ready:continue
   if kind in ['a3','oracle'] and sum(state(k+'_'+d)=='RUNNING' for k in ['a3','oracle'] for d in DATASETS)>=2:continue
   try:launch(kind,ds)
   except RuntimeError:pass
  statuses={k+'_'+d:state(k+'_'+d) for k,d,_ in tasks};dump(OUT/'QUEUE_STATUS.json',dict(updated=time.time(),tasks=statuses))
  if all(v=='PASS' for v in statuses.values()):break
  time.sleep(15)
if __name__=='__main__':main()
