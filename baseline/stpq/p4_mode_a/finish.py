"""Detached completion monitor; report generation starts only after all workers finish."""
from .common import *

def main():
 while not all((OUT/ds/'COMPLETE.json').exists() for ds in CONFIGS):
  done=[ds for ds in CONFIGS if (OUT/ds/'COMPLETE.json').exists()]
  print('WAIT',done,flush=True);time.sleep(30)
 if not (OUT/'DBPEDIA/NATIVE_QUERY_MEMORY.json').exists():
  r=subprocess.run([str(PY),'-m','baseline.stpq.p4_mode_a.launch','native_memory','DBPEDIA'],capture_output=True,text=True,check=True)
  print(r.stdout,flush=True);job=json.loads(r.stdout.strip().splitlines()[-1]);proc=Path('/proc')/str(job['pid'])
  while proc.exists():
   try:
    if proc.joinpath('stat').read_text().split(') ')[1].split()[0]=='Z':break
   except FileNotFoundError:break
   time.sleep(10)
  assert (OUT/'DBPEDIA/NATIVE_QUERY_MEMORY.json').exists(),job
 for name in ['source_diagnostics','analyze','plot','split_robustness','final_report','audit']:
  print('FINALIZE',name,flush=True)
  subprocess.run([str(PY),'-m','baseline.stpq.p4_mode_a.'+name],cwd=ROOT,check=True)
 print('FINALIZATION COMPLETE',flush=True)
if __name__=='__main__':main()
