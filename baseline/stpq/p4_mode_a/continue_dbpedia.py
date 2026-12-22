"""Wait for bounded source extraction, then prepare and measure DBpedia."""
from .common import *
import sys

def main():
 while not (OUT/'DBPEDIA_DATA_READY.json').exists():
  r=read(OUT/'DOWNLOAD_PROCESS_RESUMED.json');p=Path('/proc')/str(r['pid'])
  if not p.exists() or p.joinpath('stat').read_text().split(') ')[1].split()[0]=='Z':raise RuntimeError('DBpedia download stopped; preserve logs and recover checkpoint')
  time.sleep(20)
 for module in ['prepare_data','worker']:
  launch=subprocess.run([str(PY),'-m','baseline.stpq.p4_mode_a.launch',module,'DBPEDIA'],check=True,capture_output=True,text=True)
  print(launch.stdout,flush=True);r=json.loads(launch.stdout.strip().splitlines()[-1]);p=Path('/proc')/str(r['pid'])
  while p.exists():
   try:
    if p.joinpath('stat').read_text().split(') ')[1].split()[0]=='Z':break
   except FileNotFoundError:break
   time.sleep(20)
  marker=OUT/'DBPEDIA'/('DATA_AUDIT.json' if module=='prepare_data' else 'COMPLETE.json');assert marker.exists(),str(marker)+' missing; inspect '+r['log']
if __name__=='__main__':main()
