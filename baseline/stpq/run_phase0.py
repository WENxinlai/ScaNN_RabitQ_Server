"""Detached, sequential Phase 0 queue. Stops on failure; never starts Phase 1."""
import os,subprocess,sys,time,json,hashlib
from pathlib import Path
R=Path(__file__).resolve().parents[2];O=R/'V100/stpq/phase0_feasibility';O.mkdir(parents=True,exist_ok=True)
from offline_feasibility import dump,report
roots=['scann_indexing.py','gemini_quantize.py','integration_copy.py']
hashes={p:hashlib.sha256((R/p).read_bytes()).hexdigest() for p in roots}
dump(O/'QUEUE.json',dict(status='running',pid=os.getpid(),gpu=os.getenv('CUDA_VISIBLE_DEVICES'),root_sha256_before=hashes))
try:
 for ds in ['sift','t2i','laion']:
  with (O/f'{ds}.log').open('a') as f:
   subprocess.run([sys.executable,str(R/'baseline/stpq/offline_feasibility.py'),'--dataset',ds],cwd=R,stdout=f,stderr=subprocess.STDOUT,check=True)
 report(O)
 after={p:hashlib.sha256((R/p).read_bytes()).hexdigest() for p in roots}
 dump(O/'QUEUE.json',dict(status='complete',pid=os.getpid(),root_sha256_before=hashes,root_sha256_after=after,production_unchanged=hashes==after))
except BaseException as e:
 dump(O/'QUEUE.json',dict(status='failed',pid=os.getpid(),dataset=ds,error=str(e),root_sha256_before=hashes));raise
