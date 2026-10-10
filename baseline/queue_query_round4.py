"""Run the confirmed round-4 memcheck and formal datasets sequentially."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
def now():return datetime.now(timezone.utc).isoformat()

def main():
    p=argparse.ArgumentParser();p.add_argument('--output-dir',type=Path,required=True);a=p.parse_args()
    out=a.output_dir.resolve();path=out/'QUEUE.json'
    with path.open('x') as f:f.write('{}')
    correctness=json.loads((out/'CORRECTNESS.json').read_text());assert correctness['status']=='passed'
    r={'status':'running','started':now(),'physical_gpu':os.environ['CUDA_VISIBLE_DEVICES'],'steps':[]}
    def save():path.write_text(json.dumps(r,indent=2)+'\n')
    try:
        gpu=r['physical_gpu'];uuid=subprocess.check_output(['nvidia-smi','-i',gpu,'--query-gpu=uuid','--format=csv,noheader'],text=True).strip()
        r['gpu_uuid']=uuid
        for _ in range(3):
            processes=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],text=True)
            assert not any(line.startswith(uuid+',') for line in processes.splitlines()),'GPU occupied'
            time.sleep(3)
        steps=[('memcheck',[str(Path(sys.executable).parent/'compute-sanitizer'),'--tool','memcheck','--error-exitcode','1',sys.executable,'-u','baseline/test_query_reuse.py','--output',str(out/'MEMCHECK_CORRECTNESS.json')])]
        steps += [(tool,[str(Path(sys.executable).parent/'compute-sanitizer'),'--tool',tool,'--error-exitcode','1',sys.executable,'-u','baseline/test_query_reuse.py','--focus','--output',str(out/f'{tool.upper()}_CORRECTNESS.json')]) for tool in ['racecheck','synccheck']]
        steps += [(ds,[sys.executable,'-u','baseline/benchmark_query_round4.py','--dataset',ds,'--output',str(out/f'{ds}.json')]) for ds in ['LAION','SIFT']]
        for name,cmd in steps:
            row={'name':name,'started':now()};r['steps'].append(row);save()
            with (out/f'{name}.log').open('x') as f:result=subprocess.run(cmd,cwd=ROOT,stdout=f,stderr=subprocess.STDOUT)
            row.update(finished=now(),exit_code=result.returncode);save()
            if result.returncode:raise RuntimeError(f'{name} failed; preserve outputs')
            if name in ['memcheck','synccheck']:assert 'ERROR SUMMARY: 0 errors' in (out/f'{name}.log').read_text()
            if name=='racecheck':assert 'RACECHECK SUMMARY: 0 hazards' in (out/'racecheck.log').read_text()
        r['status']='complete'
    except Exception as exc:r.update(status='failed',error=repr(exc));raise
    finally:r['finished']=now();save()

if __name__=='__main__':main()
