"""Sequential single-GPU GANNS suite with per-process GPU monitoring."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[2]

def main():
    p=argparse.ArgumentParser();p.add_argument('--gpu',default='0');a=p.parse_args()
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=a.gpu,CUDA_MODULE_LOADING='EAGER',
             LD_LIBRARY_PATH=str(ROOT/'.conda/envs/TCR/lib'),OPENBLAS_NUM_THREADS='8',OMP_NUM_THREADS='8')
    for name in ('SIFT','T2I','LAION'):
        folder=ROOT/'V100/anns_ganns'
        with (folder/f'{name}.log').open('x') as log, (folder/f'{name}_gpu.jsonl').open('x') as monitor:
            child=subprocess.Popen([sys.executable,str(Path(__file__).with_name('benchmark.py')),'--dataset',name],env=env,stdout=log,stderr=subprocess.STDOUT)
            while True:
                record=dict(time=datetime.now(timezone.utc).isoformat(),benchmark_pid=child.pid,gpu=a.gpu)
                for key,fields in [('gpus','index,uuid,pstate,memory.used,utilization.gpu,clocks.current.sm,clocks.current.memory,power.draw'),
                                   ('processes','gpu_uuid,pid,process_name,used_memory')]:
                    flag='--query-gpu=' if key=='gpus' else '--query-compute-apps='
                    record[key]=subprocess.check_output(['nvidia-smi',flag+fields,'--format=csv'],text=True,timeout=10)
                monitor.write(json.dumps(record)+'\n');monitor.flush()
                try:
                    code=child.wait(timeout=5)
                    if code: raise SystemExit(code)
                    break
                except subprocess.TimeoutExpired: pass
        print(name,'complete',flush=True)

if __name__=='__main__': main()
