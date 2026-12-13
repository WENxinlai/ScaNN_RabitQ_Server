"""Background CPU-only progress rendering and audit-gated delivery."""
import json
import os
import subprocess
import time
from .common import *

def main():
    os.sched_setaffinity(0,{24,25});last=-1
    while True:
        p=OUT/'QUEUE_STATUS.json'
        status=json.loads(p.read_text()) if p.exists() else {}
        done=len(list((OUT/'runs').glob('*/RESULT.json')))
        if done!=last:
            from .report import main as report
            report();last=done
        if status.get('status')=='complete':
            result=subprocess.run([str(ROOT/'.conda/envs/TCR/bin/python'),'-u','-m','baseline.e2e_dedup_v3.finalize'],cwd=ROOT)
            if result.returncode:dump(CACHE/'DELIVERY_BLOCKED.json',dict(status='delivery_failed',returncode=result.returncode,log=str(CACHE/'WATCH.log')))
            return
        if status.get('status') in ['failed','stopped_foreign_gpu_process']:
            dump(CACHE/'DELIVERY_BLOCKED.json',status);return
        time.sleep(30)

if __name__=='__main__':main()
