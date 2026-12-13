import json
import os
import subprocess
import time
from .common import *


def main():
    os.sched_setaffinity(0,{24,25});last=-1
    while True:
        status=json.loads((OUT/'QUEUE_STATUS.json').read_text()) if (OUT/'QUEUE_STATUS.json').exists() else {}
        done=len(list((OUT/'runs').glob('*/RESULT.json')))
        if done and done!=last:
            p=subprocess.run([str(ROOT/'.conda/envs/TCR/bin/python'),'-m','baseline.spherical_cuda.report'],cwd=ROOT)
            if p.returncode:dump(CACHE/'REPORT_FAILURE.json',dict(returncode=p.returncode,completed=done))
            last=done
        if status.get('status')=='complete':
            p=subprocess.run([str(ROOT/'.conda/envs/TCR/bin/python'),'-u','-m','baseline.spherical_cuda.finalize'],cwd=ROOT)
            if p.returncode:dump(CACHE/'DELIVERY_BLOCKED.json',dict(status='finalize_failed',returncode=p.returncode))
            return
        if status.get('status') in ['failed','stopped_foreign_gpu_process']:
            dump(CACHE/'DELIVERY_BLOCKED.json',status);return
        time.sleep(30)


if __name__=='__main__':main()
