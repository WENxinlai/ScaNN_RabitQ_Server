import os,json,subprocess,time
from .common import *

def main():
    os.sched_setaffinity(0,{24,25});last=-1
    while True:
        p=OUT/'QUEUE_STATUS.json';status=json.loads(p.read_text()) if p.exists() else {}
        setup=json.loads((OUT/'SETUP_STATUS.json').read_text()) if (OUT/'SETUP_STATUS.json').exists() else {}
        count=len(list((OUT/'runs').glob('*/RESULT.json')))
        if count and count!=last:
            r=subprocess.run([str(ROOT/'.conda/envs/TCR/bin/python'),'-m','baseline.spherical_cuda_p3b.report'],cwd=ROOT)
            if r.returncode:dump(CACHE/'REPORT_FAILURE.json',dict(returncode=r.returncode,count=count))
            last=count
        if status.get('status')=='complete':
            r=subprocess.run([str(ROOT/'.conda/envs/TCR/bin/python'),'-u','-m','baseline.spherical_cuda_p3b.finalize'],cwd=ROOT)
            if r.returncode:dump(CACHE/'DELIVERY_BLOCKED.json',dict(returncode=r.returncode))
            return
        if setup.get('status')=='failed' or status.get('status') in ['failed','stopped_foreign_gpu_process']:
            dump(CACHE/'DELIVERY_BLOCKED.json',dict(setup=setup,status=status));return
        time.sleep(30)
if __name__=='__main__':main()
