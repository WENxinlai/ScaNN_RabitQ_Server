import os
import subprocess
import sys
import time
from ..common import *
from baseline.stpq.fixed_cuvs_partition.queue import snapshot

def main():
    out=OUT/'diagnostics';out.mkdir(exist_ok=True)
    while json.loads((OUT/'QUEUE_STATUS.json').read_text())['status'] not in ['complete','failed']:time.sleep(5)
    assert json.loads((OUT/'QUEUE_STATUS.json').read_text())['status']=='complete'
    for ds in CONFIG:
        while snapshot(6)['processes'] or snapshot(6)['used_mib']:time.sleep(2)
        env=os.environ.copy();env['CUDA_VISIBLE_DEVICES']='6';env['OMP_NUM_THREADS']='8'
        with (out/(ds+'.log')).open('wb') as f:
            p=subprocess.Popen([sys.executable,'-B','-u','-m','baseline.stpq.pure_quant_comparison.diagnostics.native_outlier',ds],cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
            dump(out/'QUEUE_STATUS.json',dict(status='running',dataset=ds,pid=os.getpid(),worker=p.pid))
            rc=p.wait()
        if rc:
            dump(out/'QUEUE_STATUS.json',dict(status='failed',dataset=ds,returncode=rc,pid=os.getpid()));return 1
    dump(out/'QUEUE_STATUS.json',dict(status='complete',pid=os.getpid()));return 0

if __name__=='__main__':raise SystemExit(main())
