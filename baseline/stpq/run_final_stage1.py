"""Detached serial queue; wait for data and an idle GPU, preserve checkpoints."""
import argparse
import fcntl
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from prepare_text_stage1 import CACHE, OUT, ROOT, write_json


def idle_gpu(required=None):
    text=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.free,utilization.gpu','--format=csv,noheader,nounits'],text=True)
    for line in text.splitlines():
        gpu,free,util=map(int,line.split(','))
        if free>=30000 and util==0 and (required is None or gpu==required):return gpu
    return None


def main(required_gpu=None):
    OUT.mkdir(parents=True,exist_ok=True)
    lock=open(OUT/'queue.lock','a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    write_json(OUT/'QUEUE_STATUS.json',dict(status='running',pid=os.getpid(),started=time.time()))
    fixed_gpu=required_gpu
    for ds in ['COHERE','OPENAI']:
        if (OUT/ds/'RESULT.json').exists():continue
        while not (CACHE/ds/'SPLIT.json').exists():
            write_json(OUT/'QUEUE_STATUS.json',dict(status='waiting_for_data',dataset=ds,pid=os.getpid(),updated=time.time()))
            # Download runs in its own detached session; no duplicate writer.
            pidfile=OUT/'DOWNLOAD_PID'
            if pidfile.exists():
                try:
                    download_pid=int(pidfile.read_text())
                    os.kill(download_pid,0)
                    if Path(f'/proc/{download_pid}/stat').read_text().split()[2]=='Z':
                        raise ProcessLookupError('Downloader is a zombie')
                except ProcessLookupError:raise RuntimeError('Downloader exited before split completed; inspect DOWNLOAD.log and resume download')
            time.sleep(20)
        gpu=None
        while gpu is None:
            proposed=idle_gpu(fixed_gpu)
            time.sleep(5)
            if proposed is not None and idle_gpu(fixed_gpu)==proposed:gpu=proposed
            else:
                write_json(OUT/'QUEUE_STATUS.json',dict(status='waiting_for_idle_gpu',dataset=ds,pid=os.getpid(),updated=time.time()))
                time.sleep(20)
        env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES=str(gpu),OMP_NUM_THREADS='8',OPENBLAS_NUM_THREADS='8',MKL_NUM_THREADS='8',PYTHONUNBUFFERED='1')
        fixed_gpu=gpu
        env['PATH']=str(Path(sys.executable).parent)+':'+env.get('PATH','')
        env['CUDA_HOME']=str(Path(sys.executable).parent.parent)
        write_json(OUT/'QUEUE_STATUS.json',dict(status='evaluating',dataset=ds,gpu=gpu,pid=os.getpid(),updated=time.time()))
        print('START',ds,'GPU',gpu,flush=True)
        with (OUT/ds/'RUN.log').open('ab',buffering=0) as log:
            subprocess.run([sys.executable,'-u',str(ROOT/'baseline/stpq/final_stage1.py'),'--dataset',ds],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
        print('FINISHED',ds,flush=True)
    subprocess.run([sys.executable,str(ROOT/'baseline/stpq/final_stage1.py'),'--report'],cwd=ROOT,check=True)
    write_json(OUT/'QUEUE_STATUS.json',dict(status='complete',pid=os.getpid(),finished=time.time()))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--gpu',type=int,help='Pin to a physical GPU to avoid other queues.')
    args=parser.parse_args()
    try:main(args.gpu)
    except Exception as exc:
        write_json(OUT/'QUEUE_STATUS.json',dict(status='failed',pid=os.getpid(),error=repr(exc),updated=time.time()))
        raise
