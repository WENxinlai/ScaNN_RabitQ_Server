"""Detached serial suite with frozen-source and idle-GPU gates."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import time
from baseline.rabitq_comparison.common import ROOT,dump,digest
from baseline.rabitq_comparison.gpu import NVML

RUN=ROOT/'V100/emeans_avq/20261204_sift_v1'


def main():
    p=argparse.ArgumentParser();p.add_argument('--gpu',type=int,default=4);a=p.parse_args()
    RUN.mkdir(parents=True,exist_ok=True)
    lock=(RUN/'queue.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    source=json.loads((RUN/'SOURCE_LOCK.json').read_text())
    for name,h in source['files'].items(): assert digest(name)==h,name
    assert json.loads((RUN/'GPU_CORRECTNESS.json').read_text())['status']=='correctness_passed'
    gpu=NVML();assert gpu.idle(a.gpu),'GPU not idle; no work started'
    env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES=str(a.gpu),CUDA_HOME=str(ROOT/'.conda/envs/TCR'),
        TORCH_CUDA_ARCH_LIST='7.0',MAX_JOBS='4',OMP_NUM_THREADS='8',MKL_NUM_THREADS='8',
        OPENBLAS_NUM_THREADS='8',PATH=str(ROOT/'.conda/envs/TCR/bin')+':'+env.get('PATH',''))
    state=dict(status='running',gpu=gpu.state(a.gpu),completed=[],queue_pid=os.getpid(),start_epoch=time.time())
    dump(RUN/'PROGRESS.json',state)
    jobs=[(f'build_{i}',['--phase','build','--repeat',str(i)]) for i in range(3)]+[('query',['--phase','query'])]
    try:
        for name,args in jobs:
            for file,h in source['files'].items(): assert digest(file)==h,file
            assert gpu.idle(a.gpu),f'GPU busy before {name}'
            with (RUN/f'{name}.log').open('w') as log:
                proc=subprocess.Popen([str(ROOT/'.conda/envs/TCR/bin/python'),'-u','-m','baseline.emeans_avq.worker',*args],
                    cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL)
                state.update(current=name,worker_pid=proc.pid);dump(RUN/'PROGRESS.json',state)
                with (RUN/'GPU_MONITOR.jsonl').open('a') as monitor:
                    while proc.poll() is None:
                        snap=gpu.state(a.gpu);snap.update(epoch=time.time(),job=name)
                        monitor.write(json.dumps(snap)+'\n');monitor.flush()
                        foreign=[p for p in snap['processes'] if p['pid']!=proc.pid]
                        if foreign:
                            proc.terminate();proc.wait(timeout=30)
                            raise RuntimeError(f'Foreign process on GPU; stopped own worker: {foreign}')
                        time.sleep(.5)
                if proc.returncode: raise RuntimeError(f'{name} exited {proc.returncode}; see its log')
            record=json.loads((RUN/f'{name}.json').read_text());assert record['status']=='complete'
            state['completed'].append(name);dump(RUN/'PROGRESS.json',state)
            print('DONE',name,flush=True)
        state.update(status='complete',current=None,end_epoch=time.time())
    except BaseException as e:
        state.update(status='failed',error=repr(e),end_epoch=time.time());raise
    finally:dump(RUN/'PROGRESS.json',state)


if __name__=='__main__':main()
