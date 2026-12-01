"""Detached, source-locked, exclusive-device profiling queue."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time
from baseline.partition_ablation.common import dump
from baseline.rabitq_comparison.gpu import NVML

ROOT = Path('/home/lwx')
RUN = ROOT/'V100/index_build_optimization/20261201_center_update_profile'


def sources():
    paths = [ROOT/'scann_indexing.py']
    for folder in ('baseline/center_update_profile', 'baseline/index_build_kernels',
                   'baseline/partition_ablation'):
        paths.extend(p for p in (ROOT/folder).iterdir() if p.suffix in ('.py','.cu','.cpp'))
    return {str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('--gpu', type=int, required=True)
    args = parser.parse_args(); RUN.mkdir(parents=True, exist_ok=True)
    lock = (RUN/'queue.lock').open('w'); fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert json.loads((RUN/'SMOKE.json').read_text())['status']=='complete'
    frozen = sources(); dump(RUN/'SOURCE_LOCK.json', frozen)
    nv = NVML(); device = nv.state(args.gpu)
    dump(RUN/'ENVIRONMENT.json', dict(device=device, python=str(ROOT/'.conda/envs/TCR/bin/python'),
         git_head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
         note='Source hashes identify preexisting uncommitted code; no production changes in this task.'))
    env = os.environ.copy(); prefix=ROOT/'.conda/envs/TCR'
    env.update(CUDA_VISIBLE_DEVICES=device['uuid'], CUDA_HOME=str(prefix),
               TORCH_CUDA_ARCH_LIST='7.0', MAX_JOBS='2', OMP_NUM_THREADS='8',
               MKL_NUM_THREADS='8', OPENBLAS_NUM_THREADS='8', PYTHONUNBUFFERED='1')
    env['PATH']=str(prefix/'bin')+':'+env.get('PATH','')
    jobs=[('formal',i) for i in range(3)]+[('diagnostic',0)]
    done=[]
    for action, repeat in jobs:
        job=f'{action}_{repeat}' if action=='formal' else action
        if (RUN/f'{job}.json').exists():
            assert json.loads((RUN/f'{job}.json').read_text())['status']=='complete'
            done.append(job); continue
        while not nv.idle(args.gpu):
            dump(RUN/'PROGRESS.json',dict(status='waiting_for_gpu',job=job,completed=done,gpu=args.gpu))
            time.sleep(10)
        assert sources()==frozen, 'Source drift'
        with (RUN/f'{job}.log').open('x') as log, (RUN/f'{job}.gpu.jsonl').open('x') as monitor:
            child=subprocess.Popen([str(prefix/'bin/python'),'-m','baseline.center_update_profile.run',
                action,'--repeat',str(repeat)],cwd=ROOT,env=env,stdin=subprocess.DEVNULL,
                stdout=log,stderr=subprocess.STDOUT)
            dump(RUN/'PROGRESS.json',dict(status='running',job=job,pid=child.pid,completed=done,gpu=args.gpu))
            contaminated=False
            while child.poll() is None:
                state=nv.state(args.gpu); state['epoch']=time.time()
                monitor.write(json.dumps(state)+'\n'); monitor.flush()
                if any(p['pid']!=child.pid for p in state['processes']):
                    contaminated=True
                    child.terminate(); child.wait(); break
                time.sleep(.5)
        if child.returncode or contaminated:
            dump(RUN/'PROGRESS.json',dict(status='failed',job=job,returncode=child.returncode,
                                         foreign_gpu_activity=contaminated,completed=done))
            raise RuntimeError(f'{job} failed; inspect preserved logs')
        assert sources()==frozen, 'Source drift during run'
        done.append(job)
    dump(RUN/'PROGRESS.json',dict(status='complete',completed=done,gpu=args.gpu))


if __name__=='__main__': main()
