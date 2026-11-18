"""Detached serial queue with a small-input gate and per-worker durable status."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import time
import traceback
from .common import ROOT, RUN, CACHE, METHODS, DATASETS, dump, digest
from .report import main as report


def gpu_pids(uuid):
    out = subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid',
                                   '--format=csv,noheader,nounits'], text=True)
    return {int(line.split(',')[1]) for line in out.splitlines() if line.split(',')[0].strip()==uuid}


def descendants(pid):
    out = subprocess.check_output(['ps','-eo','pid=,ppid='],text=True)
    edges = [tuple(map(int,line.split())) for line in out.splitlines()]
    found = {pid}
    while True:
        nxt = found | {p for p,parent in edges if parent in found}
        if nxt == found:
            return found
        found = nxt


def state(status, **kwargs):
    complete = 0
    for file in (RUN/'jobs').glob('*_rep[012].json'):
        item = json.loads(file.read_text())
        if item['status']=='complete': complete += 1
    value = dict(status=status, formal_completed=complete, formal_total=54,
                 queue_pid=os.getpid(), updated_unix=time.time(), **kwargs)
    dump(RUN/'PROGRESS.json', value)
    print(json.dumps(value, ensure_ascii=False), flush=True)


def run_job(lock, ds, method, rep=None):
    suffix = 'smoke' if rep is None else f'rep{rep}'
    name = f'{ds}_{method}_{suffix}'
    output = RUN/'jobs'/f'{name}.json'
    monitor = RUN/'jobs'/f'{name}_MONITOR.json'
    if output.exists():
        if (json.loads(output.read_text())['status']=='complete' and monitor.exists()
                and json.loads(monitor.read_text())['exclusive']): return
        raise RuntimeError(f'Prior incomplete/contaminated output retained: {name}')
    if shutil.disk_usage(ROOT).free < 10*1024**3:
        raise RuntimeError('Less than 10GiB free; preserve results and stop')
    gpu = method not in ['scann','semhash']
    while gpu and gpu_pids(lock['gpu_uuid']):
        state('waiting_for_gpu', current=name); time.sleep(20)
    args = ['--smoke'] if rep is None else ['--rep',str(rep)]
    command = ['bash','baseline/index_build_comparison/run.sh',lock['gpu_uuid'],method,
               '-B','-u','-m','baseline.index_build_comparison.worker',
               '--method',method,'--dataset',ds,*args]
    logfile = RUN/'logs'/f'{name}.log'; logfile.parent.mkdir(exist_ok=True)
    started = time.time(); observed = set(); snapshots = []
    with logfile.open('x') as log:
        child = subprocess.Popen(command, cwd=ROOT, stdin=subprocess.DEVNULL,
                                 stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        known = {child.pid}
        dump(RUN/'jobs'/f'{name}_PROCESS.json',dict(pid=child.pid,command=command,log=str(logfile)))
        state('smoke_check' if rep is None else 'running', current=name, child_pid=child.pid)
        while child.poll() is None:
            known |= descendants(child.pid)
            external = gpu_pids(lock['gpu_uuid'])-known if gpu else set()
            observed |= external
            snapshots.append(dict(unix=time.time(), external_gpu_pids=sorted(external)))
            dump(monitor, dict(exclusive=not observed, external_gpu_pids=sorted(observed),
                              gpu_uuid=lock['gpu_uuid'] if gpu else None, samples=snapshots))
            time.sleep(5)
    dump(monitor, dict(exclusive=not observed, external_gpu_pids=sorted(observed),
        gpu_uuid=lock['gpu_uuid'] if gpu else None, samples=snapshots,
        process_wall_s=time.time()-started, exit_code=child.returncode))
    if child.returncode:
        raise RuntimeError(f'{name} failed; inspect {logfile}')
    if observed:
        raise RuntimeError(f'External GPU process observed during {name}; do not accept timing')
    assert json.loads(output.read_text())['status']=='complete'
    report()


def main():
    p=argparse.ArgumentParser(); p.add_argument('--smoke-only',action='store_true'); a=p.parse_args()
    lock=json.loads((RUN/'LOCK.json').read_text()); assert lock['user_confirmed']
    CACHE.mkdir(parents=True,exist_ok=True)
    handle=(CACHE/'queue.lock').open('w'); fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
    try:
        for method in METHODS:
            run_job(lock,'SIFT',method)
        # T2I requires dimension padding; LAION has larger codebook/rotation shapes.
        for ds in ['T2I','LAION']:
            for method in ['ivf_pq','ivf_rabitq']:
                run_job(lock,ds,method)
        state('integration_passed')
        if a.smoke_only: return
        assert set(json.loads((RUN/'DATA.json').read_text()))==set(DATASETS)
        for path, sha in lock['source_sha256'].items():
            assert digest(ROOT/path)==sha, f'Source changed after approval lock: {path}'
        for ds in DATASETS:
            for method in METHODS:
                for rep in range(3):
                    run_job(lock, ds, method, rep)
        report(); state('complete')
    except BaseException:
        state('failed', error=traceback.format_exc()); raise


if __name__=='__main__':
    main()
