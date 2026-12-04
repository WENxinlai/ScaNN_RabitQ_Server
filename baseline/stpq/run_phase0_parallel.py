"""Supervise independent offline dataset workers; adopt an existing SIFT worker.

No timings from this concurrent run are used as performance measurements.
Only this supervisor writes the final shared report after all workers exit.
"""
import argparse
import fcntl
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import time
import json

from offline_feasibility import ROOT, dump, report


def alive(pid):
    try:
        # A terminated orphan may briefly be a zombie.
        return Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()[0] != 'Z'
    except FileNotFoundError:
        return False


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--adopt-sift', type=int, required=True)
    parser.add_argument('--t2i-gpu', type=int, default=5)
    parser.add_argument('--laion-gpu', type=int, default=6)
    args = parser.parse_args()
    out = ROOT/'V100/stpq/phase0_feasibility'
    lock = (out/'parallel.lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    old = json.loads((out/'QUEUE.json').read_text())
    dump(out/'SERIAL_QUEUE_ARCHIVE.json', old)
    cmdline = Path(f'/proc/{args.adopt_sift}/cmdline').read_bytes()
    assert b'offline_feasibility.py' in cmdline and b'sift' in cmdline
    assert not alive(old['pid']), 'Stop only the old queue parent before adopting its SIFT worker'
    state = dict(status='running', mode='parallel offline quality, not timing benchmark',
                 pid=os.getpid(), root_sha256_before=old['root_sha256_before'],
                 workers={'SIFT': dict(pid=args.adopt_sift, gpu=4, adopted=True, status='running')})
    processes = {}
    handles = []
    for ds, gpu in [('T2I', args.t2i_gpu), ('LAION', args.laion_gpu)]:
        previous = out/ds/'PROGRESS.json'
        assert not previous.exists(), f'{ds} already has a run; inspect before resuming'
        log = (out/f'{ds.lower()}.log').open('a')
        handles.append(log)
        command = [sys.executable, '-u', str(ROOT/'baseline/stpq/offline_feasibility.py'),
                   '--dataset', ds.lower(), '--no-report']
        proc = subprocess.Popen(command, cwd=ROOT, env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu)),
                                stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
        processes[ds] = proc
        state['workers'][ds] = dict(pid=proc.pid, gpu=gpu, adopted=False, status='running', command=command)
    dump(out/'QUEUE.json', state)
    while True:
        for ds, worker in state['workers'].items():
            running = alive(worker['pid']) if ds == 'SIFT' else processes[ds].poll() is None
            progress = out/ds/'PROGRESS.json'
            p = json.loads(progress.read_text()) if progress.exists() else {}
            worker['progress'] = p
            if not running:
                code = None if ds == 'SIFT' else processes[ds].returncode
                worker['returncode'] = code
                worker['status'] = 'complete' if p.get('status') == 'complete' and code in (None, 0) else 'failed'
        dump(out/'QUEUE.json', state)
        if all(w['status'] != 'running' for w in state['workers'].values()):
            break
        time.sleep(10)
    report(out)
    after = {f: hashlib.sha256((ROOT/f).read_bytes()).hexdigest() for f in state['root_sha256_before']}
    state.update(status='complete' if all(w['status']=='complete' for w in state['workers'].values()) else 'failed',
                 root_sha256_after=after, production_unchanged=after==state['root_sha256_before'])
    dump(out/'QUEUE.json', state)
    for h in handles:
        h.close()


if __name__ == '__main__':
    main()
