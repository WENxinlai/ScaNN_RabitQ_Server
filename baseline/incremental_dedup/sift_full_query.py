"""Supplement the raw cross-set evaluation with all 10,000 SIFT queries."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import time
import traceback

from baseline.incremental_dedup.common import ROOT, sha_file, source_manifest, write_json


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', type=Path, required=True)
    p.add_argument('--original', type=Path, required=True)
    a = p.parse_args()
    previous = json.loads((a.original/'LOCK.json').read_text())
    gpu = previous['gpu']
    hardware = subprocess.check_output(['nvidia-smi', f'--id={gpu}',
        '--query-gpu=index,uuid,name,memory.used,utilization.gpu', '--format=csv,noheader'], text=True).strip()
    parts = [s.strip() for s in hardware.split(',')]
    assert parts[-2:] == ['0 MiB', '0 %'], hardware
    assert parts[1] == json.loads((a.original/'STATUS.json').read_text())['gpu_uuid']
    a.run.mkdir(parents=True, exist_ok=False)
    lock = dict(previous, batches={'SIFT':[10000]}, query_selection_mode='all_sift_queries',
        confirmation='User explicitly requested SIFT batchsize=10000 using all original queries without a calibration holdout; retain tau=.95 and the existing search/timing protocol.',
        query_selection='Original SIFT query IDs 0..9999, each exactly once, no within-Q deduplication; includes prior 2000 calibration IDs; no threshold reselection')
    write_json(a.run/'LOCK.json', lock)
    state = dict(status='running', pid=os.getpid(), started_unix=time.time(), gpu=gpu,
        gpu_uuid=parts[1], hardware=hardware, completed=[], source_sha256=source_manifest(),
        original_run=str(a.original), original_lock_sha256=sha_file(a.original/'LOCK.json'),
        git_head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip())
    write_json(a.run/'STATUS.json', state)
    commands = [
        ('prepare', ['baseline.incremental_dedup.cross_set', '--mode', 'prepare', '--dataset', 'SIFT']),
        ('ours', ['baseline.incremental_dedup.measure', '--method', 'ours', '--dataset', 'SIFT']),
    ]
    try:
        for phase, args in commands:
            state['current'] = phase
            with (a.run/f'SIFT_{phase}.log').open('x') as log:
                child = subprocess.Popen(['bash', str(ROOT/'baseline/incremental_dedup/run.sh'), str(gpu), phase,
                    '-B', '-m', *args, '--run', str(a.run)], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
                state['child_pid'] = child.pid
                while True:
                    state['heartbeat_unix'] = time.time(); write_json(a.run/'STATUS.json',state)
                    try:
                        code = child.wait(timeout=20); break
                    except subprocess.TimeoutExpired:
                        pass
                if code:
                    raise RuntimeError(f'{phase} exited {code}')
            state['completed'].append(phase)
        state['current'] = 'audit_and_plot'; write_json(a.run/'STATUS.json',state)
        subprocess.run(['bash', str(ROOT/'baseline/incremental_dedup/run.sh'), str(gpu), 'prepare', '-B', '-m',
            'baseline.incremental_dedup.cross_set_report', '--run', str(a.original), '--sift-supplement', str(a.run)],
            cwd=ROOT,check=True)
        state.update(status='complete', current=None)
    except BaseException:
        state.update(status='failed', traceback=traceback.format_exc()); raise
    finally:
        state['finished_unix'] = time.time(); write_json(a.run/'STATUS.json',state)


if __name__ == '__main__':
    main()
