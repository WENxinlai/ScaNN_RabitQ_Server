"""Supervise a resumed, unchanged formal grid and its final audit/synchronization."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback
from baseline.incremental_dedup.common import ROOT, write_json
from baseline.incremental_dedup.progress import update


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', type=Path, required=True)
    p.add_argument('--archive', type=Path, required=True)
    a = p.parse_args()
    cache = ROOT / '.cache/semantic_dedup_incremental' / a.run.name
    guard = (cache / 'recovery.lock').open('a')
    fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
    a.archive.mkdir(parents=True, exist_ok=False)
    for name in ['QUEUE_measure.json', 'PROGRESS.md', 'PROGRESS.json', 'FINALIZATION.json']:
        shutil.copy2(a.run / name, a.archive / name)
    if (cache / 'GIT_SYNC.json').exists():
        shutil.move(str(cache / 'GIT_SYNC.json'), str(a.archive / 'GIT_SYNC.json'))
    state = dict(status='resuming', pid=os.getpid(), started_unix=time.time(),
        last_recorded_progress='2026-10-22 16:11 Asia/Shanghai',
        cause='Unknown; prior queue and monitors absent, stale running state; GPU0 confirmed idle',
        policy='Same GPU0, data, thresholds, kernels and sweep. Preserve completed configs; restart incomplete configs with warmups.')
    write_json(a.archive / 'RECOVERY.json', state)
    provenance = json.loads((a.run / 'PROVENANCE.json').read_text())
    provenance.setdefault('recoveries', []).append(dict(archive=str(a.archive), **state))
    write_json(a.run / 'PROVENANCE.json', provenance)
    write_json(a.run / 'FINALIZATION.json', dict(status='waiting_for_measurements', recovery=str(a.archive)))
    try:
        cmd = ['bash', str(ROOT / 'baseline/incremental_dedup/run.sh'), '0', 'prepare', '-m',
            'baseline.incremental_dedup.queue_formal', '--gpu', '0', '--run', str(a.run),
            '--calibration', str(a.run.parent / '20261022_calibration_v1'), '--phase', 'measure',
            '--resume-archive', str(a.archive)]
        with (cache / 'recovery_queue.log').open('a') as log:
            child = subprocess.Popen(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
            state.update(queue_pid=child.pid, status='running')
            while child.poll() is None:
                state['heartbeat_unix'] = time.time()
                write_json(a.archive / 'RECOVERY.json', state)
                update(a.run)
                time.sleep(30)
            if child.returncode:
                raise RuntimeError(f'Resumed queue exited {child.returncode}')
        update(a.run)
        state['status'] = 'auditing'; write_json(a.archive / 'RECOVERY.json', state)
        write_json(a.run / 'FINALIZATION.json', dict(status='auditing_and_rendering'))
        subprocess.run([sys.executable, '-B', '-m', 'baseline.incremental_dedup.report_formal',
            '--run', str(a.run)], check=True, cwd=ROOT)
        audit = json.loads((a.run / 'FINAL_AUDIT.json').read_text())
        assert audit['status'] == 'passed'
        write_json(a.run / 'FINALIZATION.json', dict(status='complete', configurations=audit['configurations'], trials=audit['trials']))
        state.update(status='complete', finished_unix=time.time()); write_json(a.archive / 'RECOVERY.json', state)
        subprocess.run([sys.executable, '-B', '-m', 'baseline.incremental_dedup.sync_finished',
            '--run', str(a.run)], check=True, cwd=ROOT)
    except BaseException:
        state.update(status='failed', traceback=traceback.format_exc(), finished_unix=time.time())
        write_json(a.archive / 'RECOVERY.json', state)
        write_json(a.run / 'FINALIZATION.json', dict(status='failed', recovery=str(a.archive), traceback=state['traceback']))
        raise


if __name__ == '__main__':
    main()
