"""Serial execution of locked formal workload, with durable logs and progress."""
import argparse
import json
from pathlib import Path
import subprocess
from baseline.incremental_dedup.common import ROOT, write_json


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--gpu', required=True)
    p.add_argument('--run', type=Path, required=True)
    p.add_argument('--calibration', type=Path, required=True)
    p.add_argument('--phase', choices=['prepare', 'measure'], required=True)
    p.add_argument('--resume-archive', type=Path)
    a = p.parse_args()
    lock = json.loads((a.run / 'LOCK.json').read_text())
    assert lock['user_confirmed'] is True
    status_file = a.run / f'QUEUE_{a.phase}.json'
    if status_file.exists() and not a.resume_archive:
        raise FileExistsError('Preserve existing queue; use individual missing jobs for recovery')
    if a.resume_archive:
        assert a.phase == 'measure'
    jobs = []
    for dataset in ['LAION', 'T2I', 'SIFT']:
        methods = ['prepare'] if a.phase == 'prepare' else ['ours', 'nemo']
        for method in methods:
            module = 'prepare_test' if method == 'prepare' else 'measure'
            args = ['--dataset', dataset, '--run', str(a.run)]
            args += ['--calibration', str(a.calibration)] if method == 'prepare' else ['--method', method]
            jobs.append((dataset, method, module, args))
    state = dict(status='running', gpu=a.gpu, completed=[])
    write_json(status_file, state)
    for dataset, method, module, args in jobs:
        label = f'{dataset}_{method}'
        previous = a.run / dataset / method / 'RESULTS.json'
        if a.resume_archive and previous.exists():
            if json.loads(previous.read_text())['status'] == 'complete':
                state['completed'].append(label); write_json(status_file, state)
                continue
            args += ['--resume-archive', str(a.resume_archive)]
        state['current'] = label; write_json(status_file, state)
        cmd = ['bash', str(ROOT / 'baseline/incremental_dedup/run.sh'), a.gpu, method,
               '-m', f'baseline.incremental_dedup.{module}', *args]
        with (a.run / f'{label}.log').open('a' if a.resume_archive else 'x') as f:
            result = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, cwd=ROOT)
        if result.returncode:
            state.update(status='failed', returncode=result.returncode)
            write_json(status_file, state)
            raise SystemExit(result.returncode)
        state['completed'].append(label); write_json(status_file, state)
    state.update(status='complete', current=None); write_json(status_file, state)


if __name__ == '__main__':
    main()
