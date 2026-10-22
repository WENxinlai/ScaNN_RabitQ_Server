"""Run the three approved calibration workloads serially on one V100."""
import argparse
import json
from pathlib import Path
import subprocess
from baseline.incremental_dedup.common import ROOT, write_json


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--gpu', required=True)
    p.add_argument('--run', type=Path, required=True)
    args = p.parse_args()
    assert json.loads((args.run / 'native_smoke_v4/VALIDATION.json').read_text())['status'] == 'passed'
    status = dict(status='running', gpu=args.gpu, completed=[])
    if (args.run / 'NATIVE_QUEUE.json').exists():
        raise FileExistsError('Queue is append-only by run; do not overwrite prior attempts')
    write_json(args.run / 'NATIVE_QUEUE.json', status)
    for name, tau in [('LAION', '.35'), ('T2I', '.55'), ('SIFT', '.95')]:
        out = args.run / f'native_{name}_v1'
        cmd = ['bash', str(ROOT / 'baseline/incremental_dedup/run.sh'), args.gpu, 'nemo',
               '-m', 'baseline.incremental_dedup.tune_native', '--calibration', str(args.run / name),
               '--tau', tau, '--output', str(out)]
        status['current'] = name
        write_json(args.run / 'NATIVE_QUEUE.json', status)
        with out.with_suffix('.log').open('x') as log:
            result = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=ROOT)
        if result.returncode:
            status.update(status='failed', returncode=result.returncode)
            write_json(args.run / 'NATIVE_QUEUE.json', status)
            raise SystemExit(result.returncode)
        assert json.loads((out / 'NATIVE_CALIBRATION.json').read_text())['status'] == 'complete'
        status['completed'].append(name)
        write_json(args.run / 'NATIVE_QUEUE.json', status)
    status.update(status='complete', current=None)
    write_json(args.run / 'NATIVE_QUEUE.json', status)


if __name__ == '__main__':
    main()
