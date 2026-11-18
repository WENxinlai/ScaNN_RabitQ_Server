"""Reproducible build-only suite. No benchmark runs at import time."""
import hashlib
import json
import os
from pathlib import Path

ROOT = Path('/home/lwx')
RUN = ROOT/'V100/index_build_comparison/20261118_formal_v1'
CACHE = ROOT/'.cache/index_build_comparison/20261118_formal_v1'
METHODS = ['ivf_flat', 'ivf_pq', 'ivf_rabitq', 'scann', 'semhash', 'nemo']
DATASETS = ['SIFT', 'T2I', 'LAION']


def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False)+'\n')
    temp.replace(path)


def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def affinity():
    cpus = json.loads((RUN/'LOCK.json').read_text())['cpus']
    os.sched_setaffinity(0, cpus)
    return cpus
