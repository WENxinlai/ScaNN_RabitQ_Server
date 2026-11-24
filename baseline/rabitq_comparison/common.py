"""Paths and strict audit IO; importing this module does not run a benchmark."""
from pathlib import Path
import hashlib
import json
import os

ROOT = Path('/home/lwx')
DATASET = os.environ.get('RABITQ_DATASET', 'T2I')
if DATASET not in ('T2I', 'SIFT'):
    raise ValueError('RABITQ_DATASET must be T2I or SIFT')
RUN_NAME = '20261124_quantization_v1' if DATASET == 'T2I' else '20261124_quantization_sift_v1'
RUN = ROOT/'V100/rabitq_comparison'/RUN_NAME
CACHE = ROOT/'.cache/rabitq_comparison'/RUN_NAME
METHODS = ('torch', 'fused', 'cuvs_slow', 'cuvs_fast')


def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False)+'\n')
    tmp.replace(path)


def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()
