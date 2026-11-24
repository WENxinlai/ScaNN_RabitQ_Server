"""Paths and strict audit IO; importing this module does not run a benchmark."""
from pathlib import Path
import hashlib
import json

ROOT = Path('/home/lwx')
RUN = ROOT/'V100/rabitq_comparison/20261124_quantization_v1'
CACHE = ROOT/'.cache/rabitq_comparison/20261124_quantization_v1'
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
