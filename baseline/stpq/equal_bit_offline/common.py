import csv
import hashlib
import json
from pathlib import Path
import numpy as np
from baseline.stpq.pure_quant_comparison import common as prior

ROOT = Path('/home/lwx')
HERE = ROOT / 'baseline/stpq/equal_bit_offline'
OUT = ROOT / 'V100/stpq/equal_bit_offline'
CACHE = ROOT / '.cache/stpq/equal_bit_offline'
PYTHON = ROOT / '.conda/envs/TCR/bin/python'
DATASETS = ('LAION', 'COHERE', 'GIST')
TCS = {'LAION': [24,32,48], 'COHERE': [64,96,128], 'GIST': [48,64,96]}
MAIN = {'LAION':32, 'COHERE':96, 'GIST':64}
HEADS = {'LAION':[128,160,192,256], 'COHERE':[192], 'GIST':[160]}
RS = {'LAION':[128,256], 'COHERE':[128], 'GIST':[64]}
LK = {'LAION':32, 'COHERE':32, 'GIST':16}
FROZEN = {'LAION':256, 'COHERE':192, 'GIST':160}
dump, file_sha, array_sha = prior.dump, prior.file_sha, prior.array_sha

def write_csv(path, rows, fields=None):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    keys=fields or list(dict.fromkeys(k for row in rows for k in row))
    temp=path.with_suffix('.tmp')
    with temp.open('w') as f:
        w=csv.DictWriter(f,keys);w.writeheader();w.writerows(rows)
    temp.replace(path)

def archived(ds, method):
    rows=list(csv.DictReader((prior.OUT/'SUMMARY.csv').open()))
    row=next(r for r in rows if r['dataset']==ds and r['method_key']==method)
    return {k:float(row[k+'_mean']) for k in ('resident_mib','random_rmse','neighbor_rmse')}

def verified_inputs(ds):
    arrays=prior.inputs(ds);c,l,ph=prior.partition(ds)
    reference=json.loads((prior.FIXED_OUT/'partition'/ds/'RESULT.json').read_text())['input_manifest']
    hashes={}
    for name,a in zip(('base','query','gt'),arrays):
        expected=reference[name+'_sha256']  # Missing hashes are an error, never silently skipped.
        actual=array_sha(a);assert actual==expected,(ds,name)
        hashes[name+'_sha256']=actual
    hashes.update(ph)
    path=prior.CACHE/ds/'pairs.npz'
    ref=json.loads((prior.OUT/'ground_truth'/ds/'RESULT.json').read_text())
    assert file_sha(path)==ref['pairs_file_sha']
    pairs=dict(np.load(path))
    for k in ('gt','random_query','random_db'):
        assert array_sha(pairs[k])==ref['pair_hashes'][k],k
    assert len(pairs['random_query'])==100000 and pairs['gt'].shape==(len(arrays[1]),100)
    hashes.update(pairs_file_sha256=ref['pairs_file_sha'],pair_hashes=ref['pair_hashes'],
                  pair_manifest_sha256=file_sha(prior.OUT/'ground_truth'/ds/'RESULT.json'))
    return arrays,c,l,pairs,hashes

def protected_files():
    paths=[ROOT/n for n in ('scann_indexing.py','gemini_quantize.py','integration_copy.py')]
    paths+=list((ROOT/'baseline/stpq').glob('*.cu'))
    paths+=list((ROOT/'baseline/stpq').glob('*.py'))
    for folder in ('baseline/stpq/fixed_cuvs_partition','baseline/stpq/pure_quant_comparison'):
        paths += [p for p in (ROOT/folder).rglob('*') if p.suffix in ('.py','.cu','.md')]
    paths += [p for p in (ROOT/'cuvs_rabitq').rglob('*') if p.is_file() and p.suffix in ('.cu','.cuh','.cpp','.hpp','.h','.c') and 'build' not in p.parts]
    for folder in ('V100/stpq/pure_quant_comparison','V100/stpq/fixed_cuvs_partition_ablation','V100/stpq/why_faster_than_cuvs'):
        paths += [p for p in (ROOT/folder).rglob('*') if p.is_file()]
    return sorted(set(paths))

def source_hashes():
    return {str(p.relative_to(ROOT)):file_sha(p) for p in sorted(HERE.glob('*')) if p.suffix in ('.py','.md')}

def protected_hashes():
    return {str(p.relative_to(ROOT)):file_sha(p) for p in protected_files()}

def configure():
    import torch
    torch.set_num_threads(8);torch.manual_seed(100)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction=False

def config_id(c):
    return '_'.join(str(c[k]) for k in ('scheme','dh','head_kind','head_group','tail_kind','tail_group','tail_bits','alpha','rotation'))

def config(scheme,dh,tail_kind='sym15',tail_group=32,tail_bits=4,
           alpha=False,rotation='none',head_kind='fp16',head_group=0):
    return dict(scheme=scheme,dh=dh,head_kind=head_kind,head_group=head_group,
                tail_kind=tail_kind,tail_group=tail_group,tail_bits=tail_bits,
                alpha=alpha,rotation=rotation)
