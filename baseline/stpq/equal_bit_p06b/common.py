import csv
import json
from baseline.stpq.equal_bit_p06 import common as prior
from baseline.stpq.equal_bit_p06.common import ROOT,PYTHON,DATASETS,DIMS,NS,RETRIEVAL
from baseline.stpq.equal_bit_p06.common import dump,file_sha,array_sha,configure,archived,write_csv

HERE=ROOT/'baseline/stpq/equal_bit_p06b'
OUT=ROOT/'V100/stpq/equal_bit_p06b'
CACHE=ROOT/'.cache/stpq/equal_bit_p06b'

def sources():
    return {str(p.relative_to(ROOT)):file_sha(p) for p in sorted(HERE.glob('*')) if p.suffix in ('.py','.md')}

def protected():
    result=prior.protected()
    for folder in (prior.HERE,prior.OUT):
        for p in folder.rglob('*'):
            if p.is_file() and '__pycache__' not in p.parts:result[str(p.relative_to(ROOT))]=file_sha(p)
    return result

def select(ds,policy='max_head_two_plus_best'):
    rows=list(csv.DictReader((prior.OUT/'PASSING_CONFIGS.csv').open()))
    configs=[]
    for row in rows:
        if row['dataset']==ds:
            path=prior.OUT/ds/'configs'/row['config_id']/'RESULT.json'
            r=json.loads(path.read_text());assert r['passing'] and r['phase']=='grid'
            for key in ('neighbor_rmse','resident_bytes'):assert float(row[key])==r[key]
            configs.append(r)
    assert len(configs)=={'LAION':2,'COHERE':25,'GIST':28}[ds]
    rank=lambda r:(r['neighbor_rmse'],r['resident_bytes'],r['config_id'])
    if ds=='LAION':return sorted(configs,key=rank)
    descending=sorted(configs,key=lambda r:(-r['dims'][0],*rank(r)))
    if policy=='strict_max_head_three':return descending[:3]
    assert policy=='max_head_two_plus_best'
    chosen=descending[:2];best=min(configs,key=rank)
    if best not in chosen:chosen.append(best)
    else:chosen.append(next(r for r in descending if r not in chosen))
    return chosen

def budgets(ds,adapt=True):
    tc,r,k=RETRIEVAL[ds];out=[(r,k)]
    for larger in ([128,256] if ds=='GIST' else [256]):
        out.append((larger,k))
        if adapt:out.append((larger,k*larger//r))
    return out

def inventory(ds,cfg):
    rows,storage=prior.inventory(ds,cfg)
    assert cfg['beta_bits']==32
    nn=NS[ds]-(10 if ds=='GIST' else 0)
    rows=[r for r in rows if r['name']!='beta']
    rows += [dict(name='beta_head_fp16',bytes=nn*2),dict(name='beta_total_fp16',bytes=nn*2)]
    assert sum(r['bytes'] for r in rows)==storage['resident_bytes']==cfg['resident_bytes']
    return rows,storage

def load_protocol():
    result=json.loads((OUT/'CONFIRMED_PROTOCOL.json').read_text())
    assert result['confirmed'] is True
    return result
