"""Shared paths and content-addressed checkpoints for P8."""
from pathlib import Path
import os, re, sys, time, subprocess, json
from baseline.stpq.p5_lite.common import (ROOT,PY,DATASETS,RS,LK,TARGETS,TCS,
    ah,sha,read,dump,csv_write,configure,sync_time,resident,np)
from baseline.stpq.p7_6_budget import common as previous

RUN=os.environ.get('P8_RUN','run_20261226_01')
if not re.fullmatch(r'run_[0-9]{8}_[0-9]+', RUN):
    raise ValueError(RUN)
CODE=Path(__file__).resolve().parent
OUT=ROOT/'V100/stpq/p8_system'/RUN
CACHE=ROOT/'.cache/stpq/p8_system'/RUN
P76=previous.OUT
PARENT='8a07a459fa81bd9c6f643e424b466f5d647bc0b7'
B3='b3_dual_stream_overlap'

def seal(name,obj):
    path=OUT/(name+'.json')
    if path.exists() or path.with_suffix('.sha256').exists():
        raise FileExistsError(path)
    dump(path,obj)
    path.with_suffix('.sha256').write_text(sha(path)+'\n')

def locked(name):
    path=OUT/(name+'.json')
    if sha(path)!=path.with_suffix('.sha256').read_text().strip():
        raise ValueError(path)
    return read(path)

def points(i):
    return [(c,r) for c in i['C'] for r in i['R'] if c*i['L']>=r]

def revision(*args):
    return subprocess.check_output(['git',*args],cwd=ROOT,text=True).strip()

def target_ok(hits,query_count,target):
    from fractions import Fraction
    return Fraction(int(hits),10*query_count)>=Fraction(str(target))

def risk(selection):
    """Shadow only, not part of budget logic."""
    d=selection['decision']
    return bool(selection['tier']==1 and d.get('s') and
                (max(p[1] for p in d['proxy'])>256 or
                 (d.get('eligible')==1 and any(v['n_replayed'] for v in selection['tiers'][0]['visits']))))
