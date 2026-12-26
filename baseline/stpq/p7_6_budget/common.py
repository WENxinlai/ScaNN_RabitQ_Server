from baseline.stpq.p7_auto_split.common import *
import ast,math,shutil
from collections import defaultdict
from baseline.stpq.p7_auto_split import common as p7
RUN=os.environ.get('P76_RUN','run_20261226_01')
OUT=ROOT/'V100/stpq/p7_6_budget'/RUN
CACHE=ROOT/'.cache/stpq/p7_6_budget'/RUN
CODE=Path(__file__).resolve().parent
EPS=[0,.01,.02,.05,.1]
ETAS=[.90,.95,.98,.99]
LIMITS=[.00025,.001,.003]
def group(d):return d.split('_')[0]
def seal(name,x):
    f=OUT/(name+'.json')
    assert not f.exists(),f
    dump(f,x);f.with_suffix('.sha256').write_text(sha(f)+'\n')
def lock75(name='EXPERIMENT_LOCK'):
    f=OUT/(name+'.json')
    assert sha(f)==f.with_suffix('.sha256').read_text().strip(),f
    return read(f)
from baseline.stpq.p7_5_auto_split import common as prev
def freeze():
    src=prev.lock75()
    assert subprocess.check_output(['git','branch','--show-current'],text=True).strip()=='main'
    assert subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()=='c670b825d0db7c5c23c620b5739a4205c39031d2'
    folds=prev.lock75('FOLDS')['folds']
    for d,i in src['inputs'].items():
        assert prev.lock75(d+'/INPUT')==i
        seal(d+'/INPUT',i)
        p=folds[group(d)]
        assert p['main']=='B' and d not in p['train']
        seal(d+'/PARAMS',{k:p['B'][k] for k in ('eta','limit','epsilon')})
    seal('PARAMETERS',prev.lock75('PARAMETERS'))
    count=sum(sum(tc*x['L']>=r for tc in x['C'] for r in x['R']) for x in src['inputs'].values())
    assert count==267
    seal('EXPERIMENT_LOCK',dict(start=time.time(),approved=True,git='c670b825d0db7c5c23c620b5739a4205c39031d2',protocol=sha(OUT/'PROTOCOL.md'),
        inputs=src['inputs'],formal=src['formal'],shapes=src['shapes'],params=sha(OUT/'PARAMETERS.json'),folds=folds,budget=[100,120],
        reference=prev.lock75('SELECTOR_LOCK')['reference'],prev=sha(prev.OUT/'AUDIT.json'),p7_model=sha(p7.CODE/'model.py'),p7_encoder=src['p7_encoder'],
        max_points=dict(grid=2839,diagnostic=409,new=count,paired=90,fresh=4005),builds=105,
        original_diff='1415e3ba5d70aa119cce7da1916f169c78f9ea630e3fb65fdf3678e9cbe3793a'))
if __name__=='__main__':freeze()
