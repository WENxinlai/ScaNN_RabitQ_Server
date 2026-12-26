from baseline.stpq.p7_auto_split.common import *
import ast,math,shutil
from collections import defaultdict
from baseline.stpq.p7_auto_split import common as p7
RUN=os.environ.get('P75_RUN','run_20261226_01')
OUT=ROOT/'V100/stpq/p7_5_auto_split'/RUN
CACHE=ROOT/'.cache/stpq/p7_5_auto_split'/RUN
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
def freeze():
    src=p7.locked()
    for d,i in src['inputs'].items():
        seal(d+'/INPUT',i)
    seal('PARAMETERS',p7.locked('DEVICE_MODEL'))
    seal('EXPERIMENT_LOCK',dict(start=time.time(),approved=True,git=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),protocol=sha(OUT/'PROTOCOL.md'),inputs=src['inputs'],formal=src['formal'],shapes={d:shapes(x['meta']['d']) for d,x in src['inputs'].items()},params=sha(OUT/'PARAMETERS.json'),folds={d:group(d) for d in DATASETS},budget=[100,120],eta=ETAS,limit=LIMITS,eps=EPS,reference=p7.locked('SELECTOR_LOCK')['reference'],p7=sha(p7.OUT/'AUDIT.json'),p7_model=sha(p7.CODE/'model.py'),p7_encoder=src['binary'],max_points=[2571,1068,534,240,4005,1335],builds=105))
if __name__=='__main__':freeze()
