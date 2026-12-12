from pathlib import Path
from baseline.stpq.decoupled_sc_v3 import common as prior
ROOT=Path('/home/lwx');HERE=ROOT/'baseline/stpq/p2a_validation';OUT=ROOT/'V100/stpq/p2a_validation';CACHE=ROOT/'.cache/stpq/p2a_validation'
PYTHON=ROOT/'.conda/envs/TCR/bin/python'
DATASETS=('LAION','COHERE','GIST');BUDGET={'LAION':(32,256,32),'COHERE':(96,128,32),'GIST':(64,64,16)}
NAMES={'v3':'Ours v3 (Equal-storage STPQ)','rabitq_individual':'cuVS IVF-RaBitQ (individual)','fp16':'Cluster-Centric Full FP16'}
dump,file_sha,array_sha,configure,write_csv=prior.dump,prior.file_sha,prior.array_sha,prior.configure,prior.write_csv

def sources():return {str(p.relative_to(ROOT)):file_sha(p) for p in HERE.iterdir() if p.suffix in ('.py','.md')}
def protected():
    result=prior.protected()
    for folder in (prior.HERE,prior.OUT):
        for p in folder.rglob('*'):
            if p.is_file() and '__pycache__' not in p.parts:result[str(p.relative_to(ROOT))]=file_sha(p)
    return result
