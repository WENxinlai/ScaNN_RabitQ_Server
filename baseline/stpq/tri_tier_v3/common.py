from pathlib import Path
from baseline.stpq.equal_bit_p06b import common as p06b
from baseline.stpq.equal_bit_p06 import common as p06
from baseline.stpq.fixed_cuvs_partition.common import TCS,tensor_inventory,recall
ROOT=p06.ROOT;PYTHON=p06.PYTHON
HERE=ROOT/'baseline/stpq/tri_tier_v3';OUT=ROOT/'V100/stpq/p1a_tri_tier_gpu';CACHE=ROOT/'.cache/stpq/p1a_tri_tier_gpu'
DATASETS=['COHERE','GIST'];CONFIG={'COHERE':(192,192,384,96,128,32),'GIST':(160,448,352,64,64,16)}
NAMES={'v3':'Ours v3 (Equal-storage STPQ)','ours':'STPQ v2 (Frozen)','fp16':'Cluster-Centric Full FP16','rabitq_individual':'cuVS IVF-RaBitQ (individual)'}
dump,file_sha,array_sha,configure,archived,write_csv=p06.dump,p06.file_sha,p06.array_sha,p06.configure,p06.archived,p06.write_csv
def sources():return {str(p.relative_to(ROOT)):file_sha(p) for p in sorted(HERE.glob('*')) if p.suffix in ('.py','.cu','.cpp','.md')}
def protected():
    result=p06b.protected()
    for directory in (p06b.HERE,p06b.OUT,ROOT/'baseline/query_kernels'):
        for p in directory.rglob('*'):
            if p.is_file() and '__pycache__' not in p.parts:result[str(p.relative_to(ROOT))]=file_sha(p)
    return result
