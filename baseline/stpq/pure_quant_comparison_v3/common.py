from pathlib import Path
import json
import numpy as np
from baseline.stpq.pure_quant_comparison.common import (
    ROOT, FIXED_CACHE, FIXED_OUT, input_dir, inputs, partition, configure,
    clean, dump, csv_write, file_sha, array_sha, tensor_inventory,
    CACHE as PAIR_CACHE, OUT as OLD_OUT)

HERE=Path(__file__).resolve().parent
OUT=ROOT/'V100/stpq/pure_quant_comparison_v3'
DATASETS=['LAION','COHERE','GIST']
METHODS=['ours','rabitq_individual','pq','fp16']
NAMES=dict(ours='Ours (STPQ v3)',rabitq_individual='cuVS RaBitQ (individual)',pq='Residual PQ',fp16='Full FP16')
COLORS=['#0072B2','#D55E00','#009E73','#CC79A7']
DIMS={'LAION':[128,128,256],'COHERE':[192,192,384],'GIST':[160,448,352]}
BITS={'LAION':[10,8,7],'COHERE':[16,8,4],'GIST':[16,8,4]}
RESIDENT={'LAION':540002500,'COHERE':800519300,'GIST':979372804}
CAP={'LAION':518.810546875,'COHERE':771.10986328125,'GIST':956.9364166259766}
EXPECTED_RMSE={'LAION':8.263488570218538e-5,'COHERE':2.963262378716363e-5,'GIST':1.586540907408808e-5}
LOCK_PATH=ROOT/'V100/stpq/p2a_validation/allocator/SELECTION_LOCK.json'

def constants():
    return {int(k):v for k,v in json.loads(LOCK_PATH.read_text())['constants'].items()}

def protected():
    paths=[ROOT/p for p in ['scann_indexing.py','gemini_quantize.py','integration_copy.py']]
    for folder in ['baseline/stpq/pure_quant_comparison','baseline/stpq/tri_tier_v3',
                   'baseline/stpq/decoupled_sc_v3','baseline/stpq/equal_bit_offline',
                   'baseline/stpq/equal_bit_p06','baseline/stpq/equal_bit_p06b',
                   'baseline/stpq/p2a_validation','baseline/stpq/fixed_cuvs_partition',
                   'V100/stpq/pure_quant_comparison','V100/stpq/p1a_tri_tier_gpu',
                   'V100/stpq/p1b_laion_sc_gpu','V100/stpq/p2a_validation',
                   'cuvs_rabitq/cpp/src/neighbors/ivf_rabitq']:
        paths += [p for p in (ROOT/folder).rglob('*') if p.is_file() and '__pycache__' not in p.parts]
    paths += [FIXED_CACHE/'libfixed.so']
    return {str(p.relative_to(ROOT)):file_sha(p) for p in sorted(set(paths))}

def own_sources():
    return {str(p.relative_to(ROOT)):file_sha(p) for p in sorted(HERE.glob('*.py')) if p.name not in ['report.py','audit.py']}
