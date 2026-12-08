from baseline.stpq.fixed_cuvs_partition.common import (ROOT, CONFIG, CACHE as FIXED_CACHE,
    OUT as FIXED_OUT, input_dir, dump, csv_write, file_sha, array_sha, configure, clean, tensor_inventory)
from pathlib import Path
import json
import numpy as np
OUT=ROOT/'V100/stpq/pure_quant_comparison'
CACHE=ROOT/'.cache/stpq/pure_quant_comparison'
HERE=Path(__file__).resolve().parent
METHODS=['ours','rabitq_individual','rabitq_fast','pq','fp16']
NAMES=dict(ours='Ours (STPQ)',rabitq_individual='cuVS RaBitQ (individual)',
           rabitq_fast='cuVS RaBitQ (fast)',pq='Residual PQ',fp16='Full FP16')
COLORS=['#0072B2','#D55E00','#56B4E9','#009E73','#E69F00']

def partition(ds):
    p=np.load(FIXED_CACHE/ds/'partition.npz')
    ref=json.loads((FIXED_OUT/'partition'/ds/'RESULT.json').read_text())
    for k in ['centers','labels']:assert array_sha(p[k])==ref[k+'_sha'],(ds,k)
    return p['centers'],p['labels'],{k:ref[k] for k in ['centers_sha','labels_sha']}

def inputs(ds):
    p=input_dir(ds)
    arrays=[np.load(p/(k+'.npy'),mmap_mode='r') for k in ['base','query','gt']]
    ref=json.loads((FIXED_OUT/'partition'/ds/'RESULT.json').read_text())['input_manifest']
    for key,a in zip(['base','query','gt'],arrays):
        if key+'_sha256' in ref:assert array_sha(a)==ref[key+'_sha256'],key
    return arrays
