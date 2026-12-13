import json
import os
from pathlib import Path
from baseline.spherical_cuda.common import configure,TC
from baseline.stpq.fixed_cuvs_partition.common import dump,csv_write,file_sha,array_sha

ROOT=Path('/home/lwx');HERE=ROOT/'baseline/spherical_cuda_p3b'
OUT=ROOT/'V100/spherical_cuda_p3b';CACHE=ROOT/'.cache/spherical_cuda_p3b'
OLD=ROOT/'V100/spherical_cuda_p3a'
GPU='GPU-952b1de7-77f8-dae7-f999-e528d88879b8'
VARIANTS=['b0_cublas_fp16_async','b1_cublas_cuda_update','b2_vec_argmax_buf','b3_dual_stream_overlap']
NAMES=dict(zip(VARIANTS,['FP16 cuBLAS + PyTorch update','FP16 cuBLAS + CUDA update','Reusable scores + vectorized argmax','Ours P3-B (dual stream)']))

def jobs():
    for ds in ['LAION','COHERE','GIST']:
        for frac in [1.,.5]:
            for v in VARIANTS:yield f'{ds}_f{frac:g}_{v}',ds,frac,v

def batch_size():return json.loads((OUT/'BATCH_LOCK.json').read_text())['batch_size']

def sources():
    return {str(p.relative_to(ROOT)):file_sha(p) for p in HERE.iterdir() if p.suffix in ['.py','.cu','.sh','.md']}

def protected():
    from baseline.spherical_cuda.common import protected as previous
    result=previous()
    for folder in ['baseline/spherical_cuda','V100/spherical_cuda_p3a']:
        for p in (ROOT/folder).rglob('*'):
            if p.is_file() and '__pycache__' not in p.parts:result[str(p.relative_to(ROOT))]=file_sha(p)
    return result
