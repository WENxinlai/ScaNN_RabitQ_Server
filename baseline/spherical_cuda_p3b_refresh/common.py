import os
from pathlib import Path
from baseline.stpq.fixed_cuvs_partition.common import dump,csv_write,file_sha,array_sha
ROOT=Path('/home/lwx');HERE=ROOT/'baseline/spherical_cuda_p3b_refresh'
OUT=ROOT/'V100/spherical_cuda_p3b_refresh';CACHE=ROOT/'.cache/spherical_cuda_p3b_refresh'
P3B=ROOT/'V100/spherical_cuda_p3b';PARTITIONS=ROOT/'.cache/spherical_cuda_p3b/partitions'
OLD_QUALITY=ROOT/'V100/partition_opt/e2e'
OLD_TIME=ROOT/'V100/e2e_final/presentation'
GPU='GPU-022330b5-aa0d-d332-e9b9-37000c182b19'
DATASETS=['LAION','GIST'];FRACS=[1.,.5];TOP_CS=[32,48,64,96]

def protected():
    from baseline.spherical_cuda_p3b.common import protected as previous
    result=previous()
    for folder in ['baseline/spherical_cuda_p3b','V100/spherical_cuda_p3b','draw/draw_partition_quality_presentation.py','V100/e2e_final/presentation']:
        root=ROOT/folder
        for p in ([root] if root.is_file() else root.rglob('*')):
            if p.is_file() and '__pycache__' not in p.parts:result[str(p.relative_to(ROOT))]=file_sha(p)
    return result

def sources():
    out={str(p.relative_to(ROOT)):file_sha(p) for p in HERE.iterdir() if p.is_file() and p.suffix in ['.py','.sh','.md']}
    for name in ['baseline/partition_opt/bench_partition.py','baseline/stpq/baselines_cuda.py','baseline/stpq/cuda_v2.py','baseline/stpq/full_fp16_tiled.cu','baseline/stpq/decoupled_v2_bindings.cpp']:
        out[name]=file_sha(ROOT/name)
    return out
