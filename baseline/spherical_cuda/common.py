import json
import os
from pathlib import Path
from baseline.stpq.fixed_cuvs_partition.common import dump,csv_write,file_sha,array_sha

ROOT=Path('/home/lwx');HERE=ROOT/'baseline/spherical_cuda'
OUT=ROOT/'V100/spherical_cuda_p3a';CACHE=ROOT/'.cache/spherical_cuda_p3a'
GPU='GPU-952b1de7-77f8-dae7-f999-e528d88879b8'
VARIANTS=['pytorch_fp32','v1_cublas_fp16_async','v2_wmma_fused_argmax','v3_full_cuda']
NAMES=dict(pytorch_fp32='PyTorch FP32',fp32_async='FP32 asynchronous control',
    v1_cublas_fp16_async='FP16 cuBLAS + asynchronous training',
    v2_wmma_fused_argmax='WMMA + fused argmax',v3_full_cuda='Ours CUDA (fused assignment + CUDA update)')
TC=dict(LAION=32,COHERE=96,GIST=64)

def configure():
    import torch
    os.sched_setaffinity(0,set(range(16,24)));torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction=False
    torch.manual_seed(100)

def jobs():
    for ds in ['LAION','COHERE','GIST']:
        for frac in [1.,.5]:
            variants=VARIANTS[:1]+(['fp32_async'] if frac==1 else [])+VARIANTS[1:]
            for variant in variants:yield f'{ds}_f{frac:g}_{variant}',ds,frac,variant

def sources():
    return {str(p.relative_to(ROOT)):file_sha(p) for p in HERE.iterdir() if p.suffix in ['.py','.cu','.sh','.md']}

def protected():
    from baseline.e2e_dedup_v3.common import protected as previous
    result=previous()
    for folder in ['baseline/partition_opt','baseline/partition_ablation','baseline/e2e_dedup_v3','V100/e2e_dedup_v3','V100/partition_opt','V100/e2e_final/stage2_local/partition','V100/e2e_final/stage2_text/partition']:
        for p in (ROOT/folder).rglob('*'):
            if p.is_file() and '__pycache__' not in p.parts:result[str(p.relative_to(ROOT))]=file_sha(p)
    return result
