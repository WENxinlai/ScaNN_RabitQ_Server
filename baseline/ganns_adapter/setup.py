"""Build pinned upstream GANNS CLI and resident-query shim in an ignored cache."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[2]
COMMIT = '855e2cad3390acfd9c8308cb020ed5dbe69aec35'
CACHE = ROOT / '.cache/ganns'

def build(dim):
    src = CACHE / 'source'
    if not src.exists():
        subprocess.run(['git', 'clone', 'https://github.com/yuyuanhang/GANNS.git', str(src)], check=True)
        subprocess.run(['git', '-C', str(src), 'checkout', '--detach', COMMIT], check=True)
    actual = subprocess.check_output(['git', '-C', str(src), 'rev-parse', 'HEAD'], text=True).strip()
    if actual != COMMIT or subprocess.check_output(['git','-C',str(src),'status','--porcelain']):
        raise RuntimeError('Expected clean pinned upstream source')
    out = CACHE / f'build_{dim}'
    out.mkdir(parents=True, exist_ok=True)
    cuda = Path(os.environ.get('CUDA_HOME', ROOT / '.conda/envs/TCR'))
    common = [str(cuda/'bin/nvcc'), '-std=c++17', '-O3', '-arch=sm_70',
              '-DUSE_DIST_L2_', f'-DPLACE_HOLDER_DIM={dim}', '-I'+str(src/'src')]
    shim = Path(__file__).with_name('resident.cu')
    commands = [common+[str(src/'src/main.cu'), '-o',str(out/'GANNS')],
                common+['--shared','-Xcompiler','-fPIC',str(shim),'-o',str(out/'resident.so')]]
    for cmd in commands:
        subprocess.run(cmd, check=True)
    metadata = dict(commit=actual, dim=dim, metric='L2 on FP32 normalized vectors',
                    arch='sm_70', optimization='-O3 (no -G, no fast-math)', commands=commands,
                    shim_sha256=hashlib.sha256(shim.read_bytes()).hexdigest(),
                    nvcc=subprocess.check_output([str(cuda/'bin/nvcc'),'--version'],text=True))
    (out/'BUILD.json').write_text(json.dumps(metadata,indent=2)+'\n')
    print(out, flush=True)

if __name__ == '__main__':
    p=argparse.ArgumentParser(); p.add_argument('--dims',type=int,nargs='+',default=[128,200,512])
    args=p.parse_args()
    for dim in args.dims:
        if dim not in (128,200,512): raise ValueError('Only project dimensions supported')
        build(dim)
