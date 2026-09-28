"""Build pinned upstream GANNS CLI and resident-query shim in an ignored cache."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import shutil

ROOT = Path(__file__).resolve().parents[2]
COMMIT = '855e2cad3390acfd9c8308cb020ed5dbe69aec35'
CACHE = ROOT / '.cache/ganns'

def prepared_headers(src, out):
    """Prepare ownership adapters and bounded-sentinel search guard."""
    inc=out/'include'; inc.mkdir(exist_ok=True)
    for p in (src/'src').glob('*.h'): shutil.copyfile(p,inc/p.name)
    def edit(name, old, new):
        p=inc/name; s=p.read_text()
        if s.count(old)!=1: raise RuntimeError(f'Patch anchor changed: {name}: {old}')
        p.write_text(s.replace(old,new))
    edit('data.h','Data(string path){','Data(float* device, int n, int d) : v_(device), n_(n), d_(d) {}\n    Data(string path){')
    edit('nsw.h','cudaMallocHost(&graph_, sizeof(int) * (n_ << s_bits_));','graph_ = nullptr; // LocalGraphMerge returns a device graph')
    # Release the small pinned CPU local graph after its last use (upstream leaks it).
    edit('nsw.h','\n    }\n\n    void update(int v, int u, float d)', '\n        cudaFreeHost(h_local_nbr);\n    }\n\n    void update(int v, int u, float d)')
    # Empty adjacency slots use the sentinel node id n.  The upstream SearchK
    # assumes a fully populated graph; guard the expanded higher-degree NSW
    # path before dereferencing a sentinel neighbor.
    p=inc/'kernels.h'; s=p.read_text()
    old_search='''        if (lane_id == 0) {
            s_f[f_f] = 0;
        }

        nbr_id = s_nbr[f_f].nbr;
        int* nbr_nbr = g + (nbr_id << s_bits);'''
    new_search='''        // Bound the frontier index before either shared-memory access.
        if (f_f < 0 || f_f >= M + (1 << s_bits)) { g_f = 0; break; }
        if (lane_id == 0) {
            s_f[f_f] = 0;
        }

        nbr_id = s_nbr[f_f].nbr;
        if (nbr_id >= n_d) { g_f = 0; break; }
        int* nbr_nbr = g + (nbr_id << s_bits);'''
    if s.count(old_search) != 1:
        raise RuntimeError('SearchK sentinel anchor changed')
    p.write_text(s.replace(old_search, new_search))
    p=inc/'nsw_op.h'; s=p.read_text(); build,search=s.split('\tstatic void Search(',1)
    pairs=[('d_d = copy_to_device<float>(h_d, n_d * d);','d_d = h_d; // already on GPU before build timer'),
           ('cudaMemcpy(h_g, d_g, (n_d << s_bits) * sizeof(int), cudaMemcpyDeviceToHost);','h_g = d_g; // retain completed GPU graph'),
           ('cudaFree(d_g);','// graph ownership transferred to resident index'),
           ('cudaFree(d_d);','// base ownership remains with resident index')]
    for old,new in pairs:
        if build.count(old)!=1: raise RuntimeError('Build patch anchor changed: '+old)
        build=build.replace(old,new)
    build=build.replace('cudaDeviceSynchronize();','check(cudaGetLastError()); check(cudaDeviceSynchronize());')
    p.write_text(build+'\tstatic void Search('+search)
    return inc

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
    inc=prepared_headers(src,out)
    cuda = Path(os.environ.get('CUDA_HOME', ROOT / '.conda/envs/TCR'))
    common = [str(cuda/'bin/nvcc'), '-std=c++17', '-O3', '-arch=sm_70',
              '-DUSE_DIST_L2_', f'-DPLACE_HOLDER_DIM={dim}', '-I'+str(src/'src')]
    shim = Path(__file__).with_name('resident.cu')
    commands = [common+[str(src/'src/main.cu'), '-o',str(out/'GANNS')],
                common[:-1]+['-I'+str(inc),'-I'+str(src/'src'),'--shared','-Xcompiler','-fPIC',str(shim),'-o',str(out/'resident.so')]]
    for cmd in commands:
        subprocess.run(cmd, check=True)
    metadata = dict(commit=actual, dim=dim, metric='L2 on FP32 normalized vectors',
                    arch='sm_70', optimization='-O3 (no -G, no fast-math)', commands=commands,
                    shim_sha256=hashlib.sha256(shim.read_bytes()).hexdigest(),
                    header_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in inc.glob('*.h')},
                    nvcc=subprocess.check_output([str(cuda/'bin/nvcc'),'--version'],text=True))
    (out/'BUILD.json').write_text(json.dumps(metadata,indent=2)+'\n')
    print(out, flush=True)

if __name__ == '__main__':
    p=argparse.ArgumentParser(); p.add_argument('--dims',type=int,nargs='+',default=[128,200,512])
    args=p.parse_args()
    for dim in args.dims:
        if dim not in (128,200,512): raise ValueError('Only project dimensions supported')
        build(dim)
