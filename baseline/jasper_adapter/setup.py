"""Reproduce the pinned Jasper sm70 FFI build using existing CUDA 12.9 libraries."""
from pathlib import Path
import os
import shutil
import subprocess

ROOT=Path(__file__).resolve().parents[2]
CACHE=ROOT/'.cache/jasper_20261030'
SOURCE=CACHE/'source'
BUILD=Path('/tmp/lwx_jasper_cuda129_20261030')
PYTHON=ROOT/'.conda/envs/TCR/bin/python'
CUDA=ROOT/'.conda/envs/cuvs_env'
PINNED={
    'source':('https://github.com/saltsystemslab/Jasper.git','a0173f41a0240ff52800b42320fa0132603f9e08'),
    'gallatin':('https://github.com/saltsystemslab/gallatin.git','84d76490774559e3e5f90a02cc876d64254ae861'),
    'warpSpeed':('https://github.com/saltsystemslab/warpSpeed.git','629f4fdc68191926b4abd4e9cb61a3bb37007e52'),
    'argparse':('https://github.com/p-ranav/argparse.git','7d093f8e1201db2dded2eee94de77665698ee9dc'),
}


def run(cmd,**kw):
    print(' '.join(map(str,cmd)),flush=True)
    subprocess.run(list(map(str,cmd)),check=True,**kw)


def main():
    CACHE.mkdir(parents=True,exist_ok=True)
    for name,(url,commit) in PINNED.items():
        dest=CACHE/name
        if not dest.exists():
            run(['git','clone',url,dest]);run(['git','checkout',commit],cwd=dest)
        actual=subprocess.check_output(['git','rev-parse','HEAD'],cwd=dest,text=True).strip()
        if actual!=commit:raise RuntimeError(f'Unexpected version: {dest}: {actual}')
    patch=ROOT/'baseline/jasper_adapter/v100_build.patch'
    if subprocess.run(['git','apply','--reverse','--check',str(patch)],cwd=SOURCE,capture_output=True).returncode:
        run(['git','apply','--check',patch],cwd=SOURCE);run(['git','apply',patch],cwd=SOURCE)
    run([PYTHON,'-m','pip','install','--no-deps','--target',CACHE/'python_deps','apache-tvm-ffi==0.1.15.post2'])
    math=CUDA/'lib/python3.10/site-packages/nvidia'
    env=os.environ.copy();env['PATH']=str(PYTHON.parent)+':'+env['PATH'];env['PYTHONPATH']=str(CACHE/'python_deps')
    flags=' '.join('-I'+str(math/m/'include') for m in ['cublas','curand','cusolver','cusparse'])
    cmd=['cmake','-S',SOURCE,'-B',BUILD,'-DCMAKE_BUILD_TYPE=Release',f'-DCMAKE_CUDA_COMPILER={CUDA}/bin/nvcc',
         f'-DCUDAToolkit_ROOT={CUDA}','-DCMAKE_CUDA_ARCHITECTURES=70','-DJASPER_BUILD_CMD=OFF','-DJASPER_BUILD_FFI=ON',
         f'-DPython_EXECUTABLE={PYTHON}',f'-DCMAKE_CUDA_FLAGS={flags}']
    for name in ['gallatin','warpSpeed','argparse']:cmd.append(f'-DCPM_{name}_SOURCE={CACHE/name}')
    for name,sub in [('Thrust','thrust'),('CUB','cub'),('libcudacxx','libcudacxx')]:
        cmd.append(f'-D{name}_DIR={CUDA}/targets/x86_64-linux/lib/cmake/{sub}')
    for lib,package,soname in [('cublas','cublas','libcublas.so.12'),('cublasLt','cublas','libcublasLt.so.12'),
                              ('curand','curand','libcurand.so.10'),('cusolver','cusolver','libcusolver.so.11'),
                              ('cusparse','cusparse','libcusparse.so.12')]:
        cmd.append(f'-DCUDA_{lib}_LIBRARY={math/package/"lib"/soname}')
    run(cmd,env=env);run(['cmake','--build',BUILD,'--target','jasper_ffi','-j2'],env=env)
    dest=SOURCE/'python/jasper/lib';dest.mkdir(parents=True,exist_ok=True)
    shutil.copy2(BUILD/'libjasper_ffi.so',dest/'libjasper_ffi.so')


if __name__=='__main__':main()
