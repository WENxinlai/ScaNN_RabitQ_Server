"""Compile isolated adapter against existing cuVS archive; no CUDA execution."""
import shlex
import subprocess
from .common import ROOT, RUN, CACHE, dump, digest


def main():
    build=ROOT/'cuvs_rabitq/cpp/build'; env=ROOT/'.conda/envs/cuvs_bench_env'
    ninja=(build/'build.ninja').read_text()
    marker='build bench/ann/CMakeFiles/CUVS_IVF_RABITQ_ANN_BENCH.dir/src/cuvs/cuvs_ivf_rabitq.cu.o:'
    block=ninja.split(marker,1)[1].split('\n\n',1)[0]
    includes=shlex.split(next(s.split(' = ',1)[1] for s in block.splitlines() if s.startswith('  INCLUDES = ')))
    flags=['-O3','-std=c++20','-arch=sm_70','--expt-extended-lambda','--expt-relaxed-constexpr',
           '-Xcompiler=-fopenmp','-DRAFT_SYSTEM_LITTLE_ENDIAN=1','-DCUDA_API_PER_THREAD_DEFAULT_STREAM',
           '-DCCCL_DISABLE_PDL','-DTHRUST_IGNORE_ABI_NAMESPACE_ERROR','-DTHRUST_DISABLE_ABI_NAMESPACE',
           '-DCUB_DISABLE_NAMESPACE_MAGIC','-DCUB_IGNORE_NAMESPACE_MAGIC_ERROR']
    src=ROOT/'baseline/rabitq_comparison/cuvs_worker.cu'; exe=CACHE/'cuvs_worker'
    CACHE.mkdir(parents=True,exist_ok=True)
    command=[str(env/'bin/nvcc'),*flags,*includes,
        '-I'+str(ROOT/'cuvs_rabitq/cpp/src/neighbors/ivf_rabitq/gpu_index'),str(src),'-o',str(exe),
        str(build/'libivf_rabitq.a'),str(build/'_deps/rmm-build/librmm.a'),
        '-L'+str(env/'lib'),'-Xlinker=-rpath','-Xlinker='+str(env/'lib'),
        '-lrapids_logger','-lcusolver','-lcublas','-lcublasLt','-lcurand','-lcusparse','-lcudart','-ldl','-lrt','-lpthread']
    subprocess.run(command,check=True)
    dump(RUN/'COMPILE.json',dict(command=command,source_sha256=digest(src),binary=str(exe),
        binary_sha256=digest(exe),archive_sha256=digest(build/'libivf_rabitq.a')))


if __name__=='__main__': main()
