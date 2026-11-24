"""Build a small interop library against the already installed cuVS archive."""
import shlex
import subprocess
from baseline.rabitq_comparison.common import ROOT,dump,digest
RUN=ROOT/'V100/rabitq_comparison/20261124_encoder_transfer_v1'
CACHE=ROOT/'.cache/rabitq_comparison/encoder_transfer'

def main():
    env=ROOT/'.conda/envs/cuvs_bench_env';build=ROOT/'cuvs_rabitq/cpp/build'
    block=(build/'build.ninja').read_text().split('build bench/ann/CMakeFiles/CUVS_IVF_RABITQ_ANN_BENCH.dir/src/cuvs/cuvs_ivf_rabitq.cu.o:',1)[1].split('\n\n',1)[0]
    includes=shlex.split(next(s.split(' = ',1)[1] for s in block.splitlines() if s.startswith('  INCLUDES = ')))
    flags=['-O3','-std=c++20','-arch=sm_70','--shared','-Xcompiler=-fPIC','--expt-extended-lambda',
           '--expt-relaxed-constexpr','-Xcompiler=-fopenmp','-DRAFT_SYSTEM_LITTLE_ENDIAN=1',
           '-DCUDA_API_PER_THREAD_DEFAULT_STREAM','-DCCCL_DISABLE_PDL','-DTHRUST_IGNORE_ABI_NAMESPACE_ERROR',
           '-DTHRUST_DISABLE_ABI_NAMESPACE','-DCUB_DISABLE_NAMESPACE_MAGIC','-DCUB_IGNORE_NAMESPACE_MAGIC_ERROR']
    src=ROOT/'baseline/rabitq_encoder_transfer/bridge.cu';lib=CACHE/'bridge.so';CACHE.mkdir(parents=True,exist_ok=True)
    cmd=[str(env/'bin/nvcc'),*flags,*includes,'-I'+str(ROOT/'cuvs_rabitq/cpp/src/neighbors/ivf_rabitq/gpu_index'),
         str(src),'-o',str(lib),str(build/'libivf_rabitq.a'),str(build/'_deps/rmm-build/librmm.a'),
         '-L'+str(env/'lib'),'-Xlinker=-rpath','-Xlinker='+str(env/'lib'),
         '-lrapids_logger','-lcusolver','-lcublas','-lcublasLt','-lcurand','-lcusparse','-lcudart','-ldl','-lrt','-lpthread']
    subprocess.run(cmd,check=True)
    dump(RUN/'COMPILE.json',dict(command=cmd,source_sha256=digest(src),binary=str(lib),
         binary_sha256=digest(lib),archive_sha256=digest(build/'libivf_rabitq.a')))
if __name__=='__main__':main()
