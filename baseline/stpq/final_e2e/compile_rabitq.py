import shlex,subprocess,hashlib
from .common import *
def main():
    build=ROOT/'cuvs_rabitq/cpp/build';env=ROOT/'.conda/envs/cuvs_bench_env'
    ninja=(build/'build.ninja').read_text();marker='build bench/ann/CMakeFiles/CUVS_IVF_RABITQ_ANN_BENCH.dir/src/cuvs/cuvs_ivf_rabitq.cu.o:'
    block=ninja.split(marker,1)[1].split('\n\n',1)[0]
    includes=shlex.split(next(s.split(' = ',1)[1] for s in block.splitlines() if s.startswith('  INCLUDES = ')))
    flags=['-O3','-std=c++20','-arch=sm_70','--expt-extended-lambda','--expt-relaxed-constexpr','-Xcompiler=-fopenmp,-fPIC','-shared','-DRAFT_SYSTEM_LITTLE_ENDIAN=1','-DCUDA_API_PER_THREAD_DEFAULT_STREAM','-DCCCL_DISABLE_PDL','-DTHRUST_IGNORE_ABI_NAMESPACE_ERROR','-DTHRUST_DISABLE_ABI_NAMESPACE','-DCUB_DISABLE_NAMESPACE_MAGIC','-DCUB_IGNORE_NAMESPACE_MAGIC_ERROR']
    CACHE.mkdir(parents=True,exist_ok=True);src=ROOT/'baseline/stpq/final_e2e/rabitq_bridge.cu';binary=CACHE/'librabitq_final.so'
    cmd=[str(env/'bin/nvcc'),*flags,*includes,str(src),'-o',str(binary),str(build/'libivf_rabitq.a'),str(build/'_deps/rmm-build/librmm.a'),'-L'+str(env/'lib'),'-Xlinker=-rpath','-Xlinker='+str(env/'lib'),'-lrapids_logger','-lcusolver','-lcublas','-lcublasLt','-lcurand','-lcusparse','-lcudart','-ldl','-lrt','-lpthread']
    print(shlex.join(cmd),flush=True);subprocess.run(cmd,check=True)
    digest=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    dump(OUT/'setup/RABITQ_BUILD.json',dict(command=cmd,source_sha=digest(src),archive_sha=digest(build/'libivf_rabitq.a'),binary_sha=digest(binary)))
if __name__=='__main__':main()
