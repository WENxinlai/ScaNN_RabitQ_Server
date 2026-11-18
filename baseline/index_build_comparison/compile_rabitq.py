"""Build our adapter against the existing archive without editing cuVS sources."""
import shlex
import subprocess
from .common import ROOT, CACHE, dump, digest, RUN


def main():
    build = ROOT/'cuvs_rabitq/cpp/build'
    env = ROOT/'.conda/envs/cuvs_bench_env'
    ninja = (build/'build.ninja').read_text()
    marker = 'build bench/ann/CMakeFiles/CUVS_IVF_RABITQ_ANN_BENCH.dir/src/cuvs/cuvs_ivf_rabitq.cu.o:'
    block = ninja.split(marker, 1)[1].split('\n\n', 1)[0]
    includes = shlex.split(next(s.split(' = ',1)[1] for s in block.splitlines() if s.startswith('  INCLUDES = ')))
    flags = ['-O3', '-std=c++20', '-arch=sm_70', '--expt-extended-lambda',
             '--expt-relaxed-constexpr', '-Xcompiler=-fopenmp',
             '-DRAFT_SYSTEM_LITTLE_ENDIAN=1', '-DCUDA_API_PER_THREAD_DEFAULT_STREAM',
             '-DCCCL_DISABLE_PDL', '-DTHRUST_IGNORE_ABI_NAMESPACE_ERROR',
             '-DTHRUST_DISABLE_ABI_NAMESPACE', '-DCUB_DISABLE_NAMESPACE_MAGIC',
             '-DCUB_IGNORE_NAMESPACE_MAGIC_ERROR']
    CACHE.mkdir(parents=True, exist_ok=True)
    src = ROOT/'baseline/index_build_comparison/rabitq_build.cu'
    exe = CACHE/'rabitq_build'
    command = [str(env/'bin/nvcc'), *flags, *includes, str(src), '-o', str(exe),
        str(build/'libivf_rabitq.a'), str(build/'_deps/rmm-build/librmm.a'),
        '-L'+str(env/'lib'), '-Xlinker=-rpath', '-Xlinker='+str(env/'lib'),
        '-lrapids_logger', '-lcusolver', '-lcublas', '-lcublasLt', '-lcurand',
        '-lcusparse', '-lcudart', '-ldl', '-lrt', '-lpthread']
    print(shlex.join(command), flush=True)
    subprocess.run(command, check=True)
    dump(RUN/'RABITQ_BUILD.json', dict(command=command, source_sha256=digest(src),
         archive_sha256=digest(build/'libivf_rabitq.a'), binary=str(exe), binary_sha256=digest(exe)))


if __name__ == '__main__':
    main()
