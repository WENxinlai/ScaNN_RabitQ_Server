"""Pinned BANG-InMemory / DiskANN setup; third-party files remain in ignored cache."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / '.cache/bang'
BANG_REV = 'c0ac04c4596a4a189c96173b881596ad00193cbe'
DISKANN_REV = 'bc39cd06c0a1d668aaae9b97199d724438d617bf'
NVCC = ROOT / '.conda/envs/TCR/bin/nvcc'
MKL = ROOT / '.conda/envs/cuvs_bench_env'

def run(args, **kwargs):
    subprocess.run([str(x) for x in args], check=True, **kwargs)

def source(name, url, rev):
    dst = CACHE / name
    if not dst.exists():
        run(['git', 'clone', url, dst])
        run(['git', '-C', dst, 'checkout', '--detach', rev])
    actual = subprocess.check_output(['git', '-C', str(dst), 'rev-parse', 'HEAD'], text=True).strip()
    if actual != rev:
        raise RuntimeError(f'{dst}: unexpected revision {actual}')
    if subprocess.check_output(['git', '-C', str(dst), 'status', '--porcelain'], text=True):
        raise RuntimeError(f'{dst}: source checkout must be clean')
    return dst

def diskann():
    src = source('diskann', 'https://github.com/microsoft/DiskANN.git', DISKANN_REV)
    dst = CACHE / 'diskann_generated'
    shutil.copytree(src, dst, dirs_exist_ok=True, ignore=shutil.ignore_patterns('.git', 'build'))
    cmake = dst / 'CMakeLists.txt'
    text = cmake.read_text().replace('set(INTEL_ROOT /opt/intel/compilers_and_libraries/linux)',
                                    f'set(INTEL_ROOT {MKL})')
    text = text.replace('set(MKL_ROOT ${INTEL_ROOT}/mkl)', 'set(MKL_ROOT ${INTEL_ROOT})')
    text = text.replace('${INTEL_ROOT}/lib/intel64 ${MKL_ROOT}/lib/intel64', '${MKL_ROOT}/lib')
    cmake.write_text(text)
    build = CACHE / 'diskann_build'
    run(['cmake', '-S', dst, '-B', build, '-DCMAKE_BUILD_TYPE=Release',
         '-DCMAKE_POLICY_VERSION_MINIMUM=3.5', '-DCMAKE_CXX_FLAGS=-include cstdint'])
    run(['cmake', '--build', build, '--target', 'build_disk_index', '-j4'])
    return build / 'tests/build_disk_index'

def bang(dim, count, chunks, medoid, length, dtype='float'):
    if dim <= 0 or count <= 64 or not 0 <= medoid < count or not 1 <= chunks <= dim:
        raise ValueError('Invalid dimensions/count/chunks/medoid')
    # The stock merge and rerank launch at most 2*L and L+120 threads.
    if not 10 <= length <= 512 or dtype not in ('float', 'uint8_t'):
        raise ValueError('Unsupported queue length or type')
    src = source('source', 'https://github.com/karthik86248/BANG-Billion-Scale-ANN.git', BANG_REV)
    dst = CACHE / f'build/d{dim}_n{count}_c{chunks}_m{medoid}_l{length}_{dtype}'
    dst.mkdir(parents=True, exist_ok=True)
    original = src / 'BANG_Inmemory'
    shutil.copytree(original / 'utils', dst / 'utils', dirs_exist_ok=True)
    h = (original / 'parANN.h').read_text()
    start, end = h.index('#define NYTIMES'), h.index('__global__ void populate_pqDist_par')
    h = h[:start] + (f'typedef {dtype} datatype_t;\n#define D {dim}\n#define N {count}\n'
        f'#define L {length}\n#define CHUNKS {chunks}\n#define MEDOID {medoid}\n'
        f'#define INDEX_ENTRY_LEN {dim*(4 if dtype=="float" else 1)+260}\n'
        '#define NUMTHREADS_COMPUTEPARENT 1\n\n') + h[end:]
    (dst / 'parANN.h').write_text(h)
    cu = (original / 'parANN.cu').read_text()
    # Upstream has declarations but no definitions for the optional BFS warmup.
    # Reject this optional mode rather than silently providing a no-op implementation.
    start = cu.index('\t// Cache Warm-up\n\tif (bCacheWarmUp)')
    end = cu.index('\n\t// Cache Warm-up', start + 10)
    cu = cu[:start] + '\tif (bCacheWarmUp) { fprintf(stderr, "Optional BFS warmup unsupported\\n"); exit(2); }\n' + cu[end:]
    # Diagnostic result export only, after the existing GPU->CPU result copy.
    marker = '\t// re-rnking end'
    cu = cu.replace(marker, '''
    if (const char* output = getenv("BANG_OUTPUT_IDS")) {
        std::ofstream out(output, std::ios::binary);
        out.write(reinterpret_cast<const char*>(nearestNeighbours), sizeof(unsigned)*recall_at*numQueries);
        if (!out) { fprintf(stderr, "Result export failed\\n"); exit(2); }
        std::vector<unsigned> counts(numQueries), parents(MAX_PARENTS_PERQUERY*numQueries);
        gpuErrchk(cudaMemcpy(counts.data(), d_FPSetCoordsList_Counts, sizeof(unsigned)*numQueries, cudaMemcpyDeviceToHost));
        gpuErrchk(cudaMemcpy(parents.data(), d_L2ParentIds, sizeof(unsigned)*parents.size(), cudaMemcpyDeviceToHost));
        std::ofstream trace(std::string(output)+".candidates", std::ios::binary);
        trace.write(reinterpret_cast<const char*>(counts.data()), sizeof(unsigned)*numQueries);
        trace.write(reinterpret_cast<const char*>(parents.data()), sizeof(unsigned)*parents.size());
        if (!trace) { fprintf(stderr, "Trace export failed\\n"); exit(2); }
    }
''' + marker, 1)
    (dst / 'parANN.cu').write_text(cu)
    shutil.copy2(original / 'main.cu', dst / 'main.cu')
    # All device kernels remain byte-for-byte identical to the upstream source.
    marker = '__global__ void'
    original_cu = (original / 'parANN.cu').read_text()
    assert cu[cu.index(marker):] == original_cu[original_cu.index(marker):]

    exe = dst / 'bang'
    command = [NVCC, dst/'main.cu', dst/'parANN.cu', '-Xcompiler', '-fopenmp',
               '-std=c++14', '-arch=sm_70', '-O3', '-o', exe]
    run(command)
    (dst / 'BUILD.json').write_text(json.dumps(dict(upstream=BANG_REV, dim=dim, count=count,
        chunks=chunks, medoid=medoid, search_L=length, datatype=dtype,
        command=list(map(str, command)), kernels_unchanged=True,
        binary_sha256=hashlib.sha256(exe.read_bytes()).hexdigest()), indent=2)+'\n')
    return exe

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--diskann', action='store_true')
    args = parser.parse_args()
    if args.diskann: print(diskann())
