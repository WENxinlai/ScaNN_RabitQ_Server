"""Generate an auditable isolated source snapshot; never edit the cuVS tree."""
import difflib
import shlex
import shutil
import subprocess
from .common import ROOT,HERE,CACHE,OUT,dump,file_sha

def replace_once(s,a,b):
    assert s.count(a)==1,(a,s.count(a))
    return s.replace(a,b,1)

def main():
    original=ROOT/'cuvs_rabitq/cpp/src/neighbors'
    snap=CACHE/'source';snap.mkdir(parents=True,exist_ok=True)
    shutil.copytree(original/'ivf_rabitq',snap/'ivf_rabitq',dirs_exist_ok=True)
    shutil.copy2(original/'ivf_rabitq.cu',snap/'ivf_rabitq.cu')
    changes={}
    def edit(rel,fn):
        p=snap/rel;before=p.read_text();after=fn(before);p.write_text(after)
        changes[rel]=dict(original_sha=file_sha(original/rel),snapshot_sha=file_sha(p))
        return ''.join(difflib.unified_diff(before.splitlines(True),after.splitlines(True),fromfile=rel,tofile='isolated/'+rel))
    diffs=[]
    def export(s):
        s=replace_once(s,'namespace detail {','namespace detail {\nthread_local float* fixed_centers_out=nullptr;\nthread_local uint32_t* fixed_labels_out=nullptr;')
        return replace_once(s,'  index<IdxT> index(handle, n_rows, dim, params.n_lists, params.bits_per_dim);',
            '''  // Read-only capture of the exact fit/predict outputs; caller owns buffers.
  if (fixed_centers_out) raft::copy(fixed_centers_out,cluster_centers.data(),params.n_lists*dim,stream);
  if (fixed_labels_out) raft::copy(fixed_labels_out,labels.data(),n_rows,stream);
  index<IdxT> index(handle, n_rows, dim, params.n_lists, params.bits_per_dim);''')
    diffs.append(edit('ivf_rabitq.cu',export))
    def ivfh(s):
        accessor='''
  const float* fixed_rotated_centers() const { return initializer->GetCentroid(0); }
  void fixed_inventory(uint64_t* out) const {
    size_t i=0;
    auto put=[&](const void* p,size_t n){out[2*i]=(uint64_t)p;out[2*i+1]=n;++i;};
    put(short_data_.data_handle(),short_data_.size()*4);
    put(long_code_.data_handle(),long_code_.size());
    put(ex_factor_.data_handle(),ex_factor_.size()*sizeof(ExFactor));
    put(ids_.data_handle(),ids_.size()*sizeof(PID));
    put(cluster_meta_.data_handle(),cluster_meta_.size()*sizeof(GPUClusterMeta));
    put(short_factors_batch_.data_handle(),short_factors_batch_.size()*4);
    put(initializer->GetCentroid(0),num_centroids*num_padded_dim*4);
    put(Rota->fixed_matrix(),num_padded_dim*num_padded_dim*4);
    put(rotated_centroids_.data_handle(),rotated_centroids_.size()*4);
    DQ->fixed_inventory(out+2*i);
  }
'''
        return replace_once(s,' private:\n',accessor+'\n private:\n')
    diffs.append(edit('ivf_rabitq/gpu_index/ivf_gpu.cuh',ivfh))
    diffs.append(edit('ivf_rabitq/gpu_index/rotator_gpu.cuh',lambda s:replace_once(s,' private:\n','  const float* fixed_matrix() const { return rotation_matrix_.data_handle(); }\n private:\n')))
    inv='''  void fixed_inventory(uint64_t* out) const {
    size_t i=0;auto put=[&](const void* p,size_t n){out[2*i]=(uint64_t)p;out[2*i+1]=n;++i;};
    put(d_XP_norm.data_handle(),d_XP_norm.size()*4);
    put(d_bin_XP.data_handle(),d_bin_XP.size()*4);
    put(d_XP.data_handle(),d_XP.size()*4);
    put(d_X_and_C_pad.data_handle(),d_X_and_C_pad.size()*4);
  }
'''
    diffs.append(edit('ivf_rabitq/gpu_index/quantizer_gpu.cuh',lambda s:replace_once(s,' private:\n',inv+' private:\n')))
    def instrumentation(s):
        s='#include <chrono>\n'+s
        s=replace_once(s,'namespace cuvs::neighbors::ivf_rabitq::detail {','namespace cuvs::neighbors::ivf_rabitq::detail {\nthread_local double fixed_encode_seconds=0;\nthread_local int* fixed_route_out=nullptr;')
        s=replace_once(s,'  // Process clusters sequentially\n',
           '  raft::resource::sync_stream(handle_);\n  auto fixed_encode_start=std::chrono::steady_clock::now();\n  // Process clusters sequentially\n')
        s=replace_once(s,'  // Add rotated centroids\n',
           '  raft::resource::sync_stream(handle_);\n  fixed_encode_seconds=std::chrono::duration<double>(std::chrono::steady_clock::now()-fixed_encode_start).count();\n  // Add rotated centroids\n')
        start=s.index('void IVFGPU::BatchClusterSearchLUT16(')
        s=s[:start]+s[start:].replace('  // Sortpairs\n  ClusterQueryPair* d_sorted_pairs;',
           '  if(fixed_route_out) raft::copy(fixed_route_out,d_raft_idx,batch_size*nprobe,stream_);\n  // Sortpairs\n  ClusterQueryPair* d_sorted_pairs;',1)
        return s
    diffs.append(edit('ivf_rabitq/gpu_index/ivf_gpu.cu',instrumentation))
    (OUT/'setup').mkdir(parents=True,exist_ok=True)
    (OUT/'setup/ISOLATED_CUVS.patch').write_text('\n'.join(diffs))
    build=ROOT/'cuvs_rabitq/cpp/build';env=ROOT/'.conda/envs/cuvs_bench_env'
    ninja=(build/'build.ninja').read_text();marker='build bench/ann/CMakeFiles/CUVS_IVF_RABITQ_ANN_BENCH.dir/src/cuvs/cuvs_ivf_rabitq.cu.o:'
    block=ninja.split(marker,1)[1].split('\n\n',1)[0]
    includes=shlex.split(next(s.split(' = ',1)[1] for s in block.splitlines() if s.startswith('  INCLUDES = ')))
    flags=['-O3','-std=c++20','-arch=sm_70','--expt-extended-lambda','--expt-relaxed-constexpr','-Xcompiler=-fopenmp,-fPIC','-shared','-DRAFT_SYSTEM_LITTLE_ENDIAN=1','-DCUDA_API_PER_THREAD_DEFAULT_STREAM','-DCCCL_DISABLE_PDL','-DTHRUST_IGNORE_ABI_NAMESPACE_ERROR','-DTHRUST_DISABLE_ABI_NAMESPACE','-DCUB_DISABLE_NAMESPACE_MAGIC','-DCUB_IGNORE_NAMESPACE_MAGIC_ERROR']
    cmd=[str(env/'bin/nvcc'),*flags,'-I'+str(snap),'-I'+str(original),*includes,str(HERE/'bridge.cu'),str(snap/'ivf_rabitq.cu'),str(snap/'ivf_rabitq/gpu_index/ivf_gpu.cu'),'-o',str(CACHE/'libfixed.so'),str(build/'libivf_rabitq.a'),str(build/'_deps/rmm-build/librmm.a'),'-L'+str(env/'lib'),'-Xlinker=-rpath','-Xlinker='+str(env/'lib'),'-lrapids_logger','-lcusolver','-lcublas','-lcublasLt','-lcurand','-lcusparse','-lcudart','-ldl','-lrt','-lpthread']
    dump(OUT/'setup/BUILD_COMMAND.json',dict(command=cmd,changes=changes,archive_sha=file_sha(build/'libivf_rabitq.a')))
    subprocess.run(cmd,check=True)
    dump(OUT/'setup/BUILD.json',dict(status='complete',changes=changes,binary_sha=file_sha(CACHE/'libfixed.so'),bridge_sha=file_sha(HERE/'bridge.cu')))

if __name__=='__main__':main()
