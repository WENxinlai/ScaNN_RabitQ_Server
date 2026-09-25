"""Correctness-only small real-data checks. CLI timing is not benchmark output."""
import argparse
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import numpy as np
from setup import ROOT, CACHE, MKL, DISKANN_REV, bang
sys.path.insert(0, str(ROOT / 'baseline'))
from benchmark_similarity_join import load_base, normalize, fingerprint

OUT = ROOT / 'V100/bang_setup'
DATASETS = {'SIFT': ('SIFT/sift_base.fbin','SIFT/sift_query.fvecs'),
            'T2I': ('Text2Image/base.1M.fbin','Text2Image/query.public.100K.fbin'),
            'LAION': ('LAION/img_emb_0.npy','LAION/text_emb_0.npy')}

def write_bin(path, values):
    with open(path, 'wb') as f:
        f.write(struct.pack('<II', *values.shape)); f.write(values.tobytes())

def read_bin(path, dtype):
    with open(path, 'rb') as f:
        n, d = struct.unpack('<II', f.read(8))
        data = np.frombuffer(f.read(), dtype=dtype)
    assert data.size == n*d
    return data.reshape(n,d)

def convert_graph(path, output, base):
    """DiskANN 0.2 sector records -> BANG fixed records; preserve node IDs."""
    n, d = base.shape
    with open(path, 'rb') as src, open(output, 'wb') as dst:
        size, count, medoid, width, per_sector = struct.unpack('<5Q', src.read(40))
        assert size == Path(path).stat().st_size and count == n and medoid < n
        assert width == 4*d+260 and per_sector == 4096//width
        degrees=[]
        for i in range(n):
            src.seek(4096*(1+i//per_sector)+(i%per_sector)*width)
            row = src.read(width)
            assert np.array_equal(np.frombuffer(row[:4*d],dtype='<f4'),base[i])
            degree = struct.unpack_from('<I',row,4*d)[0]
            ids = np.frombuffer(row[4*d+4:4*d+4+4*degree],dtype='<u4')
            assert 0 < degree <= 64 and np.all(ids<n) and len(np.unique(ids))==degree
            # Official converter sorts each adjacency list, then pads to R=64.
            dst.write(row[:4*d+4]); dst.write(np.sort(ids).tobytes())
            dst.write(bytes((64-degree)*4)); degrees.append(degree)
    return dict(medoid=medoid,min_degree=min(degrees),max_degree=max(degrees),
                mean_degree=float(np.mean(degrees)),base_coords_identical=True)

def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--dataset',choices=DATASETS,required=True)
    args=parser.parse_args(); name=args.dataset
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/f'{name}_CORRECTNESS.json').write_text(json.dumps(dict(status='running',dataset=name))+'\n')
    cache=CACHE/'checks'/name; cache.mkdir(parents=True,exist_ok=True)
    x=normalize(load_base(ROOT/DATASETS[name][0],4000))
    q=normalize(load_base(ROOT/DATASETS[name][1],257))
    n,d=x.shape; chunks=32
    write_bin(cache/'base.bin',x); write_bin(cache/'query.bin',q)
    # Score against float64 cosine and also validate normalized-L2 ranking.
    xx=x.astype(np.float64); qq=q.astype(np.float64)
    scores=(qq@xx.T)/(np.linalg.norm(qq,axis=1)[:,None]*np.linalg.norm(xx,axis=1)[None,:])
    gt=np.argsort(-scores,axis=1)[:,:10].astype('<u4')
    distances=(
        (qq*qq).sum(1)[:,None]+(xx*xx).sum(1)[None,:]-2*qq@xx.T)
    l2gt=np.argsort(distances,axis=1)[:,:10]
    with open(cache/'gt.bin','wb') as f:
        f.write(struct.pack('<II',len(q),10)); f.write(gt.tobytes())
        f.write(np.take_along_axis(distances,gt,axis=1).astype('<f4').tobytes())
    prefix=cache/'index'
    env=dict(os.environ, OMP_NUM_THREADS='4', MKL_NUM_THREADS='4',
             LD_LIBRARY_PATH=str(MKL/'lib')+':'+os.environ.get('LD_LIBRARY_PATH',''))
    # DiskANN budget floor(bytes/N) chooses exactly 32 8-bit PQ chunks.
    cmd=[str(CACHE/'diskann_build/tests/build_disk_index'),'float','l2',str(cache/'base.bin'),
         str(prefix),'64','100',str((n*(chunks+0.5))/(1024**3)),'1','4','0']
    build_cmd = cmd.copy()
    with (OUT/f'{name}_build.log').open('w') as log:
        subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,env=env,check=True,timeout=600)
    graph=convert_graph(str(prefix)+'_disk.index',cache/'graph.bin',x)
    codes=read_bin(str(prefix)+'_pq_compressed.bin','u1')
    assert codes.shape==(n,chunks)
    perm=read_bin(str(prefix)+'_pq_pivots.bin_rearrangement_perm.bin','<u4').ravel()
    assert np.array_equal(perm,np.arange(d)), 'BANG query does not apply nonidentity PQ permutation'
    exe=bang(d,n,chunks,graph['medoid'],64)
    common=[str(exe),str(prefix)+'_pq_pivots.bin',str(prefix)+'_pq_compressed.bin',
            str(cache/'graph.bin'),str(cache/'query.bin'),
            str(prefix)+'_pq_pivots.bin_chunk_offsets.bin',str(prefix)+'_pq_pivots.bin_centroid.bin',
            str(cache/'gt.bin')]
    checks=[]
    for batch in (1,17,257):
        outputs=[]
        cmd=common+[str(batch),'1','256','512','256','10','4','0']
        for repeat in range(2):
            dest=cache/f'ids_{batch}_{repeat}.bin'
            with (OUT/f'{name}_query_{batch}_{repeat}.log').open('w') as log:
                subprocess.run(cmd,input='n\n',text=True,stdout=log,stderr=subprocess.STDOUT,
                    env=dict(env,BANG_OUTPUT_IDS=str(dest)),check=True,timeout=120)
            ids=np.fromfile(dest,dtype='<u4').reshape(10,batch).T.copy()
            assert np.all(ids<n)
            assert all(len(np.unique(row))==10 for row in ids)
            trace=np.fromfile(str(dest)+'.candidates',dtype='<u4')
            counts=trace[:batch]; parents=trace[batch:].reshape(184,batch).T
            assert np.all((counts>=10)&(counts<=184))
            for row,count in enumerate(counts):
                visited=parents[row,:count]
                assert np.all(visited<n)
                assert set(ids[row]).issubset(set(visited))
                exact=distances[row,visited]
                # Final result must be a top-10 selection of the visited candidates.
                returned=distances[row,ids[row]]
                assert np.all(np.diff(returned)>=-1e-6)
                assert np.allclose(np.sort(exact)[:10],returned,rtol=2e-5,atol=2e-6)
            outputs.append(ids)
        assert np.array_equal(*outputs), 'Repeated process results differ'
        hits=sum(len(set(a)&set(b)) for a,b in zip(outputs[0],gt[:batch]))
        checks.append(dict(batch=batch,valid_ids=True,no_duplicate_ids=True,repeat_equal=True,
                           recall10=hits/(batch*10),max_visited=int(counts.max()),rerank_fp64_pass=True,ids_sha256=fingerprint(outputs[0])))
    # Memcheck the same configuration on the largest checked batch. This is not a timing run.
    sanitizer=ROOT/'.conda/envs/TCR/bin/compute-sanitizer'
    with (OUT/f'{name}_memcheck.log').open('w') as log:
        subprocess.run([str(sanitizer),'--tool','memcheck','--error-exitcode','99']+cmd,
            input='n\n',text=True,stdout=log,stderr=subprocess.STDOUT,env=env,check=True,timeout=180)
    assert 'ERROR SUMMARY: 0 errors' in (OUT/f'{name}_memcheck.log').read_text()
    result=dict(status='complete',memcheck_errors=0,purpose='small_correctness_only_not_performance',dataset=name,
        base_count=n,query_count=len(q),dim=d,base_sha256=fingerprint(x),query_sha256=fingerprint(q),
        metric='cosine_fp64_gt_normalized_fp32_vectors_L2_search',
        cosine_l2_gt_set_agreement=float(sum(len(set(a)&set(b)) for a,b in zip(gt,l2gt))/(len(q)*10)),
        graph=graph,build_command=build_cmd,
        bang_build=json.loads((exe.parent/'BUILD.json').read_text()),diskann_revision=DISKANN_REV,
        checks=checks, gpu=subprocess.check_output(['nvidia-smi','--query-gpu=index,name,uuid',
                            '--format=csv'],text=True),cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'))
    (OUT/f'{name}_CORRECTNESS.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2),flush=True)

if __name__=='__main__': main()
