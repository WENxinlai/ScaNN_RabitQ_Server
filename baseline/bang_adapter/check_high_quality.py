"""Fixed high-quality small-data check; no performance timings are reported."""
import json,os,struct,subprocess
import numpy as np
from setup import ROOT,CACHE,MKL,bang
from check import read_bin,convert_graph
from diagnose_quality import recall

def main():
    cache=CACHE/'checks/LAION'; target=CACHE/'quality/LAION';target.mkdir(parents=True,exist_ok=True)
    out=ROOT/'V100/bang_validation';x=read_bin(cache/'base.bin','<f4');q=read_bin(cache/'query.bin','<f4')
    gt=np.argsort(-(q.astype('f8')@x.astype('f8').T),axis=1)[:,:10]
    prefix=target/'index'; chunks=256
    env=dict(os.environ,OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',LD_LIBRARY_PATH=str(MKL/'lib')+':'+os.environ.get('LD_LIBRARY_PATH',''))
    cmd=[str(CACHE/'diskann_build/tests/build_disk_index'),'float','l2',str(cache/'base.bin'),str(prefix),'64','200',str(4000*(chunks+0.5)/1024**3),'1','4','0']
    with (out/'LAION_PQ256_build.log').open('w') as f: subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,env=env,check=True,timeout=600)
    actual=read_bin(str(prefix)+'_pq_compressed.bin','u1')
    chunks=actual.shape[1]
    graph=convert_graph(str(prefix)+'_disk.index',target/'graph.bin',x)
    perm=read_bin(str(prefix)+'_pq_pivots.bin_rearrangement_perm.bin','<u4').ravel()
    assert np.array_equal(perm,np.arange(512))
    report=dict(purpose='small_quality_only',base_count=4000,query_count=257,chunks=chunks,graph=graph,points=[])
    for length in (64,256,512):
        exe=bang(512,4000,chunks,graph['medoid'],length);dest=target/f'L{length}.ids'
        cmd=[str(exe),str(prefix)+'_pq_pivots.bin',str(prefix)+'_pq_compressed.bin',str(target/'graph.bin'),str(cache/'query.bin'),str(prefix)+'_pq_pivots.bin_chunk_offsets.bin',str(prefix)+'_pq_pivots.bin_centroid.bin',str(cache/'gt.bin'),'257','1','256','512','256','10','4','0']
        with (out/f'LAION_PQ256_L{length}.log').open('w') as f:subprocess.run(cmd,input='n\n',text=True,stdout=f,stderr=subprocess.STDOUT,env=dict(env,BANG_OUTPUT_IDS=str(dest)),check=True,timeout=180)
        ids=np.fromfile(dest,'<u4').reshape(10,257).T
        assert np.all(ids<4000) and all(len(set(row))==10 for row in ids)
        report['points'].append(dict(L=length,recall10=recall(ids,gt)))
        (out/'LAION_HIGH_QUALITY.json').write_text(json.dumps(report,indent=2)+'\n');print(report['points'][-1],flush=True)
if __name__=='__main__': main()
