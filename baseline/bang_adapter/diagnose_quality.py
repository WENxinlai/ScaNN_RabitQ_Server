"""Diagnose visited-neighbor coverage; no throughput or build-time comparison."""
import json
import os
from pathlib import Path
import subprocess
import numpy as np
from setup import ROOT,CACHE,bang
from check import read_bin

def recall(ids,gt):
    return sum(len(set(a)&set(b)) for a,b in zip(ids,gt))/(len(gt)*10)

def main():
    name='LAION'; cache=CACHE/'checks'/name; out=ROOT/'V100/bang_validation'
    x=read_bin(cache/'base.bin','<f4');q=read_bin(cache/'query.bin','<f4')
    gt=np.argsort(-(q.astype('f8')@x.astype('f8').T),axis=1)[:,:10]
    prefix=cache/'index'; codes=read_bin(str(prefix)+'_pq_compressed.bin','u1')
    pivots=read_bin(str(prefix)+'_pq_pivots.bin','<f4')
    centroid=read_bin(str(prefix)+'_pq_pivots.bin_centroid.bin','<f4').ravel()
    offsets=read_bin(str(prefix)+'_pq_pivots.bin_chunk_offsets.bin','<u4').ravel()
    reconstructed=np.empty_like(x)
    for c in range(codes.shape[1]):
        a,b=offsets[c:c+2];reconstructed[:,a:b]=pivots[codes[:,c],a:b]+centroid[a:b]
    pqdist=((q.astype('f8')**2).sum(1)[:,None]+(reconstructed.astype('f8')**2).sum(1)[None,:]
            -2*q.astype('f8')@reconstructed.astype('f8').T)
    rank=np.argsort(pqdist,axis=1)
    report=dict(dataset=name,purpose='quality_diagnosis_only',base=4000,query=257,chunks=32,
                exhaustive_pq_candidate_coverage={str(k):recall(rank[:,:k],gt) for k in (10,64,128,256,512)},queries=[])
    meta=json.loads((ROOT/'V100/bang_setup/LAION_CORRECTNESS.json').read_text())
    for length in (64,256,512):
        exe=bang(512,4000,32,meta['graph']['medoid'],length)
        dest=cache/f'diagnose_L{length}.ids'
        cmd=[str(exe),str(prefix)+'_pq_pivots.bin',str(prefix)+'_pq_compressed.bin',str(cache/'graph.bin'),
             str(cache/'query.bin'),str(prefix)+'_pq_pivots.bin_chunk_offsets.bin',str(prefix)+'_pq_pivots.bin_centroid.bin',
             str(cache/'gt.bin'),'257','1','256','512','256','10','4','0']
        with (out/f'LAION_quality_L{length}.log').open('w') as f:
            subprocess.run(cmd,input='n\n',text=True,stdout=f,stderr=subprocess.STDOUT,
                           env=dict(os.environ,BANG_OUTPUT_IDS=str(dest)),check=True,timeout=180)
        ids=np.fromfile(dest,'<u4').reshape(10,257).T
        trace=np.fromfile(str(dest)+'.candidates','<u4');counts=trace[:257];candidates=trace[257:].reshape(length+120,257).T
        assert np.all(counts<=length+120) and np.all(ids<4000)
        assert all(len(set(row))==10 for row in ids)
        coverage=sum(len(set(c[:n])&set(g)) for c,n,g in zip(candidates,counts,gt))/(257*10)
        report['queries'].append(dict(L=length,recall10=recall(ids,gt),visited_gt_coverage=coverage,
                                     max_visited=int(counts.max())))
        (out/'LAION_QUALITY.json').write_text(json.dumps(report,indent=2)+'\n')
        print(report['queries'][-1],flush=True)
    print(report,flush=True)

if __name__=='__main__':main()
