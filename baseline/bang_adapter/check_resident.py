"""Resident API correctness against the configured upstream CLI; no timing."""
import json,os,subprocess
import numpy as np
from setup import ROOT,CACHE,bang
from resident import Bang
from check import read_bin
from diagnose_quality import recall

def main():
    out=ROOT/'V100/bang_validation';report=dict(status='running',purpose='resident_correctness_only',checks=[])
    for name in ('SIFT','T2I','LAION'):
        cache=CACHE/'checks'/name; q=read_bin(cache/'query.bin','<f4');x=read_bin(cache/'base.bin','<f4')
        meta=json.loads((ROOT/f'V100/bang_setup/{name}_CORRECTNESS.json').read_text())
        medoid=meta['graph']['medoid'];prefix=cache/'index';graph=cache/'graph.bin'
        cases=[(32,16,17),(32,64,1),(32,64,17),(32,64,257)]
        if name=='LAION':cases.append((100,512,257))
        for chunks,length,batch in cases:
            if chunks==100:
                prefix=CACHE/'quality/LAION/index';graph=CACHE/'quality/LAION/graph.bin'
                medoid=json.loads((out/'LAION_HIGH_QUALITY.json').read_text())['graph']['medoid']
            exe=bang(x.shape[1],len(x),chunks,medoid,length)
            dest=CACHE/f'{name}_reference_c{chunks}_l{length}_b{batch}.ids'
            cmd=[str(exe),str(prefix)+'_pq_pivots.bin',str(prefix)+'_pq_compressed.bin',str(graph),str(cache/'query.bin'),str(prefix)+'_pq_pivots.bin_chunk_offsets.bin',str(prefix)+'_pq_pivots.bin_centroid.bin',str(cache/'gt.bin'),str(batch),'1','256','512','256','10','4','0']
            with (out/f'{name}_reference_c{chunks}_l{length}_b{batch}.log').open('w') as f:
                subprocess.run(cmd,input='n\n',text=True,stdout=f,stderr=subprocess.STDOUT,env=dict(os.environ,BANG_OUTPUT_IDS=str(dest)),check=True,timeout=120)
            reference=np.fromfile(dest,'<u4').reshape(10,batch).T
            index=Bang(graph,prefix,q[:batch],medoid,length)
            try:
                tie_only_runs=0
                for repeat in range(3):
                    index.search();index.sync();ids=index.download()
                    if not np.array_equal(ids,reference):
                        assert all(set(a)==set(b) for a,b in zip(ids,reference)), 'Neighbor sets differ'
                        for i,j in np.argwhere(ids!=reference):
                            a,b=ids[i,j],reference[i,j]
                            da=((x[a].astype('f8')-q[i])**2).sum()
                            db=((x[b].astype('f8')-q[i])**2).sum()
                            assert da==db, 'Changed rank without exact distance tie'
                        tie_only_runs+=1
                row=dict(dataset=name,chunks=chunks,L=length,batch=batch,upstream_neighbor_sets_equal=True,ids_equal_except_exact_distance_ties=True,tie_only_runs=tie_only_runs,repeats=3)
                report['checks'].append(row);print(row,flush=True)
            finally:index.close()
            (out/'RESIDENT_CORRECTNESS.json').write_text(json.dumps(report,indent=2)+'\n')
    report['status']='complete';(out/'RESIDENT_CORRECTNESS.json').write_text(json.dumps(report,indent=2)+'\n')
if __name__=='__main__':main()
