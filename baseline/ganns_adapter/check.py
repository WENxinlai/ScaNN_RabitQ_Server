"""Small correctness-only checks; no QPS or build-time claims."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from benchmark_similarity_join import ROOT, load_base, normalize, fingerprint, write_json
from benchmark_anns_confirmed import recall
from resident import CACHE, GannsNSW, write_fvecs

def main():
    datasets=[('SIFT','SIFT/sift_base.fbin','SIFT/sift_query.fvecs'),
              ('T2I','Text2Image/base.1M.fbin','Text2Image/query.public.100K.fbin'),
              ('LAION','LAION/img_emb_0.npy','LAION/text_emb_0.npy')]
    report=dict(status='running', purpose='correctness_only_not_performance',
                base_count=4000, query_count=257, k=10, seed_note='upstream unchanged',
                gpu=subprocess.check_output(['nvidia-smi','--query-gpu=index,name,uuid',
                                             '--format=csv'],text=True),
                cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'), datasets=[])
    out=ROOT/'V100/anns_ganns/BUILD_CORRECTNESS.json'
    for name,base_path,query_path in datasets:
        x=normalize(load_base(ROOT/base_path,4000)); q=normalize(load_base(ROOT/query_path,257))
        cache=CACHE/'checks'/name; cache.mkdir(parents=True,exist_ok=True)
        base=cache/'base.fvecs'; graph=cache/'graph.nsw'
        write_fvecs(base,x)
        cli=CACHE/f'build_{x.shape[1]}'/'GANNS'
        with (ROOT/f'V100/anns_ganns/{name}_small_build.log').open('w') as log:
            subprocess.run([str(cli),'-b',str(base),'nsw','16','64',str(graph)],
                           stdout=log,stderr=subprocess.STDOUT,check=True,timeout=180)
        score=q.astype(np.float64)@x.astype(np.float64).T
        gt=np.argsort(-score,axis=1)[:,:10]
        index=GannsNSW(x,q,graph)
        row=dict(dataset=name,dim=x.shape[1],base_sha256=fingerprint(x),
                 query_sha256=fingerprint(q), build=json.loads((cli.parent/'BUILD.json').read_text()),
                 graph_sha256=hashlib.sha256(graph.read_bytes()).hexdigest(),checks=[])
        try:
            fresh=GannsNSW(x,q)
            try:
                fresh.build()
                assert np.array_equal(fresh.graph().ravel(),index.g), 'Adapted build graph differs from upstream CLI'
                fresh.release_graph(); fresh.build()
                assert np.array_equal(fresh.graph().ravel(),index.g), 'Repeated fresh build differs'
                row['fresh_build_graph_equal_to_cli']=True
                fresh.search(257,128,128); fresh.sync()
                index.search(257,128,128); index.sync()
                assert np.array_equal(fresh.download(257),index.download(257))
            finally: fresh.close()
            for batch in (1,17,257):
                for M,e in ((32,16),(128,128)):
                    index.search(batch,M,e); index.sync(); ids=index.download(batch)
                    original=index.original(batch,M,e)
                    result=recall(ids,gt[:batch],len(x))
                    assert result['valid'],result
                    assert np.array_equal(ids,original),'Resident output differs from upstream entry'
                    # Repeat to detect transient state dependence.
                    index.search(batch,M,e); index.sync()
                    assert np.array_equal(ids,index.download(batch))
                    row['checks'].append(dict(batch=batch,M=M,e=e,upstream_ids_equal=True,
                                              repeat_ids_equal=True,**result))
            for M,e in ((10,10),(32,33),(1024,1024)):
                try: index.search(1,M,e)
                except RuntimeError: pass
                else: raise AssertionError('Invalid/unsupported budget accepted')
            row['invalid_parameter_checks_passed']=True
        finally: index.close()
        report['datasets'].append(row); write_json(out,report)
        print(name,'PASS',flush=True)
    report['status']='complete'; write_json(out,report)

if __name__=='__main__': main()
