"""Scan a persisted BANG graph/PQ index without rebuilding it."""
import argparse, hashlib, json, statistics
from pathlib import Path
from setup import ROOT
from resident import Bang, compile_resident
from rerun_capacity import dataset
from benchmark import LENGTHS
import sys
sys.path.insert(0, str(ROOT/'baseline'))
from benchmark_anns_confirmed import measure, recall

OUT=ROOT/'V100/anns_bang_complete'

def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--dataset',choices=('T2I',),default='T2I');ap.add_argument('--index-dir',type=Path,default=OUT/'index/T2I');a=ap.parse_args()
 x,q,gt,meta=dataset(a.dataset); d=x.shape[1]; index_dir=a.index_dir; graph=index_dir/'graph.bin'; prefix=index_dir/'index'; md=json.loads((index_dir/'metadata.json').read_text()); libs={L:compile_resident(d,100,L) for L in LENGTHS}
 rows=[];fails=[]
 for batch in (1000,10000):
  for L in LENGTHS:
   idx=None
   try:
    idx=Bang(graph,prefix,q[:batch],md['medoid'],L,library=libs[L]);_,groups=measure(idx.search,idx.sync);ids=idx.download();r=recall(ids,gt[:batch],len(x))
    if not r['valid']:raise RuntimeError(str(r))
    row=dict(batch_size=batch,params=dict(L=L),pipeline_group_seconds=groups,qps=batch/statistics.mean(groups),**r);rows.append(row);print(batch,L,r['recall_at_10'],row['qps'],flush=True)
   except RuntimeError as e:fails.append(dict(batch_size=batch,L=L,error=str(e)));print(batch,L,'FAILED',e,flush=True)
   finally:
    if idx is not None:idx.close()
 report=dict(status='complete',algorithm='BANG-InMemory',dataset=a.dataset,capacity='max(L+120,2L)',base_shape=list(x.shape),query_shape=list(q.shape),base_sha256=meta['base_sha256'],query_sha256=meta['query_sha256'],ground_truth=meta,index=dict(path=str(index_dir.relative_to(ROOT)),graph_sha256=sha(graph),pq_sha256=sha(index_dir/'index_pq_compressed.bin'),pivots_sha256=sha(index_dir/'index_pq_pivots.bin'),medoid=md['medoid']),query=dict(batches=[1000,10000],lengths=LENGTHS,warmup=2,groups=3,repeats_per_group=3),measurements=rows,failures=fails)
 (OUT/f'{a.dataset}.json').write_text(json.dumps(report,indent=2)+'\n');print('wrote',OUT/f'{a.dataset}.json')
if __name__=='__main__':main()
