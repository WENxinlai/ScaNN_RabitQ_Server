"""Resume stage-2 GANNS query sweep on an already-built high-degree graph."""
import argparse, json, os, statistics, subprocess
from datetime import datetime, timezone
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmark_similarity_join import ROOT, write_json
from benchmark_anns_confirmed import recall, measure
from resident import GannsNSW, CACHE
from benchmark import dataset
from benchmark_expanded import E_VALUES, OUT

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--dataset',default='LAION',choices=('LAION','T2I'))
    ap.add_argument('--d-min',type=int,default=32); ap.add_argument('--m-build',type=int,default=128)
    ap.add_argument('--gpu',default=os.environ.get('CUDA_VISIBLE_DEVICES','0')); a=ap.parse_args()
    tag=f'{a.dataset}_dmin{a.d_min}_Mbuild{a.m_build}'; out=OUT/f'{tag}.json'
    report=json.loads(out.read_text())
    if report.get('status') not in ('failed','running'): raise RuntimeError(f'Unexpected status {report.get("status")}')
    x,q,gt,meta=dataset(a.dataset)
    graph_path=ROOT/report['index']['path']
    degree=int(report['index']['degree']); m_values=tuple(1<<i for i in range(degree.bit_length()-1,10))
    # For d_min=32 this is M=64,128,256,512.  Every M is >= graph degree.
    params=tuple((m,e) for m in m_values for e in E_VALUES if e<=m)
    report['search_params']['M_values']=list(m_values)
    report['search_params']['valid_pairs']=[dict(M=m,e=e) for m,e in params]
    report['search_params']['excluded_pairs_reason']='M=32 is invalid for degree-64 graph; upstream SearchK requires M >= graph degree.'
    report['query_resume']={'graph_path':str(graph_path.relative_to(ROOT)), 'started':datetime.now(timezone.utc).isoformat()}
    report['measurements']=[]; report.pop('error',None); report['status']='running'; write_json(out,report)
    backend=GannsNSW(x,q,graph_path)
    try:
      for batch in (1000,10000):
        for M,e in params:
          _,groups=measure(lambda: backend.search(batch,M,e),backend.sync)
          ids=backend.download(batch); result=recall(ids,gt[:batch],len(x)); assert result['valid'],result
          row=dict(batch_size=batch,params=dict(M=M,e=e),pipeline_group_seconds=groups,qps=batch/statistics.mean(groups),**result)
          report['measurements'].append(row); write_json(out,report)
          print(a.dataset,batch,M,e,f'recall={row["recall_at_10"]:.6f}',f'qps={row["qps"]:.0f}',flush=True)
      report['status']='complete'; report['finished']=datetime.now(timezone.utc).isoformat(); report['query_resume']['finished']=report['finished']; write_json(out,report)
    except BaseException as ex:
      report['status']='failed'; report['error']=repr(ex); write_json(out,report); raise
    finally: backend.close()
if __name__=='__main__': main()
