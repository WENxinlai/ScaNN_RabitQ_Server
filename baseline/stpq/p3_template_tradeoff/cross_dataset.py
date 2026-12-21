"""Historical cross-dataset evidence is never mixed into fresh LAION QPS."""
from .analyze import table,pareto
from .common import *

def main():
 rows=[]
 for ds,target in [('COHERE',.96517),('GIST',.912),('OPENAI',.97501)]:
  p=ROOT/'V100/stpq/p2_allocation_execution/p2_1'/ds/'ORACLE_RESULTS.json'
  rr=read(p)
  for mode,bits in [('A',[16,8,4]),('B',[10,8,7])]:
   matching=[r for r in rr if r['bits']==bits];passing=[r for r in matching if r['recall']>=target and r['quality_pass']]
   best=max(passing,key=lambda r:r['qps']) if passing else None
   rows.append(dict(dataset=ds,mode=mode,source='P2 archived same-budget finite oracle',source_path=str(p),source_sha256=sha(p),target=target,
    dims=None if best is None else best['dims'],resident_mib=None if best is None else best['resident_mib'],
    recall=None if best is None else best['recall'],qps=None if best is None else best['qps'],
    status='PASSING_ARCHIVED_POINT' if best else 'NO_PASSING_ARCHIVED_POINT',candidates=len(matching),fresh_P3_measurement=False))
 write_csv(OUT/'HISTORICAL_CROSS_DATASET.csv',rows)
 (OUT/'HISTORICAL_CROSS_DATASET.md').write_text('# 跨集历史边界\n\n'+table(rows,['dataset','mode','dims','resident_mib','target','recall','qps','status'])+
  '\n\n来源为P2同预算有限oracle，当前P3没有重测Cohere/GIST；不能将其QPS与LAION新测值拼接为同期测量。'
  'OpenAI如完成本轮补充，另以OPENAI/目录为新证据。以上只是已归档有限候选，不是全局模板最优。\n')

if __name__=='__main__':main()
