"""CPU-only leave-one-dataset-out strategy selection from base validation records."""
from .common import *
from baseline.stpq.p1_method_validation.calibration import access_guard

def choice(rows,start):
 for count in ([512,2048] if start==512 else [2048]):
  good=[r for r in rows if r['count']==count and r['bonferroni_pass']]
  if good:return max(good,key=lambda r:(r['deployment_qps'],r['shape_id']))
 return None

def main():
 lock();opened,blocked=access_guard(OUT);data={}
 for ds in DATASETS:
  data[ds]=[read(OUT/'p2_1'/ds/f'seed{s}'/'RECORDS.json') if (OUT/'p2_1'/ds/f'seed{s}'/'RECORDS.json').exists() else [] for s in [100,42,2026]]
 out=[]
 for held in DATASETS:
  scores={}
  for start in [512,2048]:
   false=reject=valid=covered=0;cost=0.
   for ds in DATASETS:
    if ds==held:continue
    for seed,rows in zip([100,42,2026],data[ds]):
     c=choice(rows,start)
     if c is None:reject+=1
     else:
      later=next(r for r in rows if r['shape_id']==c['shape_id'] and r['count']==2048)
      false+=not later['point_pass']
     cp=OUT/'p2_1'/ds/f'seed{seed}'/'COST.json'
     if cp.exists():
      measured=read(cp)
      cost+=measured['main_512_checkpoint_s']+measured['timing_s'] if c is not None and c['count']==512 else measured['wall_s']
     good={r['shape_id'] for r in rows if r['count']==2048 and r['point_pass']};valid+=len(good)
     covered+=sum(r['shape_id'] in good and r['bonferroni_pass'] for r in rows if r['count']==start)
   scores[start]=(false,reject,-covered/max(valid,1),cost,start)
  selected=min(scores,key=scores.get);row=dict(dataset=held,start_count=selected,training_scores=scores,seeds=[])
  for seed,records in zip([100,42,2026],data[held]):
   c=choice(records,selected);row['seeds'].append(dict(seed=seed,selected=c['shape_id'] if c else None,count=c['count'] if c else None))
  out.append(row)
 path=OUT/'p2_1/LODO_LOCK.json';assert not path.exists();dump(path,dict(locked_at=time.time(),rows=out,accessed=opened,blocked=blocked,formal_query_read=False));path.with_suffix('.sha256').write_text(sha(path)+'\n')
if __name__=='__main__':main()
