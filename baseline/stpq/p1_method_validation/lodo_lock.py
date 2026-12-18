"""Isolated LODO size selector: only base-calibration selection summaries may be read."""
import sys,os
from .common import *
def main():
 target=OUT/'p1_3/LODO_LOCK.json'
 if target.exists():assert sha(target)==target.with_suffix('.sha256').read_text().strip();return
 sources=[OUT/'p1_3'/ds/'SELECTION_LOCK.json' for ds in DATASETS];allowed={str(p.resolve()) for p in sources};opened=[]
 def hook(event,a):
  if event!='open' or not isinstance(a[0],(str,bytes)):return
  p=Path(a[0]).resolve();writing=isinstance(a[1],str) and any(c in a[1] for c in 'wax+')
  if not isinstance(a[1],str):writing=bool(a[2]&3)
  if writing and p.is_relative_to(OUT/'p1_3'):return
  if str(p) not in allowed:raise PermissionError('LODO only reads base selection locks: '+str(p))
  opened.append(str(p))
 sys.addaudithook(hook);selections={ds:read(p)['selections'] for ds,p in zip(DATASETS,sources)};rows=[]
 for held in DATASETS:
  train=[d for d in DATASETS if d!=held];ranking=[]
  for size in [128,512,2048]:
   passed=agree=0
   for ds in train:
    a=next(s for s in selections[ds] if s['seed']==100 and s['count']==size and s['generator']=='Top3');b=next(s for s in selections[ds] if s['seed']==100 and s['count']==2048 and s['generator']=='Top3');passed+=a['status']=='PASS';agree+=a['selected']==b['selected']
   ranking.append((-passed,-agree,size))
  size=min(ranking)[2];s=next(s for s in selections[held] if s['seed']==100 and s['count']==size and s['generator']=='Top3');rows.append(dict(held_out=held,training_datasets=train,chosen_pseudo_count=size,training_scores=ranking,selected=s['selected']))
 dump(target,dict(rows=rows,locked_at=time.time(),opened_files=opened,test_reads=False,algorithm='Predeclared in EXPERIMENT_LOCK; no formal observations used.'))
 # Hash already-written bytes without expanding input permissions.
 text=target.read_bytes() if False else None
if __name__=='__main__':main()
