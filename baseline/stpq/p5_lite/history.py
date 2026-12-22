"""Formal evaluator only; never imported by the base-only selector."""
from .common import *
from .execution import path_for
def point_id(name,tc,r):return f'{name.replace(" ","_")}_tc{tc}_r{r}'
def load(ds,configs):
 allowed={tuple(c['dims']):c for c in configs};rows={};sources=[]
 def add(row,path):
  c=allowed.get(tuple(row.get('dims',[])));name=row.get('config_id')
  if c:
   # A/B may share dimensions. Identity includes actual bit widths and family.
   if row.get('family','A')!='A' or row.get('bits')!=[16,8,4]:return
   backend,mode,_=path_for(ds,c)
   if row.get('backend',backend)!=backend or int(row.get('mode',row.get('selected_mode',mode)))!=mode:return
   name=c['config_id']
  elif name not in ['cuVS individual','Full FP16']:return
  tc,r=int(row['top_c']),int(row.get('R',0))
  if tc not in TCS or (c and (r not in RS[ds] or tc*LK[ds]<r)):return
  v=dict(row,config_id=name,point_id=point_id(name,tc,r),source='archived',source_file=str(path),source_sha256=sha(path),top_c=tc,R=r,local_k=LK[ds] if c else 0)
  if c:v.update(config(c['dims']))
  v['family']='A' if c else 'native' if name=='cuVS individual' else 'FP16'
  rows[v['point_id']]=v
 if ds not in ['COHERE','GIST']:
  p=P4/ds/'CURVE_RESULTS.json'
  for row in read(p):add(row,p)
  sources.append(str(p))
 else:
  base=ROOT/'V100/stpq/p1_method_validation/p1_2'/ds
  meta={r['config_id']:r for r in read(base/'QUALITY.json')}
  p=base/'BENCH_RESULTS.csv'
  for r in csv.DictReader(p.open()):
   m=meta.get(r['config_id']);
   if m is None:continue
   row=dict(m,**{k:float(v) if k not in ['config_id'] else v for k,v in r.items()})
   row['R']=int(float(r['R']));row['top_c']=int(float(r['top_c']));add(row,p)
  sources.extend([str(p),str(base/'QUALITY.json')])
  p=ROOT/'V100/stpq/p2_allocation_execution/p2_2'/ds/'RESULTS.json'
  for r in read(p):add(r,p)
  sources.append(str(p))
 # A historical point is reusable only with matching frozen input identity;
 # loader independently checks all base/partition/PCA/query/GT hashes.
 dump(OUT/ds/'HISTORY_REUSE.json',dict(files={p:sha(p) for p in sources},reused_points=len(rows),path_policy='P4 mode0 for P4 datasets; frozen P1/P2 backend and selected mode for Cohere/GIST; final speed ratios use independent P5 retests only'))
 return rows
