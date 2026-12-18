"""Final numerical, provenance, access, scope and GPU-release audit."""
from .common import *

def main():
 checks=[]
 def check(name,ok,detail=None):checks.append(dict(check=name,status='PASS' if ok else 'FAIL',detail=detail))
 lockdata=lock();check('Main branch',subprocess.check_output(['git','branch','--show-current'],text=True).strip()=='main')
 old=read(OUT/'PROTECTED_BEFORE.json');changed=[p for p,h in old.items() if not (ROOT/p).exists() or sha(ROOT/p)!=h];check('Protected historical and production files unchanged',not changed,changed)
 for name in ['SMOKE.json','SMOKE_EXTENDED.json']:check(name,read(OUT/name)['status']=='PASS')
 for ds in DATASETS:
  root=OUT/'p2_1'/ds;sel=read(root/'SELECTION_LOCK.json');check(ds+' selection hash',sha(root/'SELECTION_LOCK.json')==(root/'SELECTION_LOCK.sha256').read_text().strip())
  access=read(root/'FILE_ACCESS_AUDIT.json');forbidden=[p for p in access['opened'] if any(x in Path(p).name.lower() for x in ['query','test','gt','recall','shortlist'])];check(ds+' selector access isolation',not forbidden,forbidden)
  ref=read(root/'FORMAL_REFERENCE.json');check(ds+' formal reference cites selection',ref['selection_sha256']==sha(root/'SELECTION_LOCK.json'))
  rows=read(root/'ORACLE_RESULTS.json');cl=read(root/'CANDIDATE_LOCK.json');check(ds+' complete finite oracle',len(rows)==len(cl['oracle']) and all(np.isfinite(r['qps']) and np.isfinite(r['neighbor_rmse']) for r in rows))
  for r in rows:check(ds+'/'+r['shape_id']+' storage and payload',r['resident_mib']*2**20<=cl['meta']['cap_bytes']+1 and sum(a*b for a,b in zip(r['dims'],r['bits']))<=8*sum(r['dims']))
  for seed in [100,42,2026]:
   folder=root/f'seed{seed}';rp=folder/'RECORDS.json'
   if rp.exists():
    rr=read(rp);check(ds+str(seed)+' max3 builds',len({r['shape_id'] for r in rr})<=3);check(ds+str(seed)+' both validation sizes',{r['count'] for r in rr}=={512,2048})
    check(ds+str(seed)+' confidence ordering',all(r['upper_bonferroni']>=r['upper95'] for r in rr))
    for p in folder.glob('*_n*.npz'):
     z=np.load(p);check(p.name+' recall coverage ordering',bool((z['hits']<=z['coverage']).all()))
  worker_started=read(OUT/'worker_status'/('oracle_'+ds+'.json'))['started']
  check(ds+' LODO and selection before oracle worker',max(read(OUT/'p2_1/LODO_LOCK.json')['locked_at'],sel['locked_at'])<worker_started)
  raw=read(root/'ORACLE_TIMING_RAW.json');check(ds+' oracle10groups',all(sum(z['config_id']==r['config_id'] for z in raw)==10 for r in rows))
 for ds,expected in [('LAION',24),('COHERE',27),('GIST',16),('DEEP',32)]:
  root=OUT/('p2_4' if ds=='DEEP' else 'p2_2')/ds;rr=read(root/'RESULTS.json');check(ds+' budget grid complete',len(rr)==expected,len(rr));check(ds+' finite budget metrics',all(np.isfinite(r['qps']) and np.isfinite(r['neighbor_rmse']) for r in rr))
  for p in root.glob('tc*_r*/RAW.json'):
   raw=read(p);check(ds+'/'+p.parent.name+' paired groups',all(sum(z['name']==n for z in raw)==10 for n in {z['name'] for z in raw}))
 for ds in PRIMARY:
  root=OUT/'p2_3'/ds;rr=__import__('csv').DictReader((root/'RESULTS.csv').open());rr=list(rr);check(ds+' partition65points',len(rr)==65,len(rr))
  q=read(root/'QUALITY.json');check(ds+' independent partition PCA',q['cuvs']['pca']['sha256']!=q['spherical']['pca']['sha256'])
  for part,row in q.items():
   check(ds+'/'+part+' loss ordering',row['recall']<=row['coverage']+1e-12 and row['coverage']<=row['route_coverage']+1e-12)
   p=Path(row['pca']['path']);check(ds+'/'+part+' cache hash',p.exists() and sha(p)==row['pca']['sha256'])
 check('Fallback compact8bit originalD',all(r['average_bits']==8 and np.isfinite(r['qps']) for r in read(OUT/'p2_4/DEEP/group32_fallback/RESULTS.json')))
 for name in ['A4_SELECTION_AND_ERRORS','CALIBRATION_COST','BUDGET_PARETO','PARTITION_SYSTEM_COMPARISON','LOW_DIMENSION_AND_OPENAI','DEEP_FALLBACK']:check(name+' PNG/PDF',all((OUT/'figures'/(name+'.'+e)).exists() for e in ['png','pdf']))
 # Completeness and direct final paired confirmation.
 for ds in PRIMARY:
  p=OUT/'p2_2'/ds/'final_pair';r=read(p/'RESULT.json');raw=read(p/'RAW.json');check(ds+' final pair20groups',len(raw)==20)
  check(ds+' final pair original device',r['gpu_uuid']==read(OUT/'affinity'/f'budgets_{ds}.json')['gpu_uuid'])
  for z in read(OUT/'p2_2'/ds/'RESULTS.json'):
   total=(1-z['route_coverage'])+(z['route_coverage']-z['coverage'])+(z['coverage']-z['recall'])
   check(ds+z['config_id']+str(z['top_c'])+str(z['R'])+' loss identity',abs(total-(1-z['recall']))<1e-12 and z['recall']<=z['coverage']+1e-12<=z['route_coverage']+2e-12)
 from .budgets import configs
 expected=39*len(configs('OPENAI'));check('OpenAI full approved grid',len(read(OUT/'p2_4/OPENAI/RESULTS.json'))==expected,expected)
 fb=read(OUT/'p2_4/DEEP/group32_fallback/RESULTS.json');check('Fallback16points',len(fb)==16)
 check('Fallback truthful byte inventory',all(sum(r['inventory'].values())==r['resident_bytes'] for r in fb))
 check('Fallback memory independently measured',all(r['query_incremental_peak_mib']>0 for r in fb))
 from .statistics import pareto,csvread
 for ds in PRIMARY:
  rr=read(OUT/'p2_2'/ds/'RESULTS.json')
  for name in {r['config_id'] for r in rr}:
   pp=pareto([r for r in rr if r['config_id']==name]);check(ds+name+' strict Pareto',all(b['recall']>a['recall'] and b['qps']<a['qps'] for a,b in zip(pp,pp[1:])))
 status_before=[x for x in read(OUT/'START_STATE.json')['status'].splitlines() if not x.startswith('??')]
 status_now=[x for x in subprocess.check_output(['git','status','--short'],text=True).splitlines() if not x.startswith('??') and not x[3:].startswith(('baseline/stpq/p2_allocation_execution/','V100/stpq/p2_allocation_execution/'))]
 check('Pre-existing tracked modifications preserved',status_before==status_now)
 for ds in PRIMARY:
  r=read(OUT/'p2_1'/ds/'cost_remeasure/A4_Hybrid/RESULT.json');check(ds+' actual default max3 full builds',r['full_builds']<=3)
 nonfinite=[]
 def visit(value,path):
  if isinstance(value,float) and not np.isfinite(value):nonfinite.append(path)
  elif isinstance(value,dict):
   for k,v in value.items():visit(v,path+'/'+str(k))
  elif isinstance(value,list):
   for i,v in enumerate(value):visit(v,path+'/'+str(i))
 for p in OUT.rglob('*.json'):
  if '.cache' not in p.parts:visit(read(p),str(p.relative_to(OUT)))
 bad_csv=[]
 for p in OUT.rglob('*.csv'):
  if '.cache' in p.parts or 'attempts' in p.parts:continue
  for row in csv.DictReader(p.open()):
   for k,v in row.items():
    if v and v.strip().lower() in ['nan','inf','-inf','infinity','-infinity']:bad_csv.append(str(p.relative_to(OUT))+':'+k)
 check('Delivered CSV no NaN/infinite scalar metrics',not bad_csv,bad_csv)
 check('All delivered JSON numerical values finite',not nonfinite,nonfinite)
 for p in OUT.rglob('*.npz'):
  if '.cache' not in p.parts:
   z=np.load(p);check(str(p.relative_to(OUT))+' finite per-query arrays',all(np.isfinite(z[k]).all() for k in z.files))
 check('Approved fallback lock hash',sha(OUT/'LOW_DIM_FALLBACK_LOCK.json')==(OUT/'LOW_DIM_FALLBACK_LOCK.sha256').read_text().strip())
 import pynvml as nv
 nv.nvmlInit();own={read(p)['pid'] for p in (OUT/'launches').glob('*.json')};left=[]
 for i in range(nv.nvmlDeviceGetCount()):left.extend([p.pid for p in nv.nvmlDeviceGetComputeRunningProcesses(nv.nvmlDeviceGetHandleByIndex(i)) if p.pid in own])
 check('Own GPU workers released',not left,left)
 statuses={p.stem:read(p) for p in (OUT/'worker_status').glob('*.json')};check('All latest workers executed',all(v['status']=='PASS' for v in statuses.values()),{k:v['status'] for k,v in statuses.items() if v['status']!='PASS'})
 source={str(p.relative_to(ROOT)):sha(p) for p in HERE.rglob('*') if p.is_file() and p.suffix in ['.py','.cu','.cpp','.md','.sh']}
 result=dict(status='PASS' if all(c['status']=='PASS' for c in checks) else 'FAIL',checks=checks,start_commit=lockdata['start_commit'],source_sha256=source,experiment_lock_sha256=sha(OUT/'EXPERIMENT_LOCK.json'),inputs={str(p.relative_to(OUT)):read(p) for p in (OUT/'inputs').rglob('*.json')},worker_status=statuses,protected_file_count=len(old),historical_files_modified=changed,completed=time.time(),method_failures_separate=True)
 dump(OUT/'AUDIT.json',result)
 summary=read(OUT/'SUMMARY.json');status=dict(state='COMPLETED_WITH_NEGATIVE_RESULTS' if result['status']=='PASS' else 'AUDIT_FAILED',execution_audit=result['status'],workers={k:v['status'] for k,v in statuses.items()},method_summary=summary,external_validation='PENDING_NO_VERIFIED_UNSEEN_DATASET',limitations=['LAION spherical same-partition native RMSE unavailable: empty cluster unsupported','Independent strict statistical-control costs measured only for default Bonferroni; other rules use shared-run attribution','Fresh allocator total is a sum of measured stages, not a single from-zero stopwatch'],completed=time.time())
 dump(OUT/'STATUS.json',status);print(result['status']);print([c for c in checks if c['status']!='PASS'])
 assert result['status']=='PASS'
if __name__=='__main__':main()
