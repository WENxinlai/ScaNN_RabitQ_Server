"""P4 full artifact recomputation and protected-file audit."""
from .common import *
import ast,shutil

def main():
 checks=[]
 def ck(name,ok,detail=None):checks.append(dict(name=name,status='PASS' if ok else 'FAIL',detail=detail))
 start=read(OUT/'START_STATE.json');changed=[p for p,h in start['protected'].items() if not (ROOT/p).exists() or sha(ROOT/p)!=h];ck('Frozen production and historical files unchanged',not changed,changed)
 s=subprocess.check_output(['git','status','--porcelain','-uno'],text=True);s=''.join(x for x in s.splitlines(True) if not x[3:].startswith(('baseline/stpq/p4_mode_a/','V100/stpq/p4_mode_a/')));ck('User tracked changes preserved',s==start['status'])
 ck('Experiment lock hash',sha(OUT/'EXPERIMENT_LOCK.json')==(OUT/'EXPERIMENT_LOCK.sha256').read_text().strip());ck('Formal approval',read(OUT/'APPROVAL.json')['formal_timing_approved'])
 smoke=read(OUT/'SMOKE_INDEPENDENT.json');ck('All distinct GPU shapes independent Top-R / ID checks',smoke['status']=='PASS' and len(smoke['cases'])==21)
 total=0
 for ds in CONFIGS:
  dest=OUT/ds
  if not (dest/'COMPLETE.json').exists():ck(ds+' execution complete',False,'Missing completion marker');continue
  complete=read(dest/'COMPLETE.json');rows=read(dest/'CURVE_RESULTS.json');ck(ds+' grid complete',len(rows)==len(grid(ds)) and complete['status']=='PASS');total+=len(rows)
  wanted={(r['config_id'],r['top_c'],r['R']) for r in grid(ds)};got={(r['config_id'],r['top_c'],r['R']) for r in rows};ck(ds+' exact locked grid',got==wanted)
  inputs=read(dest/'DATA_AUDIT.json');dd=CACHE/'DBPEDIA' if ds=='DBPEDIA' else TMP/ds
  for file,key in [('partition.npz','partition_file'),('pca.npz','pca_file'),('gt.npz','gt_file'),('split_ids.npz','split_ids')]:ck(ds+' '+file,sha(dd/file)==inputs['hashes'][key])
  split=np.load(dd/'split_ids.npz');ck(ds+' split cardinality',len(split['base'])==inputs['n'] and len(split['query'])==inputs['nquery'])
  if ds!='DEEP256':ck(ds+' source IDs disjoint',np.intersect1d(split['base'],split['query']).size==0)
  pp=np.load(dd/'pca.npz');ck(ds+' PCA base-only sample',len(pp['sample_ids'])==100000 and pp['sample_ids'].min()>=0 and pp['sample_ids'].max()<inputs['n'])
  ck(ds+' finite source vectors',inputs['finite']);ck(ds+' FP64 Top10 spot checks',all(v['top10_overlap']==10 for v in inputs['gt']['fp64_audit']),inputs['gt']['fp64_audit'])
  ck(ds+' spectra descending',np.isfinite(pp['eigenvalues']).all() and (np.diff(pp['eigenvalues'])<=0).all())
  mp=dest/'NATIVE_QUERY_MEMORY.json'
  ck(ds+' native retained allocation and peak inventory',mp.exists())
  if mp.exists():
   mr=read(mp)['rows'];ck(ds+' native memory complete',len(mr)==len(TCS) and all(r['all_retained_native_bytes']==r['index_bytes']+r['retained_workspace_bytes'] and r['nvml_samples']>0 for r in mr))
  from .history import pareto
  for name in {r['config_id'] for r in rows}:
   front=pareto([r for r in rows if r['config_id']==name]);ck(ds+' strict Pareto '+name,all(a['recall']<b['recall'] and a['qps']>b['qps'] for a,b in zip(front,front[1:])))
  cases=[r for r in csv.DictReader((OUT/'LOW_HIGH_MEMORY_CASES.csv').open()) if r['dataset']==ds]
  cap=read(dest/'NATIVE_ERROR_REFERENCE.json')['resident_bytes']
  for case in cases:
   for label,high in [('low',False),('high',True)]:
    exists=any(r['family']=='A' and r['recall']>=float(case['target']) and (r['resident_bytes']>cap)==high for r in rows)
    ck(ds+' all-curve memory reachability '+label+' '+case['target'],(case[label+'_memory_reachable']=='True')==exists)
  uuids=set()
  for tc in TCS:
   raw=read(dest/'curves'/f'tc{tc}'/'RAW.json')
   for r in [r for r in rows if r['top_c']==tc]:
    a=[v for v in raw if v['point_id']==r['point_id']];sec=[v['seconds'] for v in a];uuids.update(v['gpu_uuid'] for v in a)
    ck(ds+' raw '+r['point_id'],len(a)==10 and len({(v['round'],v['direction']) for v in a})==10 and min(sec)>0 and np.isfinite(sec).all() and abs(inputs['nquery']/np.median(sec)-r['qps'])<1e-6)
    ck(ds+' recall '+r['point_id'],0<=r['recall']<=1 and abs(np.mean([v['recall'] for v in a])-r['recall'])<1e-12)
    hits=[np.load(dest/'curves'/f'tc{tc}'/'PER_QUERY_HITS'/(r['point_id']+f'_{v["round"]}_{v["direction"]}.npz'))['hits'] for v in a]
    ck(ds+' hit counts '+r['point_id'],all(h.shape==(inputs['nquery'],) and h.min()>=0 and h.max()<=10 for h in hits) and abs(np.mean(hits)/10-r['recall'])<1e-12)
    if r['family'] in ['A','B']:
     ck(ds+' storage and width '+r['point_id'],r['resident_bytes']==sum(r['inventory'].values()) and r['average_bits']==sum(b*d for b,d in zip(r['bits'],r['dims']))/inputs['d'])
     qa=np.load(dest/'curves'/f'tc{tc}'/(r['point_id']+'_quality.npz'));ck(ds+' recall loss ordering '+r['point_id'],(qa['hits']<=qa['coverage']).all() and (qa['coverage']<=qa['route']).all())
  wp=dest/'WINNER_LOCK.json';w=read(wp);ck(ds+' winner immutable hash',sha(wp)==(dest/'WINNER_LOCK.sha256').read_text().strip() and w['source_sha256']==sha(dest/'CURVE_RESULTS.json'))
  paired=read(dest/'paired/RAW.json');uuids.update(r['gpu_uuid'] for r in paired)
  ck(ds+' same exclusive GPU across comparisons',len(uuids)==1,sorted(uuids));ck(ds+' retest after lock',min(r['timestamp'] for r in paired)>=w['locked_at'])
  for key in w['points']:ck(ds+' complete independent retest '+key,len([x for x in paired if x['point_id']==key])==10)
 ck('All 1297 curve points present',total==1297,total)
 download=read(OUT/'DBPEDIA_DOWNLOAD.json');spec=read(OUT/'DBPEDIA_SOURCE_LOCK.json');ck('All DBpedia shards verified',len(download)==26 and sum(x['rows'] for x in download)==1000000 and all(x['sha256']==y['lfs']['oid'] for x,y in zip(download,spec['files'])))
 for x in download:ck('DBpedia source ID provenance '+x['path'],sha(x['source_ids'])==x['source_ids_sha256'])
 ready=read(OUT/'DBPEDIA_DATA_READY.json');ck('DBpedia source memmap SHA256',sha(ready['source'])==ready['sha256'])
 own=[]
 import pynvml as nv
 nv.nvmlInit()
 for i in range(nv.nvmlDeviceGetCount()):
  for p in nv.nvmlDeviceGetComputeRunningProcesses(nv.nvmlDeviceGetHandleByIndex(i)):
   cmd=Path('/proc')/str(p.pid)/'cmdline'
   if cmd.exists() and b'baseline.stpq.p4_mode_a' in cmd.read_bytes():own.append(p.pid)
 ck('P4 GPU processes released',not own,own)
 for p in CODE.glob('*.py'):ast.parse(p.read_text())
 result=dict(status='PASS' if all(x['status']=='PASS' for x in checks) else 'FAIL',checks=checks,start_commit=start['commit'],finished=time.time(),code_sha256={str(p.relative_to(ROOT)):sha(p) for p in CODE.rglob('*') if p.suffix in ['.py','.cu','.cpp']},dataset_curve_points=total,cleanup_old_files=[],disk_after={p:shutil.disk_usage(p).free for p in ['/home/lwx','/tmp']},method_quality_separate=True)
 dump(OUT/'AUDIT.json',result);print(result['status'],len(checks),[x for x in checks if x['status']=='FAIL'])
if __name__=='__main__':main()
