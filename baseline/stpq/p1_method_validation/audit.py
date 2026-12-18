"""Final artifact, numerical, access and protected-file audit."""
import os,subprocess
from .common import *
from .allocator import select_pool,constants
from .statistics import csvread

def main():
 lock();checks=[]
 def check(name,condition,detail=None):checks.append(dict(check=name,status='PASS' if condition else 'FAIL',detail=detail))
 old=read(OUT/'PROTECTED_BEFORE.json');changed=[p for p,h in old.items() if not (ROOT/p).exists() or sha(ROOT/p)!=h];check('Frozen production/history files unchanged',not changed,changed)
 c=constants();prior=read(ROOT/'V100/stpq/p2a_validation/allocator/SELECTION_LOCK.json')['constants'];check('Historical Gaussian constants identical',all(c[int(k)]==v for k,v in prior.items()))
 for ds,expected in [('LAION',2),('COHERE',117),('GIST',153)]:
  root=OUT/('p1_1' if ds=='LAION' else 'p1_2')/ds;rows=csvread(root/'BENCH_RESULTS.csv');check(ds+' formal grid complete',len(rows)==expected,len(rows));check(ds+' formal timings finite',all(np.isfinite(float(r['qps'])) and float(r['qps'])>0 and 0<=float(r['recall'])<=1 and int(r['groups'])==10 for r in rows))
  quality=read(root/'QUALITY.json')
  for r in quality:
   name=ds+'/'+r['config_id'];check(name+' code rate',sum(w*b for w,b in zip(r['dims'],r['bits']))<=8*sum(r['dims']))
   if 'cuda_recall' not in r:continue
   check(name+' actual storage cap',r['resident_mib']<=r['resident_cap_mib']+1e-9);check(name+' CUDA/offline numerical agreement',r['execution_pass'],r['cuda_modes']);check(name+' final <= candidate coverage',r['cuda_recall']<=r['cuda_coverage']+1e-12)
  inp=read(OUT/'inputs'/ds/'BASE_INPUTS.json');manifest=read(ROOT/'.cache/stpq/equal_bit_offline'/ds/'pca_manifest.json');check(ds+' frozen PCA SHA256',inp['pca_sha256']==manifest['file_sha256'])
 for ds in DATASETS:
  root=OUT/'p1_3'/ds;sel=root/'SELECTION_LOCK.json';check(ds+' selection hash',sha(sel)==sel.with_suffix('.sha256').read_text().strip());cl=read(root/'CANDIDATE_LOCK.json');allrows,pool,top1,baselines,oracle,targets=select_pool(cl['meta']);pool2=select_pool(cl['meta'])[1];check(ds+' deterministic base candidate generation',pool==pool2==cl['candidates']);access=read(root/'FILE_ACCESS_AUDIT.json');check(ds+' no formal query/GT selection access',access['formal_query_or_gt_read'] is False and len(access['blocked'])==1,access['blocked'])
  z=np.load(CACHE/ds/'pseudo_neighbors.npz');ids=z['ids'];g=z['neighbors'];check(ds+' pseudo self-exclusion',not bool((g==ids[:,None]).any()));check(ds+' pseudo GT unique/valid',bool(np.all(np.diff(np.sort(g,axis=1),axis=1)>0)) and g.min()>=0 and g.max()<cl['meta']['n'])
  rows=read(root/'ORACLE_RESULTS.json');check(ds+' oracle union complete',{r['shape_id'] for r in rows}=={r['shape_id'] for r in cl['oracle']});check(ds+' oracle finite',all(np.isfinite(r['qps']) and np.isfinite(r['neighbor_rmse']) for r in rows));raw=read(root/'ORACLE_TIMING_RAW.json');check(ds+' oracle paired groups',all(sum(v['config_id']==r['shape_id'] for v in raw)==10 for r in rows))
  for r in rows:check(ds+'/'+r['shape_id']+' cap and shape',r['resident_mib']*2**20<=cl['meta']['cap_bytes']+1 and r['stage1_dim']<=256 and sum(w*b for w,b in zip(r['dims'],r['bits']))<=8*sum(r['dims']))
  lodo=read(root/'LODO_INDEPENDENT_VALIDATION.json');ll=read(OUT/'p1_3/LODO_LOCK.json');check(ds+' independent LODO chronology',not lodo['read_test'] or lodo['test_read_started']>ll['locked_at'])
  reference=read(root/'FORMAL_REFERENCE.json');check(ds+' test reads after selection lock',reference['selection_sha256']==sha(sel) and reference['test_read_after_selection'])
 check('Original attribution factorial complete',len(csvread(OUT/'p1_4/RESULTS.csv'))==16)
 check('Stage-isolated bias factorial complete',len(csvread(OUT/'p1_4/STAGE_ISOLATED_BIAS.csv'))==16)
 check('Packed CUDA smoke tests',read(OUT/'SMOKE.json')['status']=='PASS')
 for ds in PRIMARY:check(ds+' standalone decoding FP16 identical',all(r['bitwise_equal_fp16'] for r in read(OUT/'diagnostics'/ds/'STANDALONE_DECODE.json')))
 for name in ['LAION_TWO_VS_THREE','CROSS_TEMPLATE_RECALL_QPS','ALLOCATOR_GENERALIZATION','RECONSTRUCTION_VS_IP_ERROR','ROTATION_BIAS_ABLATION','CALIBRATION_BUILD_OVERHEAD']:
  check(name+' PNG/PDF exists',all((OUT/'figures'/(name+'.'+ext)).exists() for ext in ['png','pdf']))
 for ds in ['COHERE','GIST']:
  from .plot import pareto
  rr=csvread(OUT/'p1_2'/ds/'BENCH_RESULTS.csv')
  for name in ['A1','A2','B1']:
   p=pareto([r for r in rr if r['config_id']==name]);rec=np.array([float(r['recall']) for r in p]);qps=np.array([float(r['qps']) for r in p]);check(ds+'/'+name+' strict Pareto',bool((np.diff(rec)>0).all() and (np.diff(qps)<0).all()))
 import pynvml as nv
 nv.nvmlInit();own={read(p)['pid'] for p in (OUT/'launches').glob('*.json')};remaining=[]
 for i in range(nv.nvmlDeviceGetCount()):
  h=nv.nvmlDeviceGetHandleByIndex(i)
  remaining.extend([dict(pid=p.pid,gpu_uuid=nv.nvmlDeviceGetUUID(h)) for p in nv.nvmlDeviceGetComputeRunningProcesses(h) if p.pid in own])
 check('All experiment GPU processes released',not remaining,remaining)
 source={str(p.relative_to(ROOT)):sha(p) for p in HERE.rglob('*') if p.is_file() and p.suffix in ['.py','.cu','.cpp','.md','.sh']}
 result=dict(status='PASS' if all(c['status']=='PASS' for c in checks) else 'FAIL',start_commit=read(OUT/'EXPERIMENT_LOCK.json')['start_commit'],experiment_lock_sha256=sha(OUT/'EXPERIMENT_LOCK.json'),source_sha256=source,checks=checks,protected_file_count=len(old),worker_status={p.stem:read(p) for p in (OUT/'worker_status').glob('*.json')},inputs={p.parent.name:read(p) for p in (OUT/'inputs').glob('*/TEST_INPUTS.json')},recoveries=read(OUT/'RECOVERY_LOG.json'),completed=time.time(),historical_files_modified=False if not changed else changed,method_failures_are_retained=True)
 dump(OUT/'AUDIT.json',result);print(result['status']);print([c for c in checks if c['status']!='PASS']);assert result['status']=='PASS'
if __name__=='__main__':main()
