"""Evidence audit: completeness, protected files, actual byte and timing records."""
from .common import *
from .protocol import grid
import math

def main():
 checks=[]
 def check(name,value,detail=None):checks.append(dict(check=name,status='PASS' if value else 'FAIL',detail=detail))
 spec=lock();start=read(OUT/'START_STATE.json');check('P2 starting commit',start['commit']=='cb82b6ff1dbf5f1e24b1b7ef7d453fe66d9af3fb')
 changed=[p for p,h in start['protected'].items() if not (ROOT/p).exists() or sha(ROOT/p)!=h]
 check('Frozen production/history/user changes preserved',not changed,changed)
 current_status=subprocess.check_output(['git','status','--porcelain=v1','-uno'],text=True)
 current_status=''.join(line for line in current_status.splitlines(keepends=True)
  if not line[3:].startswith(('baseline/stpq/p3_template_tradeoff/','V100/stpq/p3_template_tradeoff/')))
 check('Preexisting tracked modifications preserved',current_status==start['status'])
 rows=read(OUT/'CURVE_RESULTS.json');check('All 601 legal LAION points',len(rows)==601)
 seen=set();devices=set();quality={r['config_id']:r for r in read(OUT/'QUALITY.json').values()}
 for row in rows:
  key=(row['config_id'],row['top_c'],row['R']);check('Unique point '+str(key),key not in seen);seen.add(key)
  check('Finite measured values '+row['point_id'],all(math.isfinite(row[k]) for k in ['qps','seconds','recall','resident_mib']))
  check('Recall range '+row['point_id'],0<=row['recall']<=1)
  if row['coverage'] is not None:
   check('Loss identity '+row['point_id'],row['recall']<=row['coverage']+1e-12<=row['route_coverage']+1e-12)
  raw=read(OUT/'curves'/f'tc{row["top_c"]}'/'RAW.json');v=[x for x in raw if x['point_id']==row['point_id']]
  check('Ten complete groups '+row['point_id'],len(v)==10 and len({(x['round'],x['direction']) for x in v})==10)
  check('Raw QPS recomputation '+row['point_id'],abs(row['qps']-10000/np.median([x['seconds'] for x in v]))<1e-7)
  devices.update(x['gpu_uuid'] for x in v)
 check('Same physical exclusive GPU for LAION',len(devices)==1,list(devices))
 for name,r in quality.items():
  check('Actual storage '+name,r['resident_bytes']==sum(r['inventory'].values()))
  check('Orthogonality '+name,r['orthogonality']<1e-5)
  check('Payload '+name,r['average_bits']==sum(b*d for b,d in zip(r['bits'],r['dims']))/512)
 smoke=read(OUT/'SMOKE.json');check('23 CUDA smoke shapes',smoke['status']=='PASS' and len(smoke['cases'])==23)
 independent=read(OUT/'SMOKE_INDEPENDENT.json')
 check('Independent exhaustive LAION candidate and final sets',len(independent['cases'])==23 and all(c['independent_top_R_candidate_set'] and c['independent_final_ids'] for c in independent['cases']))
 pair=read(OUT/'paired/RAW.json');wl=read(OUT/'WINNER_LOCK.json')
 check('Winner lock hash',sha(OUT/'WINNER_LOCK.json')==(OUT/'WINNER_LOCK.sha256').read_text().strip())
 check('Independent retest after winner lock',min(x['timestamp'] for x in pair)>wl['locked_at'])
 check('Complete independent retest',len(pair)==10*len(wl['points']))
 check('Same card in retest',{x['gpu_uuid'] for x in pair}==devices)
 for name in ['EXPERIMENT_LOCK','WINNER_LOCK']:
  check(name+' immutable hash',sha(OUT/(name+'.json'))==(OUT/(name+'.sha256')).read_text().strip())
 process_memory=read(OUT/'PROCESS_QUERY_MEMORY.json')
 check('Independent NVML diagnostics complete',(OUT/'PROCESS_MEMORY_COMPLETE.json').exists())
 for p in (OUT/'inputs').rglob('TEST_INPUTS.json'):
  h=read(p);check('Post-lock formal data '+str(p),h['read_time']>spec['locked_at'])
 b3=quality.get('B3');check('B3 production Recall reproduction',b3 is not None and abs(b3['recall']-.95834)*100<=.01)
 check('B3 production storage reproduction',b3 is not None and b3['resident_bytes']==540002500)
 with (OUT/'PARETO.csv').open() as f:front=list(csv.DictReader(f))
 for name in {r['config_id'] for r in front}:
  rr=[r for r in front if r['config_id']==name]
  check('Strict observed Pareto '+name,all(float(b['recall'])>float(a['recall']) and float(b['qps'])<float(a['qps']) for a,b in zip(rr,rr[1:])))
 figures=['QPS_RECALL','MEMORY_RECALL','TARGET_QPS','MAXIMUM_RECALL']
 for f in figures:
  for ext in ['png','pdf']:check('Figure '+f+'.'+ext,(OUT/'figures'/(f+'.'+ext)).exists())
 for ds,expected_points in [('OPENAI',338),('DEEP',24)]:
  folder=OUT/ds
  complete=read(folder/'COMPLETE.json');child=read(folder/'AUDIT.json')
  check(ds+' complete supplementary grid',complete['points']==expected_points and child['execution_status']=='PASS')
  independent=read(folder/'SMOKE_INDEPENDENT.json')
  check(ds+' independent exhaustive CUDA reference',len(independent['cases'])==(8 if ds=='OPENAI' else 2) and all(c['independent_top_R_candidate_set'] and c['independent_final_ids'] for c in independent['cases']))
  diagnostic=read(folder/'POINT_DIAGNOSTICS.json')['rows']
  expected_diagnostics=312 if ds=='OPENAI' else 16
  check(ds+' all point workspace/coverage diagnostics',len(diagnostic)==expected_diagnostics)
  check(ds+' diagnostic loss inequalities',all(d['recall']<=d['coverage']+1e-12<=d['route_coverage']+1e-12 for d in diagnostic))
  check(ds+' lock immutable',sha(folder/'EXPERIMENT_LOCK.json')==(folder/'EXPERIMENT_LOCK.sha256').read_text().strip())
  manifest=read(folder/'EXPERIMENT_LOCK.json')['inputs']
  for p in (folder/'inputs').rglob('TEST_INPUTS.json'):
   actual=read(p)
   for key in ['base_sha256','query_sha256','gt_sha256','centers_sha256','labels_sha256','pca_sha256']:
    check(ds+' frozen '+key,actual.get(key)==manifest.get(key))
   check(ds+' post-lock query read',actual['read_time']>read(folder/'EXPERIMENT_LOCK.json')['locked_at'])
  for ext in ['png','pdf']:check(ds+' curve '+ext,(folder/'figures'/('QPS_RECALL.'+ext)).exists())
 foreign_own=[]
 try:
  import pynvml as nv
  nv.nvmlInit()
  for i in range(nv.nvmlDeviceGetCount()):
   for p in nv.nvmlDeviceGetComputeRunningProcesses(nv.nvmlDeviceGetHandleByIndex(i)):
    cmd=Path('/proc',str(p.pid),'cmdline')
    if cmd.exists() and b'baseline.stpq.p3_template_tradeoff.' in cmd.read_bytes():foreign_own.append(p.pid)
  check('All P3 GPU workers released',not foreign_own,foreign_own)
 except Exception as e:check('GPU release check available',False,repr(e))
 result=dict(execution_status='PASS' if all(c['status']=='PASS' for c in checks) else 'FAIL',checks=checks,
  start_commit=start['commit'],code_sha256={str(p.relative_to(ROOT)):sha(p) for p in HERE.rglob('*') if p.suffix in ['.py','.cu','.cpp']},
  input_lock_sha256=sha(OUT/'EXPERIMENT_LOCK.json'),finished=time.time(),failures=[c for c in checks if c['status']=='FAIL'])
 dump(OUT/'AUDIT.json',result);print(result['execution_status'],len(checks),result['failures'])

if __name__=='__main__':main()
