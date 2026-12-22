"""Final reproducibility, coverage, protection, and resource audit."""
from .common import *
import subprocess,shutil,math
def main():
 checks=[]
 def check(name,ok,detail=None):checks.append(dict(check=name,status='PASS' if ok else 'FAIL',detail=detail))
 start=read(OUT/'PREFLIGHT.json');locked=lock();all_lock=read(OUT/'ALL_SELECTIONS_LOCK.json')
 check('branch_main',subprocess.check_output(['git','branch','--show-current'],text=True).strip()=='main')
 changes=[p for p,h in start['protected'].items() if not Path(p).exists() or sha(p)!=h];check('historical_files_unchanged',not changes,changes)
 check('unrelated_tracked_modifications_preserved',subprocess.check_output(['git','status','--short','--untracked-files=no'],text=True)==start['status_start'])
 check('aggregate_selection_lock_sha',sha(OUT/'ALL_SELECTIONS_LOCK.json')==(OUT/'ALL_SELECTIONS_LOCK.sha256').read_text().strip())
 check('arithmetic_tests',read(OUT/'UNIT_TESTS.json')['integer_allocation']=='PASS')
 check('cuda_smoke',read(OUT/'SMOKE_TEST.json')['status']=='PASS')
 native_lock=read(ROOT/'V100/stpq/fixed_cuvs_partition_ablation/SOURCE_LOCK.json')
 check('native_library_unchanged',sha(ROOT/'.cache/stpq/fixed_cuvs_partition_ablation/libfixed.so')==native_lock['binary_sha'])
 for ds in DATASETS:
  folder=OUT/ds;inp=locked['inputs'][ds];meta=inp['meta'];sl=read(folder/'selection/SELECTION_LOCK.json');fa=read(folder/'FORMAL_INPUT_AUDIT.json');la=read(OUT/'logs'/('worker_dataset_'+ds+'_LAUNCH.json'))
  check(ds+'_selection_precedes_formal_launch',sl['time']<=all_lock['time']<la['time']<=fa['first_formal_read'])
  check(ds+'_selector_computation_unchanged',all(sha(CODE/name)==sl['code_sha256'][name] for name in ['calibrate.py','common.py','prefix.cu','bindings.cpp']))
  access=read(folder/'selection/FILE_ACCESS_AUDIT.json');check(ds+'_no_formal_selection_reads',access['formal_query_reads']==access['formal_gt_reads']==access['historical_results_reads']==0)
  check(ds+'_partition_hash',sha(inp['partition'])==inp['partition_sha256']);check(ds+'_pca_hash',sha(inp['pca'])==inp['pca_sha256'])
  with np.load(inp['partition']) as z:
   if 'centers_hash' in inp:check(ds+'_native_centers_labels',ah(z['centers'])==inp['centers_hash'] and ah(z['labels'])==inp['labels_hash'])
  for cap,v in sl['decisions'].items():
   recomputed=decide(meta,sl['main']['coverage'],meta['cap_bytes']*int(cap)//100);check(ds+'_'+cap+'_choice_reproduction',recomputed==v)
   if v['selected']:
    c=v['selected'];check(ds+'_'+cap+'_storage_and_shape',supported(c['dims']) and c['resident_bytes']==resident(meta,c['dims']) and c['resident_bytes']<=meta['cap_bytes']*int(cap)//100)
  complete=read(folder/'COMPLETE.json');check(ds+'_grid_complete',complete['status']=='PASS' and complete['points']==complete['expected'])
  rows=read(folder/'CURVE_RESULTS.json');check(ds+'_unique_points',len(rows)==len(set(r['point_id'] for r in rows)))
  check(ds+'_finite_curves',all(np.isfinite(r['qps']) and r['qps']>0 and np.isfinite(r['recall']) and 0<=r['recall']<=1 for r in rows))
  aa=[r for r in rows if r['family']=='A']
  check(ds+'_template_storage_identity',all(r['bits']==[16,8,4] and r['resident_bytes']==resident(meta,r['dims']) and 'code0' not in r.get('inventory',r.get('resident_inventory',{})) for r in aa))
  source_checks=[]
  for path in {r['source_file'] for r in aa if r.get('source')=='archived' and r.get('source_file','').endswith('CURVE_RESULTS.json')}:
   original=read(path)
   for r in [x for x in aa if x.get('source_file')==path]:
    candidates=[x for x in original if x.get('family')=='A' and x.get('bits')==[16,8,4] and x.get('dims')==r['dims'] and x['top_c']==r['top_c'] and x['R']==r['R']]
    source_checks.append(len(candidates)==1 and candidates[0]['recall']==r['recall'] and candidates[0]['qps']==r['qps'])
  check(ds+'_historical_template_source_values',all(source_checks))
  wins=read(folder/'WINNER_LOCK.json');raw=read(folder/'paired/RAW.json');check(ds+'_winner_lock_hash',sha(folder/'WINNER_LOCK.json')==(folder/'WINNER_LOCK.sha256').read_text().strip())
  check(ds+'_independent_retest_time',all(r['time']>wins['time'] for r in raw))
  for key in wins['points']:
   rr=[r for r in raw if r['point_id']==key];check(ds+'_'+key+'_ten_paired_groups',len(rr)==10 and len({(r['round'],r['direction']) for r in rr})==10)
  check(ds+'_same_gpu_retest',len({r['gpu_uuid'] for r in raw})==1)
  diag=read(folder/'diagnostics/COMPLETE.json');check(ds+'_prefix_coverage_alignment',diag['status']=='PASS' and diag['max_abs_coverage_difference_pp']<=.05)
  cost=read(folder/'cost/COMPLETE.json');check(ds+'_cost_completed',cost['status']=='PASS')
  if any(v['selected'] for v in sl['decisions'].values()):
   prep=read(folder/'cost/PURE_PREPARATION_COST.json');pr=prep['rows']
   check(ds+'_pure_preparation',len(pr)==6 and {r['trial'] for r in pr}==set(range(-1,5)) and all(not r['includes_quantization'] and r['prediction_max_l2_gap']<=1e-4 for r in pr))
   check(ds+'_pure_preparation_same_gpu',all(r['gpu_uuid']==complete['gpu_uuid'] for r in pr))
  trials=[r for r in read(folder/'cost/TRIALS.json') if r['trial']>=0]
  for name in set(r.get('config_id') for r in trials):
   rr=[r for r in trials if r.get('config_id')==name]
   for path in set(r['path'] for r in rr):check(ds+'_'+str(name)+'_'+path+'_five_cost_repeats',len([r for r in rr if r['path']==path])==5)
  for name,r in read(folder/'QUERY_PATH_AUDIT.json').items():check(ds+'_'+name+'_shared_query_path',r['ids_equal'] and r['shared_query_function'] and r['resident_actual']==r['resident_model'])
  strict=read(folder/'diagnostics/STRICT_GT_AUDIT.json');check(ds+'_strict_gt_diagnostic_audited',strict['identical_ids'] or (folder/'diagnostics/GLOBAL_GT_DIAGNOSTIC_TIE_SAFE.csv').exists(),strict)
  # Strict Pareto audit independent of plotting internals.
  from .plot import frontier
  for name in set(r['config_id'] for r in rows):
   p=frontier([r for r in rows if r['config_id']==name]);check(ds+'_'+name+'_strict_frontier',all(p[j][0]<p[j+1][0] and p[j][1]>p[j+1][1] for j in range(len(p)-1)))
 # Host PID/command check: do not terminate any process, including foreign jobs.
 running=[]
 for p in (OUT/'logs').glob('*_LAUNCH.json'):
  a=read(p)
  try:
   cmd=(Path('/proc')/str(a['pid'])/'cmdline').read_bytes().decode().split('\0')
   if any('baseline.stpq.p5_lite.' in v for v in cmd):running.append(dict(pid=a['pid'],cmd=cmd))
  except (FileNotFoundError,ProcessLookupError,PermissionError):pass
 check('experiment_workers_released',not running,running)
 source={str(p.relative_to(ROOT)):sha(p) for p in CODE.rglob('*') if p.is_file() and '__pycache__' not in p.parts}
 cleanup=read(OUT/'disk/SEMANTIC_CLEANUP.json');check('cleanup_authorized_scope_only',all('/.cache/semantic_dedup_incremental/' in r['path'] for r in cleanup['files'] if r['deleted']) and not cleanup['other_proposed_files_deleted'])
 images={p.name:dict(bytes=p.stat().st_size,sha256=sha(p)) for p in (OUT/'figures').iterdir() if p.suffix in ['.png','.pdf']}
 check('four_png_and_four_pdf',len(images)==8)
 method=list(csv.DictReader((OUT/'SELECTION_SUMMARY.csv').open()))
 dump(OUT/'STATUS.json',dict(updated=time.time(),execution_status='PASS' if all(c['status']=='PASS' for c in checks) else 'FAIL',
      method_decisions=method,all_five_datasets_stably_pass=all(r['method_status']=='PASS' for r in method),
      workers_released=not running,pure_partition_cost_status='MEASURED_SEPARATELY_COMPONENT_SUM_NOT_END_TO_END',
      recoveries=['DEEP 102 historical identity collisions; full corrected retest and costs on GPU0.',
                  'Cohere 9 historical identity collisions; same-GPU resume and missing-point measurement.',
                  'GIST 13 native zero-score points corrected; native curve and paired retest repeated.',
                  'GIST independent pseudo-GT tie-safe diagnostic corrected; selection unchanged.']))
 dump(OUT/'AUDIT.json',dict(git_start=locked['git_start'],git_current=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),finished=time.time(),execution_status='PASS' if all(c['status']=='PASS' for c in checks) else 'FAIL',checks=checks,source_sha256=source,experiment_lock_sha256=sha(OUT/'EXPERIMENT_LOCK.json'),selection_lock_sha256=sha(OUT/'ALL_SELECTIONS_LOCK.json'),images=images,disk_free_bytes={str(p):shutil.disk_usage(p).free for p in [ROOT,Path('/tmp')]},limitations=['Native exporter includes encoding; pure fit/predict and PCA measured with independent wrapper. Full build totals are component sums, not one end-to-end measurement.','Finite Oracle is locked from compatible historical curves plus newly measured missing points; all final speed ratios use P5 paired retests.'],initial_failed_attempts=['First smoke failed before kernel launch because CUDA_HOME was initialized after extension import; launcher environment fixed and full smoke passed.']))
 print('Audit',sum(c['status']=='PASS' for c in checks),'/',len(checks));print([c for c in checks if c['status']!='PASS'])
if __name__=='__main__':main()
