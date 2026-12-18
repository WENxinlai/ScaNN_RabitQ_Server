"""Post-selection diagnostics, measured speed ratios and explicit failure taxonomy."""
from .common import *
from .statistics import csvread,ratio_ci,hit_ci

def timing(root,tc,name,r=None):
 folder=f'tc{tc}' if r is None else f'tc{tc}_r{r}'
 rows=[z for z in read(root/folder/'RAW.json') if z['name']==name]
 return [z['seconds'] for z in sorted(rows,key=lambda z:(z['round'],z['direction']))]

def main():
 systems=[];builds=[];losses=[];stages=[]
 for ds in PRIMARY:
  root=OUT/'p2_3'/ds;rows=csvread(root/'RESULTS.csv');target=FP16[ds]-.002
  native=[r for r in rows if r['name']=='native_cuvs_individual' and float(r['recall'])>=target]
  nb=max(native,key=lambda r:float(r['qps'])) if native else None
  for name in sorted({r['name'] for r in rows}):
   eligible=[r for r in rows if r['name']==name and float(r['recall'])>=target]
   best=max(eligible,key=lambda r:float(r['qps'])) if eligible else None
   ci=ratio_ci(timing(root,int(nb['top_c']),nb['name']),timing(root,int(best['top_c']),name)) if nb and best else None
   observed=[z['recall'] for z in read(root/f"tc{best['top_c']}"/'RAW.json') if z['name']==name] if best else []
   systems.append(dict(dataset=ds,method=name,recall_min=min(observed) if observed else None,recall_max=max(observed) if observed else None,all_repeats_above_target=bool(observed and min(observed)>=target),absolute_target=target,status='PASS' if best else 'INFEASIBLE',top_c=None if not best else best['top_c'],recall=None if not best else best['recall'],qps=None if not best else best['qps'],speed_vs_native=None if not ci else ci['ratio'],speed_ci95=None if not ci else ci['ci95'],native_top_c=None if not nb else nb['top_c'],scope='Both observed recalls reach fixed target; no interpolation; not necessarily same recall'))
  for name,q in read(root/'QUALITY.json').items():
   cap=q['cap_bytes'];part=q['pca']['partition'];builds.append(dict(dataset=ds,partition=name,partition_s=part.get('times',{}).get('total_partition_time'),partition_train_s=part.get('times',{}).get('train_time'),partition_final_layout_s=part.get('times',{}).get('final_assign_and_layout_s'),partition_incremental_peak_mib=None if 'incremental_peak_bytes' not in part else part['incremental_peak_bytes']/2**20,pca_s=q['pca']['pca_s'],encoding_layout_s=q['encoding_s'],fp16_build_s=q['fp16_build_s'],resident_mib=q['resident_bytes']/2**20,native_resident_mib=cap/2**20,resident_ratio=q['resident_bytes']/cap,torch_peak_mib=q['torch_peak_mib'],worker_nvml_peak_mib=read(OUT/'worker_status'/f'partition_{ds}.json')['nvml_peak_mib'],peak_scope='Worker peak includes both partitions, references and quality diagnostics; not isolated single-index build peak',E1=q['E1'],spectral_trace=sum(q['spectrum']),native_reference_supported=q['native_rmse'] is not None))
   losses.append(dict(dataset=ds,partition=name,route_coverage=q['route_coverage'],coverage=q['coverage'],recall=q['recall'],route_loss_pp=(1-q['route_coverage'])*100,stage1_loss_pp=(q['route_coverage']-q['coverage'])*100,stage2_loss_pp=(q['coverage']-q['recall'])*100,fp16_loss_pp=q['loss_pp']))
  for name,s in read(root/'STAGES.json').items():stages.append(dict(dataset=ds,method=name,**s['median_ms']))
 write_csv(OUT/'p2_3/SYSTEM_TARGET_COMPARISON.csv',systems);write_csv(OUT/'p2_3/BUILD_MEMORY_COMPARISON.csv',builds);write_csv(OUT/'p2_3/LOSS_DECOMPOSITION.csv',losses);write_csv(OUT/'p2_3/STAGE_BREAKDOWN.csv',stages)
 gist=read(OUT/'p2_2/GIST/RESULTS.json');explore=[]
 for target in [.912,.94,.95]:
  for name in ['A1','A2']:
   ok=[r for r in gist if r['config_id']==name and r['recall']>=target and r['neighbor_ratio']<=1]
   best=max(ok,key=lambda r:r['qps']) if ok else None
   explore.append(dict(target=target,config=name,status='PASS' if best else 'INFEASIBLE',top_c=None if not best else best['top_c'],R=None if not best else best['R'],recall=None if not best else best['recall'],qps=None if not best else best['qps'],same_budget_fp16_loss_pp=None if not best else best['loss_pp']))
 write_csv(OUT/'p2_2/GIST_EXPLORATORY_TARGETS.csv',explore)
 quality_ci=[]
 for ds in PRIMARY+['DEEP','OPENAI']:
  root=OUT/('p2_4' if ds in ['DEEP','OPENAI'] else 'p2_2')/ds
  hits=np.load(root/'PER_QUERY_HITS.npz')
  for r in read(root/'RESULTS.json'):
   a=hits[f"{r['config_id']}_tc{r['top_c']}_r{r['R']}"];b=hits[f"fp16_tc{r['top_c']}"]
   quality_ci.append(dict(dataset=ds,config_id=r['config_id'],top_c=r['top_c'],R=r['R'],**hit_ci(a,b),scope='CUDA recall minus same-budget Full FP16, paired query bootstrap 2000'))
 write_csv(OUT/'PAIRED_QUALITY_CI.csv',quality_ci)
 # Conditions are diagnostics only, not new selection rules.
 diagnostics=[];historical=[];costs=[]
 for ds in DATASETS:
  root=OUT/'p2_1'/ds;oracle={r['shape_id']:r for r in read(root/'ORACLE_RESULTS.json')};pool=read(root/'CANDIDATE_LOCK.json')['shortlist'];pkeys={r['shape_id'] for r in pool};good=[r for r in oracle.values() if r['quality_pass']]
  for sel in read(root/'SELECTION_LOCK.json')['selections']:
   if sel['method']!='A4_Hybrid':continue
   selected=oracle.get(sel['selected']);seed=sel['seed'];records=read(root/f'seed{seed}/RECORDS.json') if pool else [];encoded={r['shape_id'] for r in records};maxn=[r for r in records if r['count']==2048]
   reasons=[]
   if not pool:reasons.append('NO_LEGAL_TEMPLATE')
   if good:
    fastest=max(good,key=lambda r:r['qps'])
    if fastest['shape_id'] not in pkeys:reasons.append('FASTEST_ORACLE_NOT_IN_POOL')
    elif fastest['shape_id'] not in encoded:reasons.append('FASTEST_POOL_NOT_FULL_ENCODED')
   if good and not any(r['shape_id'] in pkeys for r in good):reasons.append('CANDIDATE_GENERATION_MISS')
   if any(r['quality_pass'] for r in oracle.values() if r['shape_id'] in pkeys) and not any(r['quality_pass'] for r in oracle.values() if r['shape_id'] in encoded):reasons.append('SAMPLED_SCREEN_MISS')
   if sel['selected'] is None and encoded:
    if any(r['point_pass'] for r in maxn) and sel['rule']!='point':reasons.append('CONFIDENCE_REJECTION')
    else:reasons.append('BASE_CALIBRATION_QUALITY_REJECTION')
   if selected and not selected['quality_pass']:reasons.append('BASE_TO_TEST_FALSE_RELEASE')
   if selected and selected['quality_pass'] and good and selected['qps']<.95*max(r['qps'] for r in good):reasons.append('ORACLE_PERFORMANCE_REGRET')
   diagnostics.append(dict(dataset=ds,seed=seed,rule=sel['rule'],selected=sel['selected'],causes=';'.join(reasons) or 'NO_IDENTIFIED_FAILURE',full_encoded=len(encoded)))
  old=ROOT/'V100/stpq/p1_method_validation/p1_3'/ds/'ORACLE_RESULTS.json';historical.append(dict(dataset=ds,path=str(old),sha256=sha(old),scope='P1 historical oracle; separate from new same-card P2 oracle and A3 rerun'))
  fresh=root/'cost_remeasure/FRESH_BUILD.json'
  if fresh.exists():
   f=read(fresh)
   for m in ['A4_Hybrid','A4_Sample']:
    r=read(root/'cost_remeasure'/m/'RESULT.json');costs.append(dict(dataset=ds,method=m,cached_pca_wall_s=r['wall_s'],fresh_pca_s=f['pca_s'],fresh_total_stage_sum_s=r['wall_s']+f['pca_s'],scope='Sum of independent measured cached-PCA calibration and fresh PCA stages; not a single end-to-end stopwatch'))
 write_csv(OUT/'p2_1/FAILURE_DIAGNOSIS.csv',diagnostics);write_csv(OUT/'p2_1/HISTORICAL_SOURCES.csv',historical);write_csv(OUT/'p2_1/FRESH_COST_STAGE_SUM.csv',costs)
if __name__=='__main__':main()
