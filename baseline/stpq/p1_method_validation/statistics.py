"""Post-lock analysis; no selection feedback into calibration workers."""
from .common import *
def csvread(p):
 with open(p) as f:return list(csv.DictReader(f))
def speed_ci(raw,a,b):
 def vals(n):return np.array([v['seconds'] for v in sorted([z for z in raw if z['config_id']==n],key=lambda z:(z['round'],z['direction']))])
 aa,bb=vals(a),vals(b);assert len(aa)==len(bb)==10;rng=np.random.default_rng(100);v=[]
 for _ in range(2000):ix=rng.integers(0,len(aa),len(aa));v.append(np.median(bb[ix])/np.median(aa[ix]))
 return dict(faster_config=a,reference=b,speedup=float(np.median(bb)/np.median(aa)),ci95=np.quantile(v,[.025,.975]).tolist())
def main():
 formal=[];speed=[];thresholds=[]
 for ds in PRIMARY:
  dest=OUT/('p1_1' if ds=='LAION' else 'p1_2')/ds
  if not (dest/'COMPLETE.json').exists():continue
  q=read(dest/'QUALITY.json');bench=csvread(dest/'BENCH_RESULTS.csv');mainrows=csvread(dest/'main/SUMMARY.csv');raw=read(dest/'main/RAW.json')
  for a in mainrows:
   v=next(z for z in q if z['config_id']==a['config_id']);formal.append(dict(**v,**{k:float(a[k]) for k in ['qps','seconds_median','seconds_q25','seconds_q75']}))
   for b in mainrows:
    if a['config_id']!=b['config_id']:speed.append(dict(dataset=ds,**speed_ci(raw,a['config_id'],b['config_id'])))
   eligible=[z for z in bench if z['config_id']==a['config_id'] and float(z['recall'])>=FP16[ds]-.002-1e-12 and v['neighbor_ratio']<=1]
   best=max(eligible,key=lambda z:float(z['qps'])) if eligible else None
   thresholds.append(dict(dataset=ds,config_id=a['config_id'],target=FP16[ds]-.002,point=best,status='PASS' if best else 'FAIL'))
 dump(OUT/'FORMAL_SUMMARY.json',formal);write_csv(OUT/'FORMAL_SUMMARY.csv',formal);dump(OUT/'SPEEDUP_CI.json',speed);dump(OUT/'MATCHED_RECALL.json',thresholds)
 selections={};oracles={};summaries=[];stability=[];cost=[]
 for ds in DATASETS:
  dest=OUT/'p1_3'/ds
  if not (dest/'COMPLETE_ORACLE.json').exists():continue
  sel=read(dest/'SELECTION_LOCK.json');selections[ds]=sel['selections'];rows=read(dest/'ORACLE_RESULTS.json');oracles[ds]={z['shape_id']:z for z in rows};lock=read(dest/'CANDIDATE_LOCK.json');ref=read(dest/'BASE_REFERENCE.json');oracle_raw=read(dest/'ORACLE_TIMING_RAW.json');pool={z['shape_id'] for z in lock['candidates']};oracle_good=[z for z in rows if z['quality_pass']];oracle_best=max(oracle_good,key=lambda z:z['qps']) if oracle_good else None
  for s in sel['selections']:
   z=oracles[ds].get(s['selected']);ratio=None if z is None or oracle_best is None or not z['quality_pass'] else z['qps']/oracle_best['qps']
   summaries.append(dict(dataset=ds,allocator='A3_'+s['generator'],seed=s['seed'],pseudo_count=s['count'],selected=s['selected'],calibration_pass=s['status']=='PASS',formal_quality_pass=bool(z and z['quality_pass']),recall=None if not z else z['recall'],rmse=None if not z else z['neighbor_rmse'],qps=None if not z else z['qps'],qps_ratio_to_oracle=ratio,qps_regret=None if ratio is None else 1-ratio,qps_ratio_ci95=None if ratio is None else speed_ci(oracle_raw,z['shape_id'],oracle_best['shape_id'])['ci95'],performance_target_pass=ratio is not None and ratio>=.95,oracle_best=None if not oracle_best else oracle_best['shape_id'],oracle_count=len(rows),candidate_count=len(pool),candidate_generation_recall=None if not oracle_good else sum(z['shape_id'] in pool for z in oracle_good)/len(oracle_good),oracle_best_generated=bool(oracle_best and oracle_best['shape_id'] in pool)))
  for name,c in lock['baselines'].items():
   z=oracles[ds].get(None if c is None else c['shape_id']);summaries.append(dict(dataset=ds,allocator=name,seed=100,pseudo_count=0,selected=None if c is None else c['shape_id'],formal_quality_pass=bool(z and z['quality_pass']),recall=None if not z else z['recall'],rmse=None if not z else z['neighbor_rmse'],qps=None if not z else z['qps'],qps_ratio_to_oracle=None if not z or not z['quality_pass'] or not oracle_best else z['qps']/oracle_best['qps']))
  chosen=[s for s in sel['selections'] if s['count']==512 and s['generator']=='Top3'];valid=[oracles[ds].get(s['selected']) for s in chosen];rs=[z['recall'] for z in valid if z]
  stability.append(dict(dataset=ds,seeds=[s['seed'] for s in chosen],selected=[s['selected'] for s in chosen],unique_selections=len(set(s['selected'] for s in chosen)),all_seeds_same=len(set(s['selected'] for s in chosen))==1,formal_recall_min=min(rs) if rs else None,formal_recall_max=max(rs) if rs else None))
  recs=[read(p) for p in (dest/'candidates').glob('*/RESULT.json')];top1=set(lock['top1'])
  shared_s=max(0.,sel['calibration_total_s']-sum(v['encode_s']+v['quality_s']+sum(g['timing_s'] for g in v['groups']) for v in recs))
  for gen,allowed in [('Top3',pool),('Top1',top1)]:
   chosen=next(s for s in sel['selections'] if s['seed']==100 and s['count']==512 and s['generator']==gen)
   chosen_rec=next((v for v in recs if v['config']['shape_id']==chosen['selected']),None)
   selected_s=None if chosen_rec is None else chosen_rec['encode_s']
   attributed_s=shared_s+sum(v['encode_s']+v['quality_s']+sum(g['timing_s'] for g in v['groups']) for v in recs if v['config']['shape_id'] in allowed)
   rr=[v for v in recs if v['config']['shape_id'] in allowed];cost.append(dict(dataset=ds,generator=gen,candidate_count=len(rr),pseudo_gt_s=ref['gt_generation_s'],candidate_encoding_s=sum(v['encode_s'] for v in rr),quality_calibration_s=sum(v['quality_s'] for v in rr),gpu_timing_s=sum(sum(g['timing_s'] for g in v['groups']) for v in rr),native_reference_s=ref['native_build_s'],fp16_reference_s=ref['fp16_reference_s'],total_worker_s=sel['calibration_total_s'],attributed_calibration_s=attributed_s,selected_cached_pca_build_s=selected_s,extra_s_vs_one_cached_pca_build=None if selected_s is None else attributed_s-selected_s,extra_fraction=None if selected_s is None else (attributed_s-selected_s)/attributed_s,nvml_peak_mib=read(OUT/'worker_status'/('calibrate_'+ds+'.json'))['nvml_peak_mib'],torch_peak_mib=max([v['torch_peak_mib'] for v in rr],default=0),cost_scope='All five locked seed/size groups share encoding and quality scoring; Top1 cost is sum over reused subset, not separately rerun wall-clock.'))
 write_csv(OUT/'p1_3/ALLOCATOR_COMPARISON.csv',summaries);dump(OUT/'p1_3/ALLOCATOR_COMPARISON.json',summaries);write_csv(OUT/'p1_3/SEED_STABILITY.csv',stability);dump(OUT/'p1_3/SEED_STABILITY.json',stability);write_csv(OUT/'p1_3/CALIBRATION_COST.csv',cost);dump(OUT/'p1_3/CALIBRATION_COST.json',cost)
 # LODO choices come from the isolated, immutable base-only selector.
 lodo=[];locked=read(OUT/'p1_3/LODO_LOCK.json')
 assert sha(OUT/'p1_3/LODO_LOCK.json')==(OUT/'p1_3/LODO_LOCK.sha256').read_text().strip()
 for row in locked['rows']:
  held=row['held_out']
  if held not in oracles:continue
  z=oracles[held].get(row['selected'])
  lodo.append(dict(**row,formal_quality_pass=bool(z and z['quality_pass']),recall=None if not z else z['recall'],qps=None if not z else z['qps'],selection_uses_test_queries=False,held_out_base_calibration_allowed=True))
 dump(OUT/'p1_3/LEAVE_ONE_DATASET_OUT.json',lodo);write_csv(OUT/'p1_3/LEAVE_ONE_DATASET_OUT.csv',lodo)
 # Offline paired CIs include B4, which is deliberately not GPU benchmarked.
 from .evaluate import paired_ci
 h=dict(np.load(OUT/'p1_1/LAION/PER_QUERY_HITS.npz'))
 dump(OUT/'p1_1/LAION/OFFLINE_PAIRED_CI.json',{a+'_vs_'+b:paired_ci(h[a],h[b]) for a in h for b in h if a>b and a.endswith('offline') and b.endswith('offline')})
 from .allocator import constants
 c=constants();ev=np.array(read(ROOT/'V100/stpq/p2a_validation/SPECTRA_ONLY.json')['LAION']['eigenvalues']);energies=[ev[:128].sum(),ev[128:256].sum(),ev[256:].sum()];enriched=[]
 import ast
 for r in csvread(OUT/'p1_4/RESULTS.csv'):
  bits=ast.literal_eval(r['bits']);v=sum(c[b]*e*4.**-b for b,e in zip(bits,energies));enriched.append(dict(**r,theoretical_distortion=v,theoretical_ratio_vs_uniform8=v/(c[8]*ev.sum()*4.**-8),theory_note='Gaussian rotated-segment proxy; unchanged nominal spectrum for rotation-off diagnostic.'))
 write_csv(OUT/'p1_4/ENRICHED_RESULTS.csv',enriched)
if __name__=='__main__':main()
