"""Post-lock analysis only; never feeds selections."""
from .common import *

def csvread(p):
 with Path(p).open() as f:return list(csv.DictReader(f))
def ratio_ci(a,b):
 a=np.array(a);b=np.array(b);rng=np.random.default_rng(100);v=[]
 for _ in range(2000):i=rng.integers(0,len(a),len(a));v.append(np.median(a[i])/np.median(b[i]))
 return dict(ratio=float(np.median(a)/np.median(b)),ci95=np.quantile(v,[.025,.975]).tolist())
def hit_ci(a,b):
 # Query-level paired bootstrap, exact multinomial compression of integer hit differences.
 delta=np.asarray(a).astype(int)-np.asarray(b).astype(int)
 values,counts=np.unique(delta,return_counts=True);rng=np.random.default_rng(100)
 draws=rng.multinomial(len(delta),counts/len(delta),size=2000)
 samples=draws@values/len(delta)*10
 return dict(delta_pp=float(delta.mean()*10),ci95_pp=np.quantile(samples,[.025,.975]).tolist())
def pareto(rows):
 out=[];best=-1.
 for r in sorted(rows,key=lambda z:(-float(z['recall']),-float(z['qps']))):
  if float(r['qps'])>best:out.append(r);best=float(r['qps'])
 return out[::-1]
def main():
 rows=[];diagnostics=[];cost=[];batch_rank=[]
 for ds in DATASETS:
  root=OUT/'p2_1'/ds;oracle={r['shape_id']:r for r in read(root/'ORACLE_RESULTS.json')};good=[r for r in oracle.values() if r['quality_pass']];best=max(good,key=lambda r:r['qps']) if good else None
  lockdata=read(root/'CANDIDATE_LOCK.json');pool={r['shape_id'] for r in lockdata['shortlist']};top3={r['shape_id'] for r in lockdata['p1_pool'] if len(r['bits'])==3 and any(r['bits']==c['bits'] and r['stage1_dim']==c['stage1_dim'] for c in lockdata['shortlist'])}
  p1quality=ROOT/'V100/stpq/p1_method_validation/p1_3'/ds/'ORACLE_RESULTS.json';oldgood=[r for r in read(p1quality) if r['quality_pass']];oldbest=max(oldgood,key=lambda r:r['qps']) if oldgood else None
  diagnostics.append(dict(dataset=ds,shortlist_count=len(pool),top3_count=len(top3),oracle_count=len(oracle),passing_oracle=len(good),top1_passing_coverage=sum(r['shape_id'] in pool for r in good)/len(good) if good else None,top3_passing_coverage=sum(r['shape_id'] in top3 for r in good)/len(good) if good else None,fastest_in_pool=None if best is None else best['shape_id'] in pool,p1_fastest_in_pool=None if oldbest is None else oldbest['shape_id'] in pool))
  raw=read(root/'ORACLE_TIMING_RAW.json');perquery=np.load(root/'ORACLE_PER_QUERY_HITS.npz')
  decisions=list(read(root/'SELECTION_LOCK.json')['selections'])
  if not pool:
   present={(s['seed'],s['method'],s['rule']) for s in decisions}
   for seed in [100,42,2026]:
    for method in ['A4_Hybrid','A4_Sample']:
     for rule in ['point','unadjusted','bonferroni']:
      if (seed,method,rule) not in present:decisions.append(dict(seed=seed,method=method,rule=rule,selected=None,status='INFEASIBLE',reason='Empty candidate pool; derived identical rejection for unexecuted decision ablation',derived_empty_pool_control=True))
  for s in decisions:
   r=oracle.get(s['selected']);passed=bool(r and r['quality_pass']);ratio=r['qps']/best['qps'] if passed and best else None
   ci=ratio_ci([z['seconds'] for z in raw if z['config_id']==best['shape_id']],[z['seconds'] for z in raw if z['config_id']==r['shape_id']])['ci95'] if ratio is not None else None
   rows.append(dict(dataset=ds,**s,test_quality_pass=passed,recall=None if not r else r['recall'],neighbor_ratio=None if not r else r['neighbor_ratio'],qps=None if not r else r['qps'],qps_ratio=ratio,qps_ratio_ci95=ci,recall_delta_vs_fastest_passing_ci=None if not r or not best else hit_ci(perquery[r['shape_id']],perquery[best['shape_id']]),performance_pass=bool(ratio is not None and ratio>=.95),false_release=bool(r and not passed),rejection=s['selected'] is None,false_rejection=bool(s['selected'] is None and any(x['quality_pass'] for x in oracle.values() if x['shape_id'] in pool))))
  for seed in [100,42,2026]:
   rp=root/f'seed{seed}'/'RECORDS.json'
   if rp.exists():
    br=[r for r in read(rp) if r['count']==512];small=max(br,key=lambda r:r['calibration_qps']);large=max(br,key=lambda r:r['deployment_qps']);formal_fastest=max(br,key=lambda r:oracle[r['shape_id']]['qps'])
    batch_rank.append(dict(dataset=ds,seed=seed,calibration_batch=512,deployment_batch=1000 if ds=='GIST' else 10000,calibration_fastest=small['shape_id'],deployment_fastest=large['shape_id'],same_fastest=small['shape_id']==large['shape_id'],formal_fastest=formal_fastest['shape_id'],deployment_vs_formal_same_fastest=large['shape_id']==formal_fastest['shape_id'],deployment_choice_formal_speed_ratio=oracle[large['shape_id']]['qps']/oracle[formal_fastest['shape_id']]['qps'],scope='Timing ranking over fully encoded models before quality filtering'))
  for typ in ['original_pool','matched_A4_pool']:
   c=read(root/'a3_remeasure'/typ/'COMPLETE.json');r=oracle.get(c.get('selected'));cost.append(dict(dataset=ds,method='A3_'+typ,wall_s=c['wall_s'],quality_pass=bool(r and r['quality_pass']),selected=c.get('selected'),peak_mib=c.get('torch_peak_mib')))
  for typ in ['A4_Hybrid','A4_Sample']:
   c=read(root/'cost_remeasure'/typ/'RESULT.json');a3=next(x for x in cost if x['dataset']==ds and x['method']=='A3_original_pool')['wall_s'];cost.append(dict(dataset=ds,method=typ,wall_s=c['wall_s'],reduction=1-c['wall_s']/a3 if a3 else None,full_builds=c['full_builds'],peak_mib=c.get('torch_peak_mib'),selected=c.get('selected')))
 write_csv(OUT/'p2_1/SELECTION_EVALUATION.csv',rows);write_csv(OUT/'p2_1/CANDIDATE_COVERAGE.csv',diagnostics);write_csv(OUT/'p2_1/CALIBRATION_COST.csv',cost);write_csv(OUT/'p2_1/BATCH_RANKING.csv',batch_rank)
 controls=[]
 for method in ['A4_Hybrid','A4_Sample']:
  for rule in ['point','unadjusted','bonferroni']:
   rr=[r for r in rows if r['method']==method and r['rule']==rule];accepted=sum(not r['rejection'] for r in rr);rejected=len(rr)-accepted
   controls.append(dict(method=method,rule=rule,trials=len(rr),accepted=accepted,rejected=rejected,quality_pass=sum(r['test_quality_pass'] for r in rr),false_release_all=sum(r['false_release'] for r in rr)/len(rr),false_release_given_accept=sum(r['false_release'] for r in rr)/accepted if accepted else None,false_rejection_all=sum(r['false_rejection'] for r in rr)/len(rr),false_rejection_given_reject=sum(r['false_rejection'] for r in rr)/rejected if rejected else None,shared_diagnostic_attributed_wall_s=sum(r.get('wall_s',0) for r in rr),cost_scope='Shared diagnostic run with stopping-look attribution, not independent control-worker stopwatch; independent default Bonferroni cost is CALIBRATION_COST.csv'))
 write_csv(OUT/'p2_1/STATISTICAL_CONTROLS.csv',controls)
 # LODO independent lock was written before these formal oracle files were opened.
 lodo=[]
 for d in read(OUT/'p2_1/LODO_LOCK.json')['rows']:
  oracle={r['shape_id']:r for r in read(OUT/'p2_1'/d['dataset']/'ORACLE_RESULTS.json')}
  for s in d['seeds']:
   r=oracle.get(s['selected']);lodo.append(dict(dataset=d['dataset'],start_count=d['start_count'],**s,quality_pass=bool(r and r['quality_pass']),recall=None if not r else r['recall']))
 write_csv(OUT/'p2_1/LODO_RESULTS.csv',lodo)
 # Sampling proxy correlation uses only post-lock diagnostic comparisons.
 def rankdata(a):
  _,inv,cnt=np.unique(a,return_inverse=True,return_counts=True);return (np.cumsum(cnt)-(cnt-1)/2)[inv]
 cor=[]
 for ds in DATASETS:
  root=OUT/'p2_1'/ds;formal={r['shape_id']:r for r in read(root/'ORACLE_RESULTS.json')}
  for seed in [100,42,2026]:
   p=root/f'seed{seed}'/'SCREEN.json'
   if not p.exists():continue
   sr={r['config']['shape_id']:r for r in read(p)['rows']};vr=read(root/f'seed{seed}'/'RECORDS.json');vr=[r for r in vr if r['count']==2048]
   for x in ['screen_coverage','screen_rmse','screen_nmse']:
    for y in ['coverage','loss','formal_loss']:
     pairs=[(sr[r['shape_id']][x],formal[r['shape_id']]['recall_loss_pp'] if y=='formal_loss' else r[y]) for r in vr]
     a,b=np.array(pairs).T
     valid=len(a)>2 and len(np.unique(a))>1 and len(np.unique(b))>1
     cor.append(dict(dataset=ds,seed=seed,predictor=x,outcome=y,n=len(a),spearman=float(np.corrcoef(rankdata(a),rankdata(b))[0,1]) if valid else None,pearson=float(np.corrcoef(a,b)[0,1]) if valid else None,scope='Only fully encoded shortlisted candidates; small-n diagnostic'))
 write_csv(OUT/'p2_1/PROXY_CORRELATIONS.csv',cor)
 bestrows=[];hist=[]
 for ds in PRIMARY:
  root=OUT/'p2_2'/ds;rr=read(root/'RESULTS.json');target=FP16[ds]-.002
  for c in sorted(set(r['config_id'] for r in rr)):
   eligible=[r for r in rr if r['config_id']==c and r['recall']>=target and r['neighbor_ratio']<=1 and r['resident_bytes']<=read(OUT/'p2_1'/ds/'CANDIDATE_LOCK.json')['meta']['cap_bytes']]
   if eligible:
    b=max(eligible,key=lambda r:r['qps']);bestrows.append(dict(**b,recommendation='Eligible for fixed-budget quality deployment' if b['quality_pass'] else 'Only fixed-absolute-target throughput alternative; fails same-budget FP16-loss gate',current_kernel_support='Measured CUDA',source='P2 new budget grid; independent final paired confirmation in final_pair/'))
  hp=ROOT/'V100/stpq/p1_method_validation'/('p1_1' if ds=='LAION' else 'p1_2')/ds/'BENCH_RESULTS.csv'
  for c in sorted(set(r['config_id'] for r in csvread(hp))):hist.extend({**r,'dataset':ds,'source':'historical_P1'} for r in pareto([r for r in csvread(hp) if r['config_id']==c]))
 write_csv(OUT/'p2_2/HISTORICAL_FRONTIERS.csv',hist);write_csv(OUT/'GPU_SHORTLIST.csv',bestrows)
 pair=read(OUT/'p2_2/GIST/final_pair/RESULT.json');ci={k:pair[k] for k in ['ratio','ci95']};dump(OUT/'p2_2/GIST_SPEEDUP.json',pair)
 main=[r for r in rows if r['seed']==100 and r['method']=='A4_Hybrid' and r['rule']=='bonferroni'];stability=[r for r in rows if r['method']=='A4_Hybrid' and r['rule']=='bonferroni']
 partition={ds:read(OUT/'p2_3'/ds/'QUALITY.json') for ds in PRIMARY};summary=dict(a4_main_quality=sum(r['test_quality_pass'] for r in main),a4_main_performance=sum(r['performance_pass'] for r in main),a4_primary_quality=sum(r['test_quality_pass'] for r in main if r['dataset'] in PRIMARY),a4_seed_quality=sum(r['test_quality_pass'] for r in stability),a4_seed_total=15,lodo_default_quality=sum(r['quality_pass'] for r in lodo if r['seed']==100),gist_budget_performance=ci,partition_quality={ds:partition[ds]['spherical']['quality_pass'] for ds in PRIMARY})
 dump(OUT/'SUMMARY.json',summary)
if __name__=='__main__':main()
