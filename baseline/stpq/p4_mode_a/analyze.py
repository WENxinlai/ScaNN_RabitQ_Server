"""Recompute point targets, paired intervals, fixed-index and split decisions."""
from .common import *

def speed_ci(a,b):
 # Paired by round and direction; resample five rounds, retaining both directions.
 av=np.array([[next(x['seconds'] for x in a if x['round']==r and x['direction']==d) for d in ['forward','reverse']] for r in range(5)])
 bv=np.array([[next(x['seconds'] for x in b if x['round']==r and x['direction']==d) for d in ['forward','reverse']] for r in range(5)])
 rng=np.random.default_rng(100);ix=rng.integers(0,5,(2000,5));v=np.median(bv[ix],axis=(1,2))/np.median(av[ix],axis=(1,2))
 return float(np.median(bv)/np.median(av)),*map(float,np.quantile(v,[.025,.975]))

def quality_ci(a,b):
 delta=np.asarray(a)-np.asarray(b);rng=np.random.default_rng(100);v=[]
 for _ in range(2000):v.append(delta[rng.integers(0,len(delta),len(delta))].mean()*10)
 return float(delta.mean()*10),*map(float,np.quantile(v,[.025,.975]))

def table(rows,keys):
 def val(v):
  if v is None:return 'N/A'
  if isinstance(v,float):return f'{v:.6g}'
  if isinstance(v,str):
   import re
   if re.fullmatch(r'[+-]?\d+\.\d+(?:[eE][+-]?\d+)?',v):return f'{float(v):.6g}'
  return str(v)
 return '| '+' | '.join(keys)+' |\n| '+' | '.join(['---']*len(keys))+' |\n'+''.join('| '+' | '.join(val(r.get(k)) for k in keys)+' |\n' for r in rows)

def analyze_dataset(ds):
 dest=OUT/ds;rows=read(dest/'CURVE_RESULTS.json');cap=read(dest/'NATIVE_ERROR_REFERENCE.json')['resident_bytes'];fp={r['top_c']:r['recall'] for r in rows if r['config_id']=='Full FP16'}
 alltargets=[.9,.95,.95814,.97,.98] if ds.startswith('LAION') else [.9,.95,.97,.98]
 main=[.95,.95814,.97] if ds.startswith('LAION') else [.95,.97]
 raw=read(dest/'paired/RAW.json');paired={};hits={}
 for key in sorted(set(x['point_id'] for x in raw)):
  a=[x for x in raw if x['point_id']==key];assert len(a)==10
  ha=[np.load(dest/'paired/PER_QUERY_HITS'/(key+f'_{x["round"]}_{x["direction"]}.npz'))['hits'] for x in a];hits[key]=np.mean(ha,axis=0)
  orig=next(r for r in rows if r['point_id']==key);paired[key]={**orig,'recall':float(np.mean([x['recall'] for x in a])),'qps':len(hits[key])/float(np.median([x['seconds'] for x in a]))}
 output=[];fixed=[];maxima=[]
 for name in [c['config_id'] for c in CONFIGS[ds]]+['cuVS individual','Full FP16']:
  a=[r for r in rows if r['config_id']==name]
  if not a:continue
  mx=max(a,key=lambda r:(r['recall'],r['qps']));maxima.append(dict(config_id=name,recall=mx['recall'],qps=mx['qps'],top_c=mx['top_c'],R=mx['R'],resident_mib=mx['resident_mib']))
  for t in alltargets:
   good=[r for r in a if r['recall']>=t];best=max(good,key=lambda r:r['qps']) if good else None
   nr=[r for r in rows if r['config_id']=='cuVS individual' and r['recall']>=t];native=max(nr,key=lambda r:r['qps']) if nr else None
   output.append(dict(config_id=name,target=t,status='INFEASIBLE' if best is None else 'OBSERVED',point_id=None if best is None else best['point_id'],recall=None if best is None else best['recall'],qps=None if best is None else best['qps'],top_c=None if best is None else best['top_c'],R=None if best is None else best['R'],resident_mib=a[0]['resident_mib'],resident_ratio=a[0]['resident_bytes']/cap,average_bits=a[0]['average_bits'],native_point=None if native is None else native['point_id'],exploratory_speedup=None if best is None or native is None else best['qps']/native['qps'],independent_retest=False if best is None else best['point_id'] in paired))
   if best is not None:
    output[-1].update(coverage_at_R=best.get('coverage'),neighbor_ip_rmse=best.get('neighbor_rmse'),neighbor_rmse_ratio=best.get('neighbor_ratio'),same_budget_fp16_recall=fp[best['top_c']],loss_vs_same_budget_fp16_pp=(fp[best['top_c']]-best['recall'])*100,query_extra_torch_peak_mib=best['query_extra_torch_peak_bytes']/2**20,nonduplicate_recall=best['nonduplicate_recall'])
  if a[0]['family']=='A':
   targets=[r for r in output if r['config_id']==name and r['target'] in main]
   fixed.append(dict(config_id=name,resident_mib=a[0]['resident_mib'],resident_ratio=a[0]['resident_bytes']/cap,average_bits=a[0]['average_bits'],all_main_targets_reachable=all(r['status']=='OBSERVED' for r in targets),all_target_points_retested=all(r['independent_retest'] for r in targets),targets=targets))
 write_csv(dest/'TARGET_QPS.csv',output);write_csv(dest/'MAXIMUM_RECALL.csv',maxima);dump(dest/'FIXED_INDEX_COVERAGE.json',fixed)
 comparison=[];sels=read(dest/'WINNER_LOCK.json')['selections']
 for s in sels:
  if s['family']=='cuVS':continue
  key=s['point_id'];ref=next((x['point_id'] for x in sels if x['family']=='cuVS' and x['target']==s['target']),None)
  r=dict(**s,execution_status='PASS',quality_status='INFEASIBLE',speed_status='NOT_APPLICABLE')
  if key is not None:
   a=paired[key];r.update(config_id=a['config_id'],top_c=a['top_c'],R=a['R'],resident_mib=a['resident_mib'],resident_ratio=a['resident_bytes']/cap,recall=a['recall'],qps=a['qps'],neighbor_ratio=a['neighbor_ratio'],loss_vs_same_budget_fp16_pp=(fp[a['top_c']]-a['recall'])*100,quality_status='PASS' if a['recall']>=s['target'] else 'FAIL')
   if ref is not None:
    b=paired[ref];r.update(native_point=ref,native_recall=b['recall'],native_qps=b['qps'])
    if a['recall']>=s['target'] and b['recall']>=s['target']:
     sp,lo,hi=speed_ci([v for v in raw if v['point_id']==key],[v for v in raw if v['point_id']==ref]);qd,ql,qh=quality_ci(hits[key],hits[ref]);r.update(speedup=sp,speedup_low=lo,speedup_high=hi,recall_delta_pp=qd,recall_delta_low_pp=ql,recall_delta_high_pp=qh,speed_status='PASS' if lo>1 else 'FAIL')
    else:r['speed_status']='TARGET_NOT_MET_IN_RETEST'
  comparison.append(r)
 write_csv(dest/'PAIRED_TARGET_COMPARISON.csv',comparison)
 confirmed=[]
 for name in [c['config_id'] for c in CONFIGS[ds] if c['family']=='A']:
  matches=[r for r in comparison if r.get('config_id')==name and r.get('speed_status')=='PASS']
  if all(any(r['target']==t for r in matches) for t in main):
   confirmed.append(dict(config_id=name,resident_mib=matches[0]['resident_mib'],resident_ratio=matches[0]['resident_ratio'],speedup_min=min(r['speedup'] for r in matches),speedup_max=max(r['speedup'] for r in matches)))
 confirmed.sort(key=lambda r:r['resident_mib']);dump(dest/'CONFIRMED_FIXED_A.json',confirmed)
 second=[]
 for f in CAPS:
  for t in main:
   aa=next(r for r in comparison if r['cap']==f and r['target']==t and r['family']=='A')
   bb=next(r for r in comparison if r['cap']==f and r['target']==t and r['family']=='B')
   z=dict(cap=f,target=t,A_point=aa['point_id'],B_point=bb['point_id'],status='INFEASIBLE')
   if bb['quality_status']=='PASS' and aa['quality_status']!='PASS':z['status']='B_BRIDGES_TARGET'
   elif aa['quality_status']=='PASS' and bb['quality_status']=='PASS':
    ka,kb=aa['point_id'],bb['point_id'];sp,lo,hi=speed_ci([v for v in raw if v['point_id']==kb],[v for v in raw if v['point_id']==ka]);z.update(B_over_A=sp,low=lo,high=hi,status='B_CLEAR_GAIN' if sp>1.05 and lo>1 else 'NO_CONFIRMED_B_GAIN')
   elif aa['quality_status']=='PASS':z['status']='A_ONLY'
   second.append(z)
 write_csv(dest/'SECOND_TEMPLATE_GAIN.csv',second)
 # Fixed same-shape/same-width comparisons and exact LAION migration budgets.
 fixed_pairs=[]
 if ds=='DEEP256':pairs=[('A_64_64_128_tc64_r128','B_64_64_128_tc64_r128',None)]
 elif ds=='DBPEDIA':pairs=[('A_256_512_768_tc64_r128','B_128_128_1280_tc64_r128',None)]
 else:pairs=[('A950_tc48_r128','cuVS_individual_tc32_r0',.95),('A950_tc64_r128','cuVS_individual_tc32_r0',.95814),('A950_tc96_r256','cuVS_individual_tc48_r0',.97)]
 for ka,kb,t in pairs:
  if ka not in paired or kb not in paired:continue
  a,b=paired[ka],paired[kb];sp,lo,hi=speed_ci([v for v in raw if v['point_id']==ka],[v for v in raw if v['point_id']==kb]);qd,ql,qh=quality_ci(hits[ka],hits[kb]);meets=t is None or a['recall']>=t and b['recall']>=t
  fixed_pairs.append(dict(a=ka,b=kb,target=t,a_recall=a['recall'],b_recall=b['recall'],a_qps=a['qps'],b_qps=b['qps'],a_mib=a['resident_mib'],b_mib=b['resident_mib'],a_over_b_speedup=sp if meets else None,speedup_low=lo if meets else None,speedup_high=hi if meets else None,recall_delta_pp=qd,recall_ci_low_pp=ql,recall_ci_high_pp=qh,targets_met=meets,comparison='same fixed budget; not equal recall' if t is None else 'predeclared migration point'))
  fixed_pairs[-1].update(a_target_pass=None if t is None else a['recall']>=t,b_target_pass=None if t is None else b['recall']>=t)
 write_csv(dest/'FIXED_COMPARISONS.csv',fixed_pairs)
 # Preserve every old gate separately, even though relaxed storage is allowed here.
 gate=[];tc0,r0,_=BUDGET[ds]
 for c in CONFIGS[ds]:
  a=next((r for r in rows if r['config_id']==c['config_id'] and r['top_c']==tc0 and r['R']==r0),None)
  if a is None:gate.append(dict(config_id=c['config_id'],execution='FAIL'));continue
  g=dict(payload_pass=c['average_bits']<=8,memory_pass=a['resident_bytes']<=cap,recall_pass=fp[tc0]-a['recall']<=.002,rmse_pass=a['neighbor_ratio']<=1)
  gate.append(dict(config_id=c['config_id'],execution='PASS',**g,old_four_gates=all(g.values()),recall=a['recall'],coverage=a['coverage'],neighbor_ratio=a['neighbor_ratio'],loss_pp=(fp[tc0]-a['recall'])*100,resident_mib=a['resident_mib']))
 write_csv(dest/'OLD_GATE_DIAGNOSTIC.csv',gate)
 preferred=sorted([r for r in fixed if r['all_main_targets_reachable']],key=lambda r:r['resident_mib'])
 headline=dict(dataset=ds,curve_points=len(rows),expected_points=len(grid(ds)),preferred_lowest_memory_fixed_A=None if not preferred else preferred[0]['config_id'],preferred_mib=None if not preferred else preferred[0]['resident_mib'],preferred_ratio=None if not preferred else preferred[0]['resident_ratio'],has_fixed_A=bool(preferred),native_mib=cap/2**20)
 headline.update(confirmed_fixed_A=None if not confirmed else confirmed[0]['config_id'],confirmed_fixed_A_mib=None if not confirmed else confirmed[0]['resident_mib'],confirmed_fixed_A_ratio=None if not confirmed else confirmed[0]['resident_ratio'])
 text='# '+ds+' P4结果\n\n'+table([headline],list(headline))+'\n## 独立复测：实际显存≤100%/120%/150%\n\n'+table([r for r in comparison if r['family']=='A' and r['cap'] in [1,1.2,1.5]],['cap','target','config_id','resident_mib','recall','qps','speedup','speedup_low','speed_status'])+'\n## 固定对照\n\n'+table(fixed_pairs,['a','b','target','a_recall','b_recall','a_over_b_speedup','speedup_low','targets_met'])+'\n## 旧四门槛诊断（不作为本轮放宽显存的否决条件）\n\n'+table(gate,['config_id','recall','loss_pp','neighbor_ratio','resident_mib','old_four_gates'])
 text+='\n## 固定A索引：全部主目标独立速度通过\n\n'+table(confirmed,['config_id','resident_mib','resident_ratio','speedup_min','speedup_max'])+'\n## B模板额外价值（同显存上限、同目标）\n\n'+table(second,['cap','target','A_point','B_point','B_over_A','low','status'])
 text+='\n每条曲线固定编码，R择优明确标注；跨索引上限表与固定索引表分开。显存主列沿用P3查询所需index+ID映射口径，native保留的构建workspace另外列出，不隐藏进程分配。CUDA实际评分与完整FP32重构离线RMSE分列。全分区探测仍受local_k/Top-R约束。\n'
 (dest/'REPORT.md').write_text(text);dump(dest/'SUMMARY.json',headline);return headline

def main():
 summaries=[]
 for ds in CONFIGS:
  if (OUT/ds/'COMPLETE.json').exists():summaries.append(analyze_dataset(ds))
 write_csv(OUT/'DATASET_SUMMARY.csv',summaries);print(table(summaries,['dataset','curve_points','has_fixed_A','preferred_lowest_memory_fixed_A','preferred_mib','preferred_ratio']))
if __name__=='__main__':main()
