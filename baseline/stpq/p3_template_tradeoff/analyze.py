"""Post-measurement analysis. All conclusions use observed points."""
from .common import *
from .protocol import CONFIGS,TARGETS,CAPS,grid

def ratio_ci(ref,candidate):
 a=np.array(ref);b=np.array(candidate);rng=np.random.default_rng(100)
 samples=[]
 # Resample paired rounds, retaining both directions within each round.
 for _ in range(2000):
  rr=rng.integers(0,5,5);ix=np.array([[2*r,2*r+1] for r in rr]).ravel()
  samples.append(np.median(a[ix])/np.median(b[ix]))
 return dict(ratio=float(np.median(a)/np.median(b)),low=float(np.quantile(samples,.025)),high=float(np.quantile(samples,.975)))

def pareto(rows):
 out=[];best=-1
 for r in sorted(rows,key=lambda r:(-r['recall'],-r['qps'])):
  if r['qps']>best:out.append(r);best=r['qps']
 return out[::-1]

def table(rows,keys):
 def fmt(v):
  if v is None:return 'N/A'
  if isinstance(v,float):return f'{v:.6g}'
  if isinstance(v,str):
   if not v:return 'N/A'
   try:return f'{float(v):.6g}'
   except ValueError:pass
   try:
    values=json.loads(v)
    if isinstance(values,list) and all(isinstance(x,(int,float)) for x in values):return '['+', '.join(f'{x:.6g}' for x in values)+']'
   except (ValueError,TypeError):pass
  return str(v)
 return '\n'.join(['| '+' | '.join(keys)+' |','| '+' | '.join(['---']*len(keys))+' |']+
  ['| '+' | '.join(fmt(r.get(k)) for k in keys)+' |' for r in rows])

def main():
 rows=read(OUT/'CURVE_RESULTS.json');native=read(OUT/'NATIVE_ERROR_REFERENCE.json');cap=native['resident_bytes']
 byid={r['point_id']:r for r in rows};raw=read(OUT/'paired/RAW.json');winner=read(OUT/'WINNER_LOCK.json')
 all_raw=[]
 for p in sorted((OUT/'curves').glob('*/RAW.json')):
  all_raw.extend(dict(**v,phase='exploratory_curve',source=str(p.relative_to(OUT))) for v in read(p))
 all_raw.extend(dict(**v,phase='independent_retest',source='paired/RAW.json') for v in raw)
 write_csv(OUT/'RAW_TIMINGS.csv',all_raw)
 repeats=[]
 for phase in ['exploratory_curve','independent_retest']:
  group={}
  for v in all_raw:
   if v['phase']==phase:group.setdefault(v['point_id'],[]).append(v)
  for pid,vv in group.items():
   recalls=[v['recall'] for v in vv]
   repeats.append(dict(phase=phase,point_id=pid,config_id=vv[0]['config_id'],groups=len(vv),
    recall_first=recalls[0],recall_min=min(recalls),recall_max=max(recalls),range_pp=(max(recalls)-min(recalls))*100))
 write_csv(OUT/'RECALL_REPEATABILITY.csv',repeats)
 hitfiles=list((OUT/'curves').rglob('*.npz'))+list((OUT/'paired').rglob('*.npz'))
 write_csv(OUT/'PER_QUERY_HITS_MANIFEST.csv',[dict(path=str(p.relative_to(OUT)),sha256=sha(p),bytes=p.stat().st_size) for p in hitfiles])
 indexed={(r['config_id'],r['top_c'],r['R']):r for r in rows};final_grid=[]
 for p in grid():
  r=indexed.get((p['config_id'],p['top_c'],p['R'] or 0))
  final_grid.append(dict(**p,execution_status='INFEASIBLE' if not p['legal'] else 'PASS' if r else 'FAIL',
   measured_recall=None if r is None else r['recall'],measured_qps=None if r is None else r['qps']))
 write_csv(OUT/'GRID.csv',final_grid)
 timings={}
 for k in winner['points']:
  vals=sorted([v for v in raw if v['point_id']==k],key=lambda v:(v['round'],v['direction']=='reverse'))
  assert len(vals)==10;timings[k]=[v['seconds'] for v in vals]
 selected=winner['selections'];targets=[]
 for c in [x['config_id'] for x in CONFIGS]+['cuVS individual','Full FP16']:
  for target in TARGETS:
   good=[r for r in rows if r['config_id']==c and r['recall']>=target]
   best=max(good,key=lambda r:r['qps']) if good else None
   targets.append(dict(config_id=c,target=target,status='INFEASIBLE' if best is None else 'PASS',
    point_id=None if best is None else best['point_id'],recall=None if best is None else best['recall'],
    qps=None if best is None else best['qps'],top_c=None if best is None else best['top_c'],R=None if best is None else best['R'],
    resident_mib=None if best is None else best['resident_mib']))
 write_csv(OUT/'TARGET_QPS.csv',targets)
 def pick(factor,target,family):
  return next(s['point_id'] for s in selected if s['memory_cap_factor']==factor and s['target']==target and s['family']==family)
 decisions=[]
 for factor in CAPS:
  for target in TARGETS:
   allid=pick(factor,target,'all');aid=pick(factor,target,'A_nonempty');nativeid=pick(None,target,'cuVS external')
   d=dict(memory_cap_factor=factor,target=target,A_point=aid,all_point=allid,native_point=nativeid,
    primary=factor==1. and target in [.95,.95814,.97],status='INFEASIBLE' if aid is None else 'INSUFFICIENT_EVIDENCE')
   if aid and allid:
    retention=ratio_ci(timings[allid],timings[aid]);d.update(A_retention=retention['ratio'],A_retention_low=retention['low'],A_retention_high=retention['high'])
    if nativeid:
     speed=ratio_ci(timings[nativeid],timings[aid]);d.update(A_speed_native=speed['ratio'],A_speed_native_low=speed['low'],A_speed_native_high=speed['high'])
     d['status']='PASS' if retention['low']>=.95 and speed['low']>1 else 'FAIL' if retention['high']<.95 or speed['high']<=1 else 'INSUFFICIENT_EVIDENCE'
    retest_ids=[x for x in [aid,allid,nativeid] if x]
    d['retest_target_verified']=all(min(v['recall'] for v in raw if v['point_id']==x)>=target for x in retest_ids)
    if not d['retest_target_verified']:d['status']='FAIL_RETEST_TARGET'
   for family,label in [('A+L/D','LD'),('A+B3','B3')]:
    candidate=pick(factor,target,family)
    aany=pick(factor,target,'A')
    d[label+'_point']=candidate
    candidate_pass=bool(candidate and min(v['recall'] for v in raw if v['point_id']==candidate)>=target)
    d[label+'_target_pass']=candidate_pass
    if candidate and aany:
     reference_pass=min(v['recall'] for v in raw if v['point_id']==aany)>=target
     gain=ratio_ci(timings[aany],timings[candidate]);d.update({label+'_gain':gain['ratio'],label+'_gain_low':gain['low'],label+'_gain_high':gain['high'],label+'_clear_gain':gain['ratio']>1.05 and gain['low']>1 and candidate_pass and reference_pass})
    elif candidate:d[label+'_fills_gap']=candidate_pass
   feasibleA=[r for r in rows if r['family']=='A' and not r['degenerate'] and r['recall']>=target]
   d['minimum_A_mib']=min([r['resident_mib'] for r in feasibleA],default=None)
   d['minimum_A_native_ratio']=None if d['minimum_A_mib'] is None else d['minimum_A_mib']*2**20/cap
   decisions.append(d)
 write_csv(OUT/'TEMPLATE_DECISION.csv',decisions)
 storage_evidence=[]
 for d in decisions:
  factor,target=d['memory_cap_factor'],d['target'];allid=d['all_point'];nativeid=d['native_point']
  candidates=[]
  if allid and nativeid:
   candidates=[r for r in rows if r['family']=='A' and not r['degenerate'] and r['resident_bytes']<=cap*factor and r['recall']>=target
    and r['qps']>=.95*byid[allid]['qps'] and r['qps']>byid[nativeid]['qps']]
  best=min(candidates,key=lambda r:(r['resident_bytes'],-r['qps'])) if candidates else None
  evidence=dict(memory_cap_factor=factor,target=target,status='INFEASIBLE_EXPLORATORY' if best is None else 'EXPLORATORY_ONLY',
   minimum_observed_point=None if best is None else best['point_id'],resident_mib=None if best is None else best['resident_mib'],
   native_memory_ratio=None if best is None else best['resident_bytes']/cap,independent_retest=bool(best and best['point_id'] in timings))
  if best and best['point_id'] in timings:
   ci=ratio_ci(timings[allid],timings[best['point_id']]);sn=ratio_ci(timings[nativeid],timings[best['point_id']])
   evidence.update(retention_low=ci['low'],retention_high=ci['high'],native_speed_low=sn['low'])
   valid_target=all(min(v['recall'] for v in raw if v['point_id']==pid)>=target for pid in [best['point_id'],allid,nativeid])
   evidence['status']='CONFIRMED' if ci['low']>=.95 and sn['low']>1 and valid_target else 'NOT_CONFIRMED'
  storage_evidence.append(evidence)
 write_csv(OUT/'A_MINIMUM_STORAGE_EVIDENCE.csv',storage_evidence)
 intermediate=[]
 observed_caps=sorted({cap}|{r['resident_bytes'] for r in rows if r['family'] in ['A','B','L','D'] and cap<r['resident_bytes']<=1.5*cap})
 for budget in observed_caps:
  for target in [.95,.95814,.97]:
   eligible=[r for r in rows if r['family'] in ['A','B','L','D'] and r['resident_bytes']<=budget and r['recall']>=target]
   aa=[r for r in eligible if r['family']=='A' and not r['degenerate']]
   best=max(eligible,key=lambda r:r['qps']) if eligible else None
   a=max(aa,key=lambda r:r['qps']) if aa else None
   nativeid=pick(None,target,'cuVS external')
   entry=dict(cap_mib=budget/2**20,cap_ratio=budget/cap,target=target,A_point=None if a is None else a['point_id'],
    all_point=None if best is None else best['point_id'],point_estimate_pass=bool(a and best and nativeid and a['qps']>=.95*best['qps'] and a['qps']>byid[nativeid]['qps']),
    ci_status='NOT_RETESTED',scope='Post-curve exploratory intermediate storage caps; not a revised primary criterion')
   if a and best and nativeid and all(pid in timings for pid in [a['point_id'],best['point_id'],nativeid]):
    rc=ratio_ci(timings[best['point_id']],timings[a['point_id']]);sn=ratio_ci(timings[nativeid],timings[a['point_id']])
    entry.update(retention_low=rc['low'],retention_high=rc['high'],native_speed_low=sn['low'])
    entry['ci_status']='PASS' if rc['low']>=.95 and sn['low']>1 else 'NOT_CONFIRMED'
   intermediate.append(entry)
 write_csv(OUT/'INTERMEDIATE_CAP_EXPLORATION.csv',intermediate)
 mainrows=[];fp={r['top_c']:r['recall'] for r in rows if r['config_id']=='Full FP16'};nr={r['top_c']:r['recall'] for r in rows if r['config_id']=='cuVS individual'}
 point_quality=[]
 for r in rows:
  if r['family'] not in ['A','B','L','D']:continue
  loss=(fp[r['top_c']]-r['recall'])*100
  point_quality.append(dict(config_id=r['config_id'],top_c=r['top_c'],R=r['R'],recall=r['recall'],coverage=r['coverage'],route_coverage=r['route_coverage'],
   same_budget_fp16_recall=fp[r['top_c']],same_budget_fp16_loss_pp=loss,native_recall_delta_pp=(r['recall']-nr[r['top_c']])*100,
   route_loss_pp=(1-r['route_coverage'])*100,stage1_pruning_loss_pp=(r['route_coverage']-r['coverage'])*100,
   stage2_ranking_loss_pp=(r['coverage']-r['recall'])*100,
   resident_mib=r['resident_mib'],neighbor_ratio=r['neighbor_ratio'],average_bits=r['average_bits'],qps=r['qps'],
   old_quality_pass=r['average_bits']<=8 and r['resident_bytes']<=cap and loss<=.20+1e-12 and r['neighbor_ratio']<=1))
 write_csv(OUT/'PER_POINT_QUALITY.csv',point_quality)
 for c in CONFIGS:
  r=next((r for r in rows if r['config_id']==c['config_id'] and r['top_c']==32 and r['R']==256),None)
  if r is None:mainrows.append(dict(config_id=c['config_id'],execution='FAIL'));continue
  loss=(fp[32]-r['recall'])*100
  mainrows.append(dict(config_id=c['config_id'],bits=c['average_bits'],stage1_dim=c['stage1_dim'],resident_mib=r['resident_mib'],resident_ratio=r['resident_bytes']/cap,
   recall=r['recall'],coverage=r['coverage'],loss_pp=loss,neighbor_ratio=r['neighbor_ratio'],qps=r['qps'],
   payload_pass=c['average_bits']<=8,memory_pass=r['resident_bytes']<=cap,recall_pass=loss<=.20+1e-12,rmse_pass=r['neighbor_ratio']<=1,
   quality_pass=c['average_bits']<=8 and r['resident_bytes']<=cap and loss<=.20+1e-12 and r['neighbor_ratio']<=1,
   native_recall_delta_pp=(r['recall']-nr[32])*100,within_native_1pp=r['recall']>=nr[32]-.01,
   execution='PASS',cuda_minus_offline_pp=r['cuda_minus_offline_pp']))
 write_csv(OUT/'MAIN_POINT_COMPARISON.csv',mainrows)
 alignment=[]
 for name,v in read(OUT/'QUALITY.json').items():
  coverage_delta=(v['coverage']-v['offline_coverage'])*100
  ranking_delta=((v['coverage']-v['recall'])-(v['offline_coverage']-v['offline_recall']))*100
  assert abs(v['cuda_minus_offline_pp']-(coverage_delta-ranking_delta))<1e-10
  alignment.append(dict(config_id=name,cuda_recall=v['recall'],offline_recall=v['offline_recall'],
   final_delta_pp=v['cuda_minus_offline_pp'],candidate_coverage_delta_pp=coverage_delta,ranking_loss_delta_pp=ranking_delta,
   explanation='CUDA mode0 retains FP16 head score; offline re-evaluates full FP32 reconstruction. Candidate and ranking contributions are algebraic, not a separate hardware causal experiment.'))
 write_csv(OUT/'NUMERICAL_ALIGNMENT.csv',alignment)
 implementations=[]
 for c in CONFIGS:
  kind='frozen production specialization' if c['config_id']=='B3' else 'isolated FP16-head R256 extension' if c['family']=='A' else 'experimental generic compact-head kernel'
  implementations.append(dict(config_id=c['config_id'],bits=c['bits'],dims=c['dims'],stage1_dim=c['stage1_dim'],implementation=kind,
   head_decode='none' if c['family']=='A' else 'on-chip shared-memory decode',resident_expanded_head=False if c['family']!='A' else 'FP16 is the actual stored head',
   no_tail_path=c['config_id'] in ['L800','D750'],bias_mode='FP16 head + FP16 delta; mode0'))
 write_csv(OUT/'CONFIG_IMPLEMENTATIONS.csv',implementations)
 breakdown=read(OUT/'STAGE_BREAKDOWN.json')
 stage_rows=[]
 for name,v in breakdown.items():
  total=sum(v['median_ms'].values())
  for stage,ms in v['median_ms'].items():
   stage_rows.append(dict(config_id=name,stage=stage,median_ms=ms,
    fraction_of_stage_median_sum=ms/total,top_c=32,R=256,local_k=32,
    timing='Independent CUDA events; sum of medians is not wall-clock median'))
 write_csv(OUT/'STAGE_BREAKDOWN.csv',stage_rows)
 maxima=[]
 for c in CONFIGS:
  rr=[r for r in rows if r['config_id']==c['config_id']]
  if not rr:continue
  best=max(rr,key=lambda r:(r['recall'],r['qps']))
  maxima.append(dict(config_id=c['config_id'],max_recall=best['recall'],qps=best['qps'],top_c=best['top_c'],R=best['R'],resident_mib=best['resident_mib']))
 write_csv(OUT/'MAXIMUM_RECALL.csv',maxima)
 write_csv(OUT/'FULL_PARTITION_PROBE.csv',[r for r in rows if r['top_c']==2000])
 front=[]
 for c in [x['config_id'] for x in CONFIGS]+['cuVS individual','Full FP16']:front+=pareto([r for r in rows if r['config_id']==c])
 write_csv(OUT/'PARETO.csv',front)
 system=[r for r in rows if r['family'] in ['A','B','L','D','native']]
 frontier=[]
 for r in system:
  dominated=any(s['resident_bytes']<=r['resident_bytes'] and s['recall']>=r['recall'] and s['qps']>=r['qps'] and
   (s['resident_bytes']<r['resident_bytes'] or s['recall']>r['recall'] or s['qps']>r['qps']) for s in system)
  if not dominated:frontier.append(r)
 write_csv(OUT/'SYSTEM_PARETO.csv',frontier)
 storage_groups=[dict(config_id=r['config_id'],resident_mib=r['resident_mib'],native_mib=cap/2**20,
  relation='below' if r['resident_bytes']<cap else 'equal' if r['resident_bytes']==cap else 'above') for r in read(OUT/'QUALITY.json').values()]
 write_csv(OUT/'MEMORY_GROUPS.csv',storage_groups)
 contrasts=[]
 for target in TARGETS:
  for label,accept in [('below',lambda r:r['resident_bytes']<cap),('above',lambda r:r['resident_bytes']>cap)]:
   good=[r for r in rows if r['family']=='A' and not r['degenerate'] and r['recall']>=target and accept(r)]
   best=max(good,key=lambda r:r['qps']) if good else None
   contrasts.append(dict(target=target,relation=label,status='INFEASIBLE' if best is None else 'PASS',
    point=None if best is None else best['point_id'],qps=None if best is None else best['qps'],
    recall=None if best is None else best['recall'],resident_mib=None if best is None else best['resident_mib'],
    independent_retest=bool(best and best['point_id'] in timings)))
 write_csv(OUT/'A_BELOW_ABOVE_COMPARISON.csv',contrasts)
 quality_cis=[]
 from baseline.stpq.p2_allocation_execution.statistics import hit_ci
 paired_targets=[]
 for s in selected:
  pid=s['point_id']
  if pid is None or s['family']=='cuVS external':continue
  point=byid[pid];observed=[v['recall'] for v in raw if v['point_id']==pid]
  item=dict(memory_cap_factor=s['memory_cap_factor'],target=s['target'],family=s['family'],point_id=pid,
   config_id=point['config_id'],top_c=point['top_c'],R=point['R'],resident_mib=point['resident_mib'],
   recall=min(observed),qps=10000/float(np.median(timings[pid])),target_pass=min(observed)>=s['target'])
  for family,label,factor in [('cuVS external','native',None),('B3','B3',s['memory_cap_factor'])]:
   ref=pick(factor,s['target'],family)
   if not ref:continue
   ci=ratio_ci(timings[ref],timings[pid]);item.update({label+'_reference':ref,label+'_speedup':ci['ratio'],label+'_speedup_low':ci['low'],label+'_speedup_high':ci['high']})
   aa=np.load(OUT/'paired/PER_QUERY_HITS'/(pid+'_0_forward.npz'))['hits'];bb=np.load(OUT/'paired/PER_QUERY_HITS'/(ref+'_0_forward.npz'))['hits']
   qc=hit_ci(aa,bb);item.update({label+'_recall_delta_pp':qc['delta_pp'],label+'_recall_ci95_pp':qc['ci95_pp']})
  paired_targets.append(item)
 write_csv(OUT/'PAIRED_TARGET_COMPARISON.csv',paired_targets)
 for d in decisions:
  a=d.get('A_point');b=d.get('all_point')
  if a and b:
   aa=np.load(OUT/'paired/PER_QUERY_HITS'/(a+'_0_forward.npz'))['hits'];bb=np.load(OUT/'paired/PER_QUERY_HITS'/(b+'_0_forward.npz'))['hits']
   quality_cis.append(dict(memory_cap_factor=d['memory_cap_factor'],target=d['target'],A=a,other=b,**hit_ci(aa,bb)))
 write_csv(OUT/'PAIRED_QUALITY_CI.csv',quality_cis)
 (OUT/'REPORT.md').write_text('# SphereDedup P3：单模板与显存预算权衡\n\n'
  '本轮在LAION固定原生cuVS分区上重新编码与同卡测量。下表区分主点旧门槛、跨预算探索曲线和独立胜出点复测。\n\n'
  '## 主要判断\n\n'+table([d for d in decisions if d['primary']],['target','A_point','A_retention','A_retention_low','A_retention_high','A_speed_native','A_speed_native_low','status'])+'\n\n'
  'PASS要求非退化A在100%实际显存上限下达标，吞吐保留率95%置信下界≥0.95且对native速度比下界>1；跨界明确为证据不足。不存在达标点记INFEASIBLE。不能由其他数据集节省抵消LAION超支。\n\n'
  '## 固定主点32/256/32\n\n'+table(mainrows,['config_id','bits','stage1_dim','resident_mib','resident_ratio','recall','coverage','loss_pp','neighbor_ratio','qps','quality_pass'])+'\n\n'
  '旧四项质量门槛按未舍入数据分别判断；超过8-bit保留结果但不称等码率通过。A1200为退化两段，L800为全维Uniform8。D组丢弃32维，不在精排恢复。\n\n'
  '## 每配置完整网格最高实测Recall\n\n'+table(maxima,['config_id','max_recall','qps','top_c','R','resident_mib'])+'\n\n'
  '这不是理论上限：即使top_c=2000仍受local_k与R限制。未达目标的点不计算目标加速比。全部target选择与五档显存表分别见TARGET_QPS.csv和TEMPLATE_DECISION.csv。\n\n'
  '## 数值与实现边界\n\n'
  'B3使用冻结生产实现；A使用隔离派生FP16 WMMA路径，扩展R=256；L/D在共享内存在线解码8-bit头段、候选精排解包4-bit尾段。没有常驻整库FP16头段替代。'
  'CUDA主路径沿用mode0头部分数+FP32尾段+FP16 beta_delta；离线参考用完整FP32重构内积。因此cuda_minus_offline_pp衡量操作数舍入、归约顺序和候选变化的合成差异，不等同位打包错误。'
  '合成测试单独核验打包、GPU分数、Top-R和最终ID。\n\n'
  '实现类别见CONFIG_IMPLEMENTATIONS.csv。B3为生产特化，L/D为本轮通用实验内核；速度结论针对这些真实实现，不能解释为位宽模板的普遍性能定理。'
  'A800-H128与B3虽分段边界相同，粗筛分别使用128D与256D，不能把其差异全部归因于位宽。\n\n'
  '## 主点分阶段耗时\n\n'+table([dict(config_id=n,**v['median_ms']) for n,v in breakdown.items()],
   ['config_id','preprocess','coarse','routing','stage1','merge_rerank'])+'\n\n单位ms；独立CUDA事件采集，不将事件中位数之和当成端到端wall-clock中位数。\n\n'
  '## 可复现与审计\n\n'
  '协议和输入锁见PROTOCOL.md、EXPERIMENT_LOCK.json；曲线原始10组计时及逐查询命中在curves/；独立复测在paired/，选择锁为WINNER_LOCK.json。'
  'query_extra_torch_peak_bytes是相对调用前活跃分配的临时峰值，不是常驻索引；多索引联合进程绝对峰值不得当成单索引显存。'
  '独立主点NVML诊断见PROCESS_QUERY_MEMORY.csv/json及memory_samples/，采样峰值是下界而非瞬时精确峰值，包含冷查询追加分配。'
  'RaBitQ查询必需索引沿用P2口径，另外保留的构建scratch逐项单列；不把构建scratch加入索引预算分母以放宽75%等门槛。'
  '常驻按实际storage去重；完整逐张量清单在MEMORY_BREAKDOWN.csv。CPU换入在预热前，不计入GPU resident查询时间。'
  '计时代码严格复用P2的分组实现：3次连续查询调用的组前/组后各同步一次，以组wall-clock除以3得到一组均值；没有伪造单调用独立秒数。'
  'RECALL_REPEATABILITY.csv保留每点十组召回范围；native近似搜索可能出现轻微重复波动。独立复测目标验证要求所有组达标；query bootstrap使用首个正序组的成对命中，不将其区间当成运行波动区间。'
  '各图只连接真实严格Pareto点，不插值或平滑。后续补充数据集单列，不回调LAION配置。\n')

if __name__=='__main__':main()
