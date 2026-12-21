from .common import *
from .analyze import table,pareto,ratio_ci

def main():
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 spec=lock();ds=spec['dataset'];rows=read(OUT/'CURVE_RESULTS.json');quality=list(read(OUT/'QUALITY.json').values());cap=read(OUT/'NATIVE_ERROR_REFERENCE.json')['resident_bytes']
 checks=[];gpu=set()
 for tc in spec['top_c']:
  raw=read(OUT/'curves'/f'tc{tc}'/'RAW.json');gpu.update(r['gpu_uuid'] for r in raw)
  for p in [p for p in spec['grid'] if p['top_c']==tc]:
   vv=[v for v in raw if v['config_id']==p['config_id'] and v['R']==p['R']]
   checks.append(dict(point=p,status='PASS' if len(vv)==10 and len({(v['round'],v['direction']) for v in vv})==10 else 'FAIL'))
 assert len(gpu)==1 and len(rows)==spec['points']
 seen=set()
 for row in rows:
  key=(row['config_id'],row['top_c'],row['R'])
  assert key not in seen;seen.add(key)
  raw=read(OUT/'curves'/f'tc{row["top_c"]}'/'RAW.json')
  times=[r['seconds'] for r in raw if (r['config_id'],r['top_c'],r['R'])==key]
  assert abs(row['qps']-10000/float(np.median(times)))<1e-7
  assert np.isfinite(row['qps']) and row['qps']>0 and 0<=row['recall']<=1
 with (OUT/'MEMORY_BREAKDOWN.csv').open() as f:memory=list(csv.DictReader(f))
 for row in quality:
  assert row['resident_bytes']==sum(int(r['bytes']) for r in memory if r['config_id']==row['config_id'])
  assert row['orthogonality']<1e-5
 fp={r['top_c']:r['recall'] for r in rows if r['config_id']=='Full FP16'}
 dp=OUT/'POINT_DIAGNOSTICS.json';diagnostics=read(dp)['rows'] if dp.exists() else []
 diagnosed={(r['config_id'],r['top_c'],r['R']):r for r in diagnostics}
 audited=[]
 for r in rows:
  if r['config_id'] not in {c['config_id'] for c in spec['configs']}:continue
  d=diagnosed.get((r['config_id'],r['top_c'],r['R']))
  loss=(fp[r['top_c']]-r['recall'])*100
  if d:assert abs(d['recall']-r['recall'])<1e-10
  audited.append(dict(config_id=r['config_id'],top_c=r['top_c'],R=r['R'],recall=r['recall'],fp16_recall=fp[r['top_c']],
   fp16_loss_pp=loss,coverage=None if d is None else d['coverage'],route_coverage=None if d is None else d['route_coverage'],
   resident_mib=r['resident_mib'],neighbor_ratio=r['neighbor_ratio'],qps=r['qps'],
   old_quality_pass=r['average_bits']<=8 and r['resident_bytes']<=cap and loss<=.20+1e-12 and r['neighbor_ratio']<=1,
   relaxed_payload_quality_pass=r['resident_bytes']<=cap and loss<=.20+1e-12 and r['neighbor_ratio']<=1,
   query_extra_torch_peak_bytes=None if d is None else d['query_extra_torch_peak_bytes']))
 write_csv(OUT/'PER_POINT_QUALITY.csv',audited)
 budget=spec['budget']
 for q in quality:
  point=next(r for r in rows if r['config_id']==q['config_id'] and r['top_c']==budget[0] and r['R']==budget[1])
  q.update(qps=point['qps'],seconds=point['seconds'],q25=point['q25'],q75=point['q75'])
 write_csv(OUT/'MAIN_POINT_COMPARISON.csv',quality)
 stages=read(OUT/'STAGE_BREAKDOWN.json')
 write_csv(OUT/'STAGE_BREAKDOWN.csv',[dict(config_id=name,stage=stage,median_ms=ms,
  top_c=budget[0],R=budget[1],local_k=budget[2],scope='Independent CUDA events, not formal wall-clock')
  for v in stages for name in [v['config_id']] for stage,ms in v['median_ms'].items()])
 targets=[.90,.95,.97,.97501,.98] if ds=='OPENAI' else [.90,.95,.98]
 targetrows=[]
 for target in targets:
  for name in [c['config_id'] for c in spec['configs']]+['cuVS individual','Full FP16']:
   candidates=[r for r in rows if r['config_id']==name and r['recall']>=target]
   best=max(candidates,key=lambda r:r['qps']) if candidates else None
   targetrows.append(dict(target=target,config_id=name,status='INFEASIBLE' if best is None else 'PASS',
    qps=None if best is None else best['qps'],recall=None if best is None else best['recall'],top_c=None if best is None else best['top_c'],R=None if best is None else best['R']))
 write_csv(OUT/'TARGET_QPS.csv',targetrows)
 eligible=[]
 for target in targets:
  for name in [c['config_id'] for c in spec['configs']]:
   for gate in ['old_quality_pass','relaxed_payload_quality_pass']:
    candidates=[r for r in audited if r['config_id']==name and r['recall']>=target and r[gate]]
    best=max(candidates,key=lambda r:r['qps']) if candidates else None
    eligible.append(dict(target=target,config_id=name,gate=gate,status='INFEASIBLE' if best is None else 'PASS',
     top_c=None if best is None else best['top_c'],R=None if best is None else best['R'],
     recall=None if best is None else best['recall'],qps=None if best is None else best['qps']))
 write_csv(OUT/'QUALITY_ELIGIBLE_TARGETS.csv',eligible)
 colors=plt.get_cmap('tab10').colors
 names=[c['config_id'] for c in spec['configs']]
 color_map={name:colors[i%10] for i,name in enumerate(names)}
 color_map.update({'Full FP16':'#222222','cuVS individual':'#D55E00'})
 if ds=='OPENAI':
  fig,axes=plt.subplots(1,3,figsize=(15,4.7),sharey=True)
  panels=[('Lower-storage Mode A',['A600','A700','A7333']),('Higher-storage comparison',['A800','A850','A900','B7458']),
   ('Equal payload (7.333b), equal head (256D)',['A7333','B7333'])]
 else:fig,ax=plt.subplots(figsize=(8,5));axes=[ax];panels=[('Relaxed payload; original gates retained',names)]
 for ax,(title,selected) in zip(axes,panels):
  for name in selected+['cuVS individual','Full FP16']:
   rr=pareto([r for r in rows if r['config_id']==name]);color=color_map[name]
   display='cuVS IVF-RaBitQ (individual)' if name=='cuVS individual' else name
   marker='D' if name=='cuVS individual' else 's' if name=='Full FP16' else '^' if name.startswith('B') else 'o'
   ax.plot([r['recall'] for r in rr],[r['qps'] for r in rr],linestyle='-',marker=marker,ms=3,color=color,label=f'{display}: {rr[0]["resident_mib"]:.2f} MiB')
  ax.set(xlabel='recall@10',yscale='log',title=title);ax.grid(alpha=.2);ax.legend(fontsize=7)
 axes[0].set_ylabel('QPS');fig.suptitle(f'{ds}: observed template/storage tradeoff')
 fig.tight_layout()
 (OUT/'figures').mkdir(exist_ok=True)
 for ext in ['png','pdf']:fig.savefig(OUT/'figures'/('QPS_RECALL.'+ext),dpi=300,bbox_inches='tight')
 plt.close(fig)
 compare=[]
 if ds=='OPENAI':
  from baseline.stpq.p2_allocation_execution.statistics import hit_ci
  for tc in spec['top_c']:
   raw=read(OUT/'curves'/f'tc{tc}'/'RAW.json')
   for r in spec['R']:
    names=['A7333','B7333'];vv={name:sorted([v for v in raw if v['config_id']==name and v['R']==r],key=lambda v:(v['round'],v['direction']=='reverse')) for name in names}
    ci=ratio_ci([v['seconds'] for v in vv['B7333']],[v['seconds'] for v in vv['A7333']])
    hp=OUT/'curves'/f'tc{tc}'/'PER_QUERY_HITS'
    ah=np.load(hp/f'A7333_tc{tc}_r{r}_0_forward.npz')['hits'];bh=np.load(hp/f'B7333_tc{tc}_r{r}_0_forward.npz')['hits']
    qc=hit_ci(ah,bh)
    compare.append(dict(top_c=tc,R=r,A_recall=vv['A7333'][0]['recall'],B_recall=vv['B7333'][0]['recall'],A_over_B_qps=ci['ratio'],low=ci['low'],high=ci['high'],recall_delta_pp=qc['delta_pp'],recall_ci95_pp=qc['ci95_pp']))
  write_csv(OUT/'EQUAL_PAYLOAD_WIDTH_COMPARISON.csv',compare)
 (OUT/'REPORT.md').write_text('# '+ds+' P3补充实测\n\n'
  '复用P2冻结非原生cuVS来源分区、PCA与完整查询；本轮重新编码和同卡实测，不拼接历史QPS。所有失败配置保留。\n\n'+
  table(quality,['config_id','average_bits','stage1_dim','resident_mib','resident_ratio','recall','coverage','loss_pp','neighbor_ratio','qps','old_quality_pass','relaxed_payload_quality_pass'])+
  '\n\nDEEP的位宽以原始96D为分母；native按实际128D padding计完整存储。放宽码长不改变旧≤8-bit门槛。'
  'OpenAI A7333/B7333具有相同码字预算和256D粗排，但FP16与紧凑段scale数不同，完整MiB按实测比较。'
  '计时沿用P2：每个3调用组的前后同步，组wall-clock除以3；原始记录为10组均值。'
  '同预算精度与速度表见EQUAL_PAYLOAD_WIDTH_COMPARISON.csv（若适用）。曲线择优属于探索性，未执行LAION式独立胜出点复测。\n\n'+
  '各预算的FP16相对损失、Coverage及查询额外显存以PER_POINT_QUALITY.csv为准。CURVE_RESULTS中的离线RMSE为表示级常量，继承的offline/coverage/quality字段属于固定主点元数据；不得将其当成每个预算的质量。\n\n'+
  'TARGET_QPS仅按绝对Recall选择，额外同时通过质量门槛的结果见QUALITY_ELIGIBLE_TARGETS.csv，不能混用。\n\n'+
  table(targetrows,['config_id','target','recall','qps','top_c','R','status'])+'\n')
 dump(OUT/'AUDIT.json',dict(execution_status='PASS' if all(c['status']=='PASS' for c in checks) else 'FAIL',points=len(rows),expected=spec['points'],gpu_uuids=list(gpu),checks=checks,lock_sha256=sha(OUT/'EXPERIMENT_LOCK.json')))

if __name__=='__main__':main()
