from .common import *
import argparse
def ratio_ci(a,b):
 # Same rounds/directions; bootstrap whole rounds, preserving paired directions.
 aa=np.array([[next(x['seconds'] for x in a if x['round']==i and x['direction']==d) for d in ['forward','reverse']] for i in range(5)])
 bb=np.array([[next(x['seconds'] for x in b if x['round']==i and x['direction']==d) for d in ['forward','reverse']] for i in range(5)])
 rng=np.random.default_rng(100);draw=rng.integers(0,5,(2000,5));v=np.median(bb[draw],axis=(1,2))/np.median(aa[draw],axis=(1,2))
 return float(np.median(bb)/np.median(aa)),np.quantile(v,[.025,.975]).tolist()
def quality_ci(root,a,b):
 def hits(key):
  return np.mean([np.load(root/'paired/PER_QUERY_HITS'/(key+f'_{i}_{d}.npz'))['hits'] for i in range(5) for d in ['forward','reverse']],axis=0)/10
 delta=hits(a)-hits(b);rng=np.random.default_rng(100);boot=[]
 for _ in range(2000):boot.append(delta[rng.integers(0,len(delta),len(delta))].mean())
 return float(delta.mean()*100),(np.quantile(boot,[.025,.975])*100).tolist()
def fmt(x,n=3):return '—' if x is None else f'{x:.{n}f}' if isinstance(x,(float,np.floating)) else str(x)
def table(rows,cols):
 out=['| '+' | '.join(cols)+' |','|'+'|'.join(['---']*len(cols))+'|']
 def cell(k,v):
  if isinstance(v,(float,np.floating)):
   if 'rmse' in k:return f'{v:.4e}'
   if 'recall' in k or 'coverage' in k or k=='target':return f'{v:.5f}'
  return fmt(v)
 out+=['| '+' | '.join(cell(k,r.get(k)) for k in cols)+' |' for r in rows];return '\n'.join(out)
def main():
 from .diagnostic_summary import consolidate
 diagnostic,fixed,preparation=consolidate()
 selections=[];targets=[];costs=[];phases=[];audits=[]
 for ds in DATASETS:
  root=OUT/ds;complete=read(root/'COMPLETE.json');assert complete['status']=='PASS',(ds,complete)
  assert read(root/'cost/COMPLETE.json')['status']=='PASS',ds
  sl=read(root/'selection/SELECTION_LOCK.json');meta=lock()['inputs'][ds]['meta'];raw=read(root/'paired/RAW.json');wins=read(root/'WINNER_LOCK.json');curves={r['point_id']:r for r in read(root/'CURVE_RESULTS.json')}
  nquery=read(root/'FORMAL_INPUT_AUDIT.json')['nquery'];summary=[]
  for x in wins['comparisons']:
   a=[r for r in raw if r['point_id']==x['auto_point']];o=[r for r in raw if r['point_id']==x['oracle_point']];b=[r for r in raw if r['point_id']==x['native_point']]
   ar=None if not a else float(np.mean([v['recall'] for v in a]));orr=None if not o else float(np.mean([v['recall'] for v in o]));br=None if not b else float(np.mean([v['recall'] for v in b]));target=x['target']
   aq=None if not a else nquery/float(np.median([v['seconds'] for v in a]));oq=None if not o else nquery/float(np.median([v['seconds'] for v in o]));bq=None if not b else nquery/float(np.median([v['seconds'] for v in b]))
   retention,rci=ratio_ci(a,o) if a and o and ar>=target and orr>=target else (None,None)
   speed,sci=ratio_ci(a,b) if a and b and ar>=target and br>=target else (None,None)
   delta,dci=quality_ci(root,x['auto_point'],x['oracle_point']) if a and o else (None,None)
   ndelta,ndci=quality_ci(root,x['auto_point'],x['native_point']) if a and b else (None,None)
   status='REJECT' if x['auto_config'] is None else 'FAIL_RECALL' if ar is None or ar<target else 'REFERENCE_UNREACHABLE' if retention is None else 'PASS' if retention>=.90 else 'FAIL_THROUGHPUT'
   row=dict(dataset=ds,**x,auto_recall=ar,oracle_recall=orr,native_recall=br,auto_qps=aq,oracle_qps=oq,native_qps=bq,retention=retention,retention_ci95=rci,retention_90_pass=retention is not None and retention>=.9,retention_90_ci_pass=rci is not None and rci[0]>=.9,retention_95_pass=retention is not None and retention>=.95,speed_vs_native=speed,speed_ci95=sci,native_speed_pass=sci is not None and sci[0]>1,recall_delta_oracle_pp=delta,recall_delta_oracle_ci95_pp=dci,recall_delta_native_pp=ndelta,recall_delta_native_ci95_pp=ndci,method_status=status)
   if x['auto_point']:
    source=curves[x['auto_point']];row.update(resident_mib=source['resident_bytes']/2**20,resident_ratio=source['resident_bytes']/meta['cap_bytes'],top_c=source['top_c'],R=source['R'],coverage=source.get('coverage'),neighbor_rmse=source.get('neighbor_rmse'))
    fp=next(v for v in curves.values() if v['config_id']=='Full FP16' and v['top_c']==source['top_c'])
    row.update(same_budget_fp16_recall=fp['recall'],same_budget_fp16_source=fp['source'],fp16_loss_pp=None if ar is None else (fp['recall']-ar)*100)
   if x['oracle_point']:
    source=curves[x['oracle_point']];row.update(oracle_resident_mib=source['resident_bytes']/2**20,oracle_top_c=source['top_c'],oracle_R=source['R'])
   row['native_resident_mib']=meta['cap_bytes']/2**20
   summary.append(row);targets.append(row)
  csv_write(root/'TARGET_COMPARISON.csv',summary);dump(root/'TARGET_COMPARISON.json',summary)
  trial=read(root/'cost/TRIALS.json');formal=[r for r in trial if r['trial']>=0]
  if formal and formal[0]['path']=='auto_reject':
   vals=[r['total_s'] for r in formal];costs.append(dict(dataset=ds,config_id=None,manual_cached_s=None,auto_cached_s=None,extra_s=float(np.median(vals)),extra_iqr_s=float(np.quantile(vals,.75)-np.quantile(vals,.25)),extra_q25_s=float(np.quantile(vals,.25)),extra_q75_s=float(np.quantile(vals,.75)),cached_overhead_percent=None,calibration_s=float(np.median(vals)),torch_peak_mib=max(r['torch_peak_allocated_mib'] for r in formal),state='REJECT_NO_INDEX',below_one_second=float(np.median(vals))<1,complete_build_overhead_status='NOT_APPLICABLE_NO_INDEX'))
  else:
   for name in sorted(set(r['config_id'] for r in formal)):
    manual=[r for r in formal if r['config_id']==name and r['path']=='manual'];auto=[r for r in formal if r['config_id']==name and r['path']=='automatic'];assert len(manual)==len(auto)==5
    ms=np.array([next(r['total_s'] for r in manual if r['trial']==i) for i in range(5)]);aa=np.array([next(r['total_s'] for r in auto if r['trial']==i) for i in range(5)])
    costs.append(dict(dataset=ds,config_id=name,manual_cached_s=float(np.median(ms)),manual_iqr_s=float(np.quantile(ms,.75)-np.quantile(ms,.25)),auto_cached_s=float(np.median(aa)),auto_iqr_s=float(np.quantile(aa,.75)-np.quantile(aa,.25)),extra_s=float(np.median(aa-ms)),extra_iqr_s=float(np.quantile(aa-ms,.75)-np.quantile(aa-ms,.25)),extra_q25_s=float(np.quantile(aa-ms,.25)),extra_q75_s=float(np.quantile(aa-ms,.75)),cached_overhead_percent=float(np.median((aa-ms)/ms)*100),calibration_s=float(np.median([r['calibration_s'] for r in auto])),nvml_peak_mib=max(r['nvml_peak_mib'] for r in auto),torch_peak_mib=max(r['torch_peak_allocated_mib'] for r in auto),state='MEASURED',below_one_second=float(np.median(aa-ms))<1,cached_overhead_10pct_pass=float(np.median((aa-ms)/ms))<=.10,full_build_overhead_status='NOT_APPLICABLE_PURE_PARTITION_COST_UNAVAILABLE'))
    for k in auto[0]['times']:
     phases.append(dict(dataset=ds,config_id=name,phase=k,seconds_median=float(np.median([r['times'][k] for r in auto]))))
  for percent,v in sl['decisions'].items():
   c=v['selected'];tt=[r for r in summary if r['budget_percent']==int(percent)]
   selections.append(dict(dataset=ds,budget_percent=int(percent),dims=None if c is None else c['dims'],average_bits=None if c is None else c['average_bits'],resident_mib=None if c is None else c['resident_bytes']/2**20,resident_ratio=None if c is None else c['resident_bytes']/meta['cap_bytes'],calibration_coverage=None if c is None else sl['main']['coverage'][str(c['stage1_dim'])],selection_status=v['status'],method_status='PASS' if all(r['method_status']=='PASS' for r in tt) else 'REJECT' if c is None else 'FAIL',minimum_retention=min((r['retention'] for r in tt if r['retention'] is not None),default=None),all_targets_reached=bool(tt) and all(r['auto_recall'] is not None and r['auto_recall']>=r['target'] for r in tt)))
  diag=read(root/'diagnostics/COMPLETE.json');audits.append(dict(dataset=ds,execution=complete['status'],grid_points=complete['points'],grid_expected=complete['expected'],measured_points=sum(r['source']=='measured' for r in curves.values()),archived_points=sum(r['source']=='archived' for r in curves.values()),paired_retest_points=len(wins['points']),prefix_production=diag['status'],max_coverage_difference_pp=diag['max_abs_coverage_difference_pp'],cost='PASS'))
 for c in costs:
  if c['state']!='MEASURED':continue
  p=next(p for p in preparation if p['dataset']==c['dataset']);extra=p['pure_partition_s']+p['pca_fit_s']
  c.update(manual_with_preparation_component_sum_s=c['manual_cached_s']+extra,
           auto_with_preparation_component_sum_s=c['auto_cached_s']+extra,
           full_component_overhead_percent=100*c['extra_s']/(c['manual_cached_s']+extra),
           full_build_overhead_status='COMPONENT_SUM_ESTIMATE_NOT_SINGLE_END_TO_END_MEASUREMENT')
 csv_write(OUT/'SELECTION_SUMMARY.csv',selections);csv_write(OUT/'TARGET_COMPARISON.csv',targets);dump(OUT/'TARGET_COMPARISON.json',targets);csv_write(OUT/'BUILD_COST_SUMMARY.csv',costs);csv_write(OUT/'CALIBRATION_STAGE_TIMES.csv',phases);csv_write(OUT/'EXECUTION_AUDIT.csv',audits)
 lines=['# P5-Lite：一次前缀校准自动切分','',
 '本轮仅验证方案二。主方法不做候选量化回放、不建立成本模型、不逐候选建库选型；正式参考网格与额外诊断单独计费。所有负结果保留。','',
 '## 结论先行','',
 '- 固定主规则在 DEEP-256 / DBpedia / Cohere / GIST 选择一套切分；两档预算均选择相同配置。LAION 三个随机划分在两档预算全部拒选，不能支持五集稳定通用。',
 '- LAION 224D 的条件 Coverage 未达 99%，256D 达标但超过 120% 常驻上限；未提高预算或改用敏感性赢家。',
 '- 共享前缀与生产粗筛逐宽验证的 Coverage 差为 0.00 pp。这里的 Coverage 是探测簇内近邻保留率，不能作为全库 Recall。',
 '- 吞吐和成本结论以下表本轮独立配对测量为准；没有把离线代理转成 QPS。','',
 '- 两档预算下，DEEP-256、DBpedia、GIST通过90%吞吐保持率；Cohere约88.66%未通过，LAION三划分全部拒选。以数据集为单位，方案本轮仅3/5通过，不能称为稳定通用分配器。',
 '## 自动选择与逐预算验收','',table(selections,['dataset','budget_percent','dims','average_bits','resident_mib','calibration_coverage','method_status','minimum_retention']),
 '', '## 同目标独立配对复测','',table(targets,['dataset','budget_percent','target','auto_recall','auto_qps','oracle_qps','retention','speed_vs_native','method_status']),
 '', '完整速度与质量95%置信区间见 TARGET_COMPARISON.csv/JSON。同一自动点和Oracle点相同的比较复用同一观测，不伪造两个独立样本。保持率大于100%表示自动点快于曲线阶段锁定的参考点；不宣称超过当前硬件下的全局最优。',
 '', '### 同目标的存储成本','',table(targets,['dataset','budget_percent','target','auto_config','resident_mib','oracle_config','oracle_resident_mib','native_resident_mib']),
 '', '主规则先取最小达标h，再尽量填满其默认8-bit码字预算，不主动搜索更低码长的近似最优索引。100%和120%预算选择相同并不代表已充分利用放宽预算，也不能宣称获得最大显存节省。上表明确列出相同目标下参考索引可能更省空间的情况。',
 '', '## 建库额外成本','',table(costs,['dataset','manual_cached_s','auto_cached_s','extra_s','calibration_s','cached_overhead_percent','state']),
 '', '1次完整预热与5次正式配对；自动路径每次只有1次完整编码。相同切分的手动/自动索引逐张量内容一致。拒选不构造替代索引。缓存分区/PCA后的增量为实测。',
 '', '**准备成本边界：**旧只读原生导出接口包含fast RaBitQ编码，原记录保留在PREPARATION_COST.json，不充当纯分区时间。本轮新目录的独立调用器使用相同seed137采样、20轮balanced fit/predict和256点/簇采样上限，在量化前返回；PURE_PREPARATION_COST.json给出1预热+5正式的纯分区与100K残差PCA耗时。没有修改cuVS或替换冻结输入。',
 '', '含准备阶段的手动/自动合计见BUILD_COST_SUMMARY.csv的component_sum列，是独立分项中位数之和，并非一次从零端到端wall-clock。完整建库增量百分比也明确为分项估计；缓存输入下的手动/自动对照与额外秒数则是直接配对实测。',
 '', '### 校准分项','',table(phases,['dataset','phase','seconds_median']),
 '', '## 协议与公平参考','',
 '- 所有7个base-only选择先于任何正式query/GT读取完成并写入ALL_SELECTIONS_LOCK。选型只使用底库、固定分区、未中心化二阶矩PCA及预算。',
 '- 原始ID自身在GT和每级Top-K前排除，其他重复保留。GIST零向量沿用历史协议。',
 '- 显存按真实GPU storage去重，包括码字/scale/偏置/P′/中心/映射；临时校准头段不是常驻索引。',
 '- P4数据复用P4的mode0 beta_delta路径；Cohere/GIST复用P1/P2冻结的shape-based生产/数值补偿路径，见QUERY_PATH_LOCK。未修改查询核。',
 '- 参考池预先冻结、并入自动切分去重。有限网格完整性见下表；历史曲线只用于发现与锁定参考赢家，正式速度比全部来自同卡P5独立交错复测。',
 '- 固定索引Oracle最大化跨目标最差保持率，跨索引逐目标上界单列在WINNER_LOCK。它仍是有限实测网格参考，不代表连续切分或当前整网格重测的绝对最优。',
 '',table(audits,['dataset','execution','grid_points','grid_expected','measured_points','archived_points','paired_retest_points','prefix_production','max_coverage_difference_pp','cost']),
 '', '## 固定校准参数的正式表现','',table(fixed,['dataset','config_id','recall','qps','target_passes']),
 '', '上表固定 top_c/R=64/128；主吞吐表允许在预先声明的查询网格中择优，两者不能混为自动选择查询预算。',
 '', 'OLD_QUALITY_DIAGNOSTICS.csv保留旧8-bit/误差诊断；例如DEEP自动点的近邻RMSE为原生参考约1.1595倍，并未通过旧RMSE门槛。本轮按用户冻结的绝对Recall与吞吐保持率验收，不把旧门槛改写为已通过。TARGET_COMPARISON.csv同时列出各胜出点相对同top_c的Full FP16召回损失，不能把本轮PASS等同于旧≤0.20pp协议PASS。',
 '', '## 额外诊断与失败归因','',
 '各划分 diagnostics/ 下记录生产候选ID重合率、全库伪GT与路由条件存活率、128/512、seed42/2026、γ=.995和两组预算的单因素结果。它们未反馈给主选型。正式64/128与扫参后的效果分开保存在曲线及复测表中。',
 '', '**独立GT诊断修正：**全库伪查询GT的稳定并列审计发现GIST有2/256条查询的边界ID发生变化。原文件保留，汇总优先使用GLOBAL_GT_DIAGNOSTIC_TIE_SAFE.csv。主方法的簇内GT已按稳定并列规则计算，主选择不变；正式归档query/GT也没有修改。',
 '', '**DEEP历史导入修复：**首次导入仅匹配三段维度，导致同切分的B模板覆盖两组A模板的102个历史记录。独立复测的Recall差异揭示了问题。已改为同时核验模板、位宽、切分和存储；错误发现表与复测全部封存于attempts/history_template_identity，不进入最终统计。自动选择没有变化。原卡被外部任务使用后，DEEP整组正确复测与成本对照重新在空闲GPU0完成，未混用两个设备的时延。',
 '', '同一身份审计还发现Cohere的9个历史B记录与A候选共享维度。仅暂停本轮Cohere worker并在同GPU3断点续跑，补测这9个正确A点；已保存的其他真实时段不丢弃。暂停前快照保留，未改动历史P1/P2/P4原文件。',
 '', '**GIST原生零向量合并修复：**从无零向量的P4路径复用包装器时遗漏了平方L2距离到内积的转换，导致10条零向量错误排在非零候选之前。已恢复P2冻结公式1−dist/2，保留错误的13点和初次复测于attempts/native_zero_score；同GPU4重测原生13点、重新锁定并独立配对。STPQ与FP16有效原始曲线不重跑。该问题属于实现错误，不是RaBitQ质量失败。',
 '', '**候选对齐：**54个宽度的平均Coverage差均为0 pp，但不宣称候选ID逐位相同。平均ID重合率最低99.993896%，单条查询最低98.4375%；原始逐宽值见CALIBRATION_DIAGNOSTICS.csv。',
 '', '**省掉全库GT不等于当前实现一定更快：**CALIBRATION_DIAGNOSTICS.csv同时记录实际探测向量对数、投影并集大小、逻辑乘加量、簇内GT与独立全库GT耗时。当前按簇的小矩阵循环包含Python调度和大量kernel启动；全库分块大GEMM可能更快。这是实测实现开销，不能仅凭计算量减少宣称提速，未据此升级选型方案。',
 '', '256条伪查询的探测簇并集覆盖约98%–100%的底库；少量伪查询并不意味着只投影少量底库行。共享前缀扫描节省了逐宽重复扫描，但仍需准备该并集的FP16头段和偏置。表中score FMA与投影FMA分别标为逻辑工作量，不是硬件计数器，也没有转换为QPS。',
 '', 'LAION在h=224时，S100/101/102的Coverage分别为98.7500%/98.7891%/98.8672%；h=256则为99.6094%/99.5313%/99.6875%。后者最小合法256/32/224按字节公式需647.23 MiB，即原生RaBitQ的124.75%，超过预设120%。这里只做失败原因的存储计算，未构建、测速或提高正式预算。敏感性中部分seed/样本数能够选择224D，属于阈值附近的不稳定性证据，不替换主结果。',
 '', 'Cohere的160D自动点在top_c/R=96/128时Recall为0.96223，Coverage为0.96302；192D参考点同预算为0.96651/0.96751，能够达标。自动点需增加到128个簇才达到0.97079，最终吞吐保持率88.66%（95% CI约88.60%–88.87%）。这说明最小校准达标宽度不一定对应最优的最终查询工作量。它仍快于同目标cuVS，但这不能替代90%参考吞吐验收。',
 '', '### 独立准备成本（不混充完整建库实测）','',table(preparation,['dataset','pure_partition_s','pca_fit_s','native_partition_and_fast_export_build_s','status']),
 '',table(costs,['dataset','manual_with_preparation_component_sum_s','auto_with_preparation_component_sum_s','full_component_overhead_percent','full_build_overhead_status']),
 '', '## 资源与清理','',
 '按用户精确授权清理7个DEEP-96二进制缓存（0.375 GiB）和83个旧语义去重缓存（21.216 GiB）。未删除DEEP-256、未批准的GIST/分区副本或任何历史报告。逐文件SHA、所有者、链接与lsof审计位于disk/。无额外底库副本或完整量化索引落盘。',
 '', '## 图与复现','',
 'figures/COVERAGE_D1.png、FIXED_INDEX_QPS_RECALL.png、THROUGHPUT_RETENTION.png、EXTRA_BUILD_COST.png；相同名称PDF按本轮用户要求输出。命令见README及RUN_COMMANDS.md。',
 '', '## 是否继续采用方案二','',
 '应保留为有明确拒选机制的轻量切分方案，而非已验证的跨数据集默认分配器。LAION在固定门槛与预算下全部拒选，已足以否定本轮“所有数据集稳定通过”的强结论。其他数据集的逐目标吞吐与建库成本是否达标按上表独立判断，不据正式结果回调γ、预算或D1。']
 (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n')
 print(table(selections,['dataset','budget_percent','dims','method_status','minimum_retention']))
 print(table(costs,['dataset','extra_s','cached_overhead_percent']))
if __name__=='__main__':main()
