"""Chinese report with explicit execution/quality/performance/cost distinctions."""
from .common import *
from .statistics import csvread

def table(headers,rows):
 return '| '+' | '.join(headers)+' |\n| '+' | '.join(['---']*len(headers))+' |\n'+''.join('| '+' | '.join(str(x) for x in row)+' |\n' for row in rows)+'\n'
def f(v,n=5):
 if v is None or v=='':return 'N/A'
 return f'{float(v):.{n}f}'
def main():
 s=read(OUT/'SUMMARY.json');sels=csvread(OUT/'p2_1/SELECTION_EVALUATION.csv');main=[r for r in sels if r['seed']=='100' and r['method']=='A4_Hybrid' and r['rule']=='bonferroni'];cost=csvread(OUT/'p2_1/CALIBRATION_COST.csv');gist=read(OUT/'p2_2/GIST_SPEEDUP.json')
 text='# STPQ P2：自动分配、查询预算和球面分区系统验证\n\n'
 text+='## 核心结论\n\n'
 text+=f'1. 严格 A4-Hybrid 默认seed100正式质量通过 **{s["a4_main_quality"]}/5**，三主集 **{s["a4_primary_quality"]}/3**；质量且达到有限oracle 95%吞吐的有 **{s["a4_main_performance"]}/5**。不得把拒选从分母删除。\n'
 text+=f'2. 五集×三个seed质量通过 **{s["a4_seed_quality"]}/15**，LODO默认seed质量通过 **{s["lodo_default_quality"]}/5**。原始双模板的DEEP无候选与低维fallback严格分列。\n'
 text+=f'3. GIST预算优化的最快固定目标达标点相对同轮A1主点为 **{gist["ratio"]:.3f}×**，95%CI **[{gist["ci95"][0]:.3f}, {gist["ci95"][1]:.3f}]**。固定绝对目标与同预算FP16损失是两种不同判断，不混用。预算/分区实验的共享GPU FP16扫描器主点为LAION 0.96014、Cohere 0.96716、GIST 0.91390；A4/oracle复用P1冻结参考评分器，对应0.96014/0.96717/0.91400。OpenAI两者为0.97703/0.97701。这些末位差异按各实验原始参考分别计入损失，不替换原始数值；固定绝对目标仍为0.95814/0.96517/0.91200。\n'
 text+='4. 自研球面分区使用b3、K2000/20轮/seed100/frac1/B8192；每份分区重新拟合残差PCA并编码。LAION空簇导致已有native构造接口不支持时，缺失同分区误差参考会单列，不用跨分区误差替代。\n'
 text+='5. A4只在达到全部预注册门槛时才可宣称可靠选型；否则保留为实证负结果和候选生成工具。降低校准开销本身不能补偿质量或性能失败。\n\n'
 text+='## 协议与边界\n\n起始提交 `3ae6c44e0b5620e2732d811854db3c7621b102ba`。TCR、V100、TF32及FP16降精度归约关闭。完整查询、精确GT、固定未中心化残差二阶矩PCA；原始FP32底库不参与正式检索排序。独占GPU，正反序5轮，每时段2预热+3次同步调用，报告10组均值中位数/IQR，速度配对bootstrap2000次。正式CUDA Recall与离线近邻IP RMSE分别标注。所有PCA/分区/索引大缓存留在本目录`.cache/`，不提交。\n\n'
 text+='A4主候选为Top1切分+宽度分位点，主模板仅[16,8,4]/[10,8,7]。筛选256条与验证2048条ID互斥；100K抽样竞争集合补入精确Top100，因此抽样Coverage可能乐观。默认512，最多2048；最多完整编码3个。主统计门槛为查询配对bootstrap单侧上界、Bonferroni α=.05/6、50000次。点估计与未修正95%为独立对照。Percentile bootstrap并非有限样本分布无关保证，少量零差异样本可能给出过窄区间。\n\n'
 text+='部署batch成本用base验证向量重复至10K（GIST1K）测量，重复样本只用于时延排序，不增加质量样本数。质量核查在候选选择前排除self；普通生产路径计时不推断其self质量。正式oracle在SELECTION_LOCK及LODO_LOCK之后由独立worker读取测试数据。\n\n'
 text+='## P2-1：严格主方案\n\n'
 text+=table(['Dataset','Selected','Recall CUDA','RMSE/native offline','Quality','QPS/oracle','Performance'],[[r['dataset'],r['selected'] or 'REJECT',f(r['recall']),f(r['neighbor_ratio'],3),r['test_quality_pass'],f(r['qps_ratio'],3),r['performance_pass']] for r in main])
 text+='有限oracle为P1锁定候选与本轮候选及事前声明历史形状的并集；不是全空间全局最优。历史shape使用已存在的生产特化内核，其他配置用实验性通用内核。所有竞争配置在各集同张独占卡测量，CPU索引换入发生在预热前。\n\n'
 cov=csvread(OUT/'p2_1/CANDIDATE_COVERAGE.csv');text+=table(['Dataset','Top1 pool','Top3 audit pool','Oracle','Passing coverage Top1/Top3','Fastest current/P1 in pool'],[[r['dataset'],r['shortlist_count'],r['top3_count'],r['oracle_count'],f(r['top1_passing_coverage'],3)+' / '+f(r['top3_passing_coverage'],3),r['fastest_in_pool']+' / '+r['p1_fastest_in_pool']] for r in cov])
 text+='Top3是候选覆盖审计，不把历史快点插回主候选池。抽样代理对全库Coverage/Recall损失的Pearson、Spearman及小样本范围见 `p2_1/PROXY_CORRELATIONS.csv`；只在完整编码的最多3个候选上有直接全库校准对照，不能称为整个候选空间的无偏相关性。\n\n'
 text+=table(['Rule','Quality /15','False release /15','False rejection /15','Rejection /15'],[[rule,sum(r['test_quality_pass']=='True' for r in sels if r['method']=='A4_Hybrid' and r['rule']==rule),sum(r['false_release']=='True' for r in sels if r['method']=='A4_Hybrid' and r['rule']==rule),sum(r['false_rejection']=='True' for r in sels if r['method']=='A4_Hybrid' and r['rule']==rule),sum(r['rejection']=='True' for r in sels if r['method']=='A4_Hybrid' and r['rule']==rule)] for rule in ['point','unadjusted','bonferroni']])
 text+='三seed、A4-Sample、LODO明细见对应CSV。STATISTICAL_CONTROLS.csv 同时给出以全部15次为分母、以及以放行/拒选次数为分母的条件错误率。统计口径消融成本采用共享诊断执行按停止样本规模归因，未冒充独立worker计时；默认严格主方案另有独立成本重测。LODO在其他集base数据上依次比较后续大样本误放行、拒选、有效候选覆盖和实测校准成本；修复过一次成本单位实现错误，原锁保存在attempts，修正版仍早于所有正式oracle读取。\n\n'
 text+='### 失败机制\n\nLAION：严格主方案在seed100/42拒选，seed2026选择当前B3且正式质量通过；本轮没有把历史LAION误放行归因直接沿用为新事实。Cohere：最快达标A1仍在8点候选池内，但未进入抽样排序后的完整编码Top3；默认入选Mode B只有oracle吞吐的53.2%。GIST：最快达标的160/448/352切分未被Top1候选池保留，默认选择的192/32/736只有oracle吞吐的57.0%；Top3候选覆盖审计有所改善，但不能据此宣称新选择算法已获验证。OpenAI：点估计三seed均可选择正式质量达标点，未修正上界只有一个seed放行，严格修正全部拒选，说明统计保守性和样本波动必须单独讨论。DEEP：原始双模板没有合法候选，属于候选空间失败，不是置信区间拒选。\n\n'
 text+='### 校准成本\n\n'
 text+=table(['Dataset','Method','Wall seconds','Reduction vs A3','Full builds','Torch peak MiB'],[[r['dataset'],r['method'],f(r['wall_s'],2),f(r.get('reduction'),3),r.get('full_builds','—'),f(r.get('peak_mib'),1)] for r in cost])
 text+='上表来自独立默认seed重测：GPU FP32 base和缓存PCA已就绪，计入native参考、伪GT、筛选、编码、验证、置信区间和测速。A4到512通过即停止，扩至2048的成本计入。A3两种候选池位于同一进程，其Torch峰值为进程累计高水位，不能把第二种池的数值当作单独重置后的峰值；NVML worker峰值也具有进程范围。首次三seed诊断共享中间数据的耗时没有冒充独立A4-Sample成本。敏感性和正式oracle另列；fresh PCA+单个事前候选构建时间见各集 `cost_remeasure/FRESH_BUILD.json`，不是所有候选fresh编码的总成本。\n\n'
 text+='P2 的 A3 与 A4 重测使用相同的当前执行补偿方式；P1 历史 A3 的选型不能直接混作本轮 A3。历史结果来源和哈希见 HISTORICAL_SOURCES.csv；逐配置失败归因见 FAILURE_DIAGNOSIS.csv。独立测得 fresh PCA 阶段与缓存 PCA 校准耗时的相加值见 FRESH_COST_STAGE_SUM.csv，明确为分阶段求和，不是从零端到端直接计时。\n\n'
 text+='## P2-2：预算优化\n\n'
 short=csvread(OUT/'GPU_SHORTLIST.csv');text+=table(['Dataset','Config','top_c/R','Recall','QPS','Same-budget FP16 loss pp','Fixed-budget quality'],[[r['dataset'],r['config_id'],r['top_c']+'/'+r['R'],f(r['recall']),f(r['qps'],0),f(r['loss_pp'],3),r['quality_pass']] for r in short])
 text+='该表按固定绝对目标和存储/RMSE过滤，不要求同预算FP16损失也通过；后者独立显示。旧P1前沿保存在HISTORICAL_FRONTIERS.csv，标记historical_P1，未重跑整个旧网格。新曲线仅连接真实严格Pareto观测点。\n\n'
 ex=csvread(OUT/'p2_2/GIST_EXPLORATORY_TARGETS.csv');text+=table(['GIST target','Config','Status','top_c/R','Recall','QPS'],[[r['target'],r['config'],r['status'],r['top_c']+'/'+r['R'],f(r['recall']),f(r['qps'],0)] for r in ex])
 text+='各新预算点相对同预算 Full FP16 的逐 query 配对置信区间见根目录 PAIRED_QUALITY_CI.csv；目标选择属于曲线探索，不作为 A4 独立泛化证据。\n\n'
 text+='## P2-3：固定配置与球面分区\n\n'
 pr=[]
 for ds in PRIMARY:
  for name,r in read(OUT/'p2_3'/ds/'QUALITY.json').items():pr.append([ds,name,f(r['recall']),f(r['fp16_recall']),f(r['loss_pp'],3),f(r['neighbor_ratio'],3),f(r['resident_bytes']/2**20,2),r['quality_pass'],r['absolute_target_pass']])
 text+=table(['Dataset','Partition','STPQ Recall','FP16 Recall','Loss pp','RMSE/native','Resident MiB','Four gates','Absolute target'],pr)
 buildrows=csvread(OUT/'p2_3/BUILD_MEMORY_COMPARISON.csv');text+=table(['Dataset','Partition','Partition s','PCA s','Encode/layout s','Resident MiB','E1'],[[r['dataset'],r['partition'],f(r['partition_s'],3),f(r['pca_s'],3),f(r['encoding_layout_s'],3),f(r['resident_mib'],2),f(r['E1'],4)] for r in buildrows])
 text+='缺失同分区native参考的行不能判四项质量PASS。原生cuVS系统查询是独立对照；同召回速度只从共同目标已达标的实际点计算。常驻显存按实际storage去重；峰值包含进程中的构建和诊断缓冲，不能与索引大小混为一谈。所有分区都有独立hash、PCA谱、E1、Route/Candidate Coverage与建库阶段记录。\n\n'
 sysrows=csvread(OUT/'p2_3/SYSTEM_TARGET_COMPARISON.csv');text+=table(['Dataset','System','Target','top_c','Recall','QPS','Speed/native'],[[r['dataset'],r['method'],r['absolute_target'],r['top_c'],f(r['recall']),f(r['qps'],0),f(r['speed_vs_native'],3)] for r in sysrows])
 text+='以上各系统均取达到固定共同目标的最快实测点，实际召回不必逐位相等，未插值。速度置信区间、路由/粗筛/精排损失分解、建库各阶段和内存清单分别见 SYSTEM_TARGET_COMPARISON.csv、LOSS_DECOMPOSITION.csv、BUILD_MEMORY_COMPARISON.csv 和 STAGE_BREAKDOWN.csv。原生 cuVS 分区复用缓存，没有将其分区时间填成 0。worker 峰值包含同进程两份分区及质量参考，不能当作独立单索引构建峰值。\n\n'
 for ds in PRIMARY:
  p=OUT/'p2_3/automatic'/ds
  if (p/'UNSUPPORTED.json').exists():text+=f'- {ds} spherical A4: '+read(p/'UNSUPPORTED.json')['reason']+'。\n'
  elif (p/'FORMAL_RESULTS.json').exists():
   a=read(p/'FORMAL_RESULTS.json');text+=f'- {ds} spherical A4 selected: `{a["selected"]}`；'+str([(r['name'],r['recall'],r['quality_pass']) for r in a['rows']])+'。\n'
 text+='\n## P2-4：低维与外部验证\n\n'
 low=read(OUT/'p2_4/DEEP/RESULTS.json');text+=table(['DEEP config','Recall at64/128','RMSE/native','Loss pp','Quality'],[[r['config_id'],f(r['recall']),f(r['neighbor_ratio'],3),f(r['loss_pp'],3),r['quality_pass']] for r in low if r['top_c']==64 and r['R']==128])
 p=OUT/'p2_4/DEEP/group32_fallback/RESULTS.json'
 if p.exists():text+='补充group32 fallback：\n\n'+table(['Method','top_c/R','Recall','RMSE/native','QPS','Resident MiB','Query extra MiB','Quality'],[[r['name'],str(r['top_c'])+'/'+str(r['R']),f(r['recall']),f(r['neighbor_ratio'],3),f(r['qps'],0),f(r['resident_bytes']/2**20,2),f(r['query_incremental_peak_mib'],2),r['quality_pass']] for r in read(p) if r['top_c']==64 and r['R']==128])
 text+='DEEP所有码长均除以原始96D，native实际128D padding只计入其真实常驻字节，不把它当作本方法可超8-bit的理由。group32临时解码在GPU查询计时内，紧凑索引常驻量与临时FP16工作区/查询峰值分别报告。OpenAI曲线位于p2_4/OPENAI。外部数据盘点未确认一个规则设计从未接触且具备独立base/query/GT的新增集合，因此独立外部验证仍待完成，没有重拆已有查询。\n\n'
 text+='## 验收与下一步\n\n'
 text+=table(['Experiment','Execution','Quality target','Performance target','Cost target'],[
 ['P2-1','PASS','PASS' if s['a4_primary_quality']==3 and s['a4_main_quality']>=4 and s['a4_seed_quality']>=14 and s['lodo_default_quality']>=4 else 'FAIL','PASS' if s['a4_main_performance']>=4 else 'FAIL','PASS' if all(float(r['reduction'])>=.8 and int(r['full_builds'])<=3 for r in cost if r['method']=='A4_Hybrid' and r['dataset'] in PRIMARY) else 'FAIL'],
 ['P2-2','PASS','Fixed absolute target and same-budget FP16 loss reported separately','PASS' if gist['performance_pass'] else 'FAIL','NOT_APPLICABLE'],
 ['P2-3','PASS with unsupported LAION same-partition native reference',str(sum(s['partition_quality'].values()))+'/3; '+('PASS' if all(s['partition_quality'].values()) else 'FAIL'),'Measured common-target comparisons; no universal speed requirement','NOT_APPLICABLE'],
 ['P2-4','PASS for available datasets; external validation pending','PASS' if any(r['quality_pass'] for r in read(OUT/'p2_4/DEEP/group32_fallback/RESULTS.json')) else 'FAIL','No quality-passing DEEP fallback','NOT_APPLICABLE']])

 text+=table(['Item','Target','Observed','Status'],[['A4 primary quality','3/3',str(s['a4_primary_quality'])+'/3','PASS' if s['a4_primary_quality']==3 else 'FAIL'],['A4 five-dataset quality','≥4/5',str(s['a4_main_quality'])+'/5','PASS' if s['a4_main_quality']>=4 else 'FAIL'],['A4 ≥95% finite-oracle QPS','≥4/5',str(s['a4_main_performance'])+'/5','PASS' if s['a4_main_performance']>=4 else 'FAIL'],['A4 seed robustness','≥14/15',str(s['a4_seed_quality'])+'/15','PASS' if s['a4_seed_quality']>=14 else 'FAIL'],['LODO quality','≥4/5',str(s['lodo_default_quality'])+'/5','PASS' if s['lodo_default_quality']>=4 else 'FAIL'],['GIST budget speed','≥1.05 and CI lower>1',f(gist['ratio'],3), 'PASS' if gist['performance_pass'] else 'FAIL']])
 text+='建议严格质量部署继续保留LAION B3（128/128/256，32/256/32）、Cohere A1（192/192/384，96/128/32）、GIST A1（160/448/352，64/64/16）。GIST A2（128/576/256，96/32/16）只作为固定绝对召回目标下的速度备选，不标为四项质量均通过。Cohere球面分区+A1可作为完整系统候选。A4若未达到预注册泛化目标，论文可报告筛选/校准成本与失败机制，但不能宣称可靠通用自动分配。GIST预算优化仅能按对应目标口径主张收益；球面分区收益、量化损失和执行时延分别解释。未来改进假设必须重新锁定并独立验证。\n\n## 图表\n\n'
 for n in ['A4_SELECTION_AND_ERRORS','CALIBRATION_COST','BUDGET_PARETO','PARTITION_SYSTEM_COMPARISON','LOW_DIMENSION_AND_OPENAI','DEEP_FALLBACK']:text+=f'- `figures/{n}.png`；矢量副本 `.pdf`。\n'
 text+='\n原始计时、逐query统计和来源hash均保留。源码README提供可复现命令；失败记录在attempts和logs。未修改历史实验、生产kernel或论文文件。\n'
 (OUT/'REPORT.md').write_text(text)
 for name,begin,end in [('p2_1','## P2-1','## P2-2'),('p2_2','## P2-2','## P2-3'),('p2_3','## P2-3','## P2-4'),('p2_4','## P2-4','## 验收')]:
  (OUT/name/'REPORT.md').write_text(('# '+name+'\n\n'+text[text.index(begin):text.index(end)]).rstrip()+'\n')
if __name__=='__main__':main()
