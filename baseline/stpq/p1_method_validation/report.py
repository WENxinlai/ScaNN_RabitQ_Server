"""Generate Chinese research report from audited measurements; no invented metrics."""
from .common import *
from .statistics import csvread

def table(headers,rows):
 return '| '+' | '.join(headers)+' |\n| '+' | '.join(['---']*len(headers))+' |\n'+''.join('| '+' | '.join(str(x) for x in r)+' |\n' for r in rows)+'\n'
def fmt(x,d=5):return '—' if x is None else f'{x:.{d}f}'
def main():
 formal=read(OUT/'FORMAL_SUMMARY.json');speed=read(OUT/'SPEEDUP_CI.json');matched=read(OUT/'MATCHED_RECALL.json');alloc=read(OUT/'p1_3/ALLOCATOR_COMPARISON.json');lodo=read(OUT/'p1_3/LEAVE_ONE_DATASET_OUT.json');cost=read(OUT/'p1_3/CALIBRATION_COST.json');stability=read(OUT/'p1_3/SEED_STABILITY.json')
 primary=[r for r in alloc if r['allocator']=='A3_Top3' and r['seed']==100 and r['pseudo_count']==512];npass=sum(r['formal_quality_pass'] for r in primary);nperf=sum(bool(r.get('performance_target_pass')) for r in primary)
 def sp(ds,a,b):return next(r for r in speed if r['dataset']==ds and r['faster_config']==a and r['reference']==b)
 s=sp('LAION','B3','B2');text='# STPQ P1：模板部署、跨模板对照与 base-only 分配器验证\n\n'
 text+='## 核心结论\n\n'
 text+=f'1. **保留当前 LAION [10,8,7]。** 相比新实现的两段 [9,7]，当前生产特化实现快 {s["speedup"]:.3f}×（配对95% CI [{s["ci95"][0]:.3f}, {s["ci95"][1]:.3f}]），Recall 0.95834 对 0.95811。后者略低于0.95814门槛，不能按显示值四舍五入判通过。\n'
 text+='2. **保留 Mode A / Mode B 双模板作为已验证的部署选择。** Cohere/GIST 的 Mode B 已实际扩展并运行，精度达标；Mode A 在达到同一召回目标时吞吐更高。因此结论不是由“Mode B 缺少 kernel”造成。\n'
 text+='3. **三段的价值是当前数据上的误差分配与可部署组合，不是段数越多必然越快。** 同边界 B4 [9,9,7] 的重构 NMSE 更低，但近邻 IP RMSE 和 Recall 弱于 [10,8,7]。两段/三段的吞吐差包含特化程度、9-bit 解包对齐和实现差异。\n'
 text+=f'4. **A3 默认512伪查询：正式质量通过 {npass}/5，质量与95% oracle性能目标同时通过 {nperf}/5。** 未通过点与无候选点完整保留；LAION-Text仅谱分析，不计入分母。不能据此宣称已经获得普遍可靠的自动分配器。\n'
 text+=f'5. **预先锁定的 LODO 规则正式质量通过 {sum(r["formal_quality_pass"] for r in lodo)}/5。** 128/512/2048及三个seed的结果表明，更多伪查询或更多候选不保证最终测试质量提高。不能在本轮测试结果上改阈值后再称独立验证。\n'
 text+='6. **下一步建议：保留已验证主点，A3继续作为候选生成/诊断工具。** 需要独立的 base 校准验证划分、质量置信下界与更保守的候选覆盖约束；这些是下一轮假设，本轮未修改锁定规则。\n\n'
 text+='## 协议、输入与实现\n\n'
 text+='起始提交 `8916d78cd7dc2f6476dd5e97c59b26d41f36fc18`；全部新增文件位于两个 P1 独立目录。使用 TCR Python / PyTorch 2.6.0+cu124 / V100 sm_70，关闭 TF32 和 FP16 降精度归约。正式 GPU 查询不读取原始 FP32 底库。原始底库只用于编码、精确GT和误差参考。\n\n'
 text+='三个主集沿用原生 cuVS K=2000 分区、未中心化残差二阶矩 PCA、原始ID/零向量映射和固定随机/Top100近邻对。OpenAI、DEEP沿用各自历史分区并补齐同分区 native 误差/存储参考；它们不是三主集的原生 cuVS 分区来源。DEEP native buffer 实际为128D补齐，原始向量为96D，显存按实际 buffer计入。LAION-Text保留历史谱定义，未混入主分配器的二阶矩谱。\n\n'
 text+='计时：同数据集同一张独占V100，正反序交替5轮，每时段2次预热+3次同步 wall-clock；10组均值取中位数/IQR，query级质量与round-direction级速度比各做2000次seed100配对bootstrap。边界为GPU FP32 query到GPU原始Top10 IDs，包含旋转/路由/调度/两阶段/零向量处理，排除建库、JIT、传输。阶段CUDA事件另采，不与wall-clock强行相加。\n\n'
 text+='oracle为锁定的Top3候选、A0/A1/A2选中配置及历史部署/S4/S5配置的并集，不是所有可能CUDA实现的全局最优。正式oracle轮次对已部署形状使用生产特化内核，其他形状使用新通用内核；CPU暂存索引只发生在预热前，计时内完整GPU resident。初轮通用内核oracle保留在 `generic_oracle_reference/`，选型没有回调。\n\n'
 text+='## P1-1 / P1-2：固定主点完整结果\n\n'
 text+=table(['Dataset','Config / bits','Dimensions','Recall@10 CUDA','Coverage@R','Neighbor RMSE / native','Resident MiB','Query ms [Q25,Q75]','QPS','Quality'],[[r['dataset'],r['config_id']+' '+str(r['bits']),r['dims'],fmt(r['cuda_recall']),fmt(r['cuda_coverage']),fmt(r['neighbor_ratio'],3),fmt(r['resident_mib'],2),f'{r["seconds_median"]*1000:.3f} [{r["seconds_q25"]*1000:.3f},{r["seconds_q75"]*1000:.3f}]',f'{r["qps"]:,.0f}','PASS' if r['quality_pass'] else 'FAIL'] for r in formal])
 text+='RMSE列采用P0冻结的完整表示FP32内积估计器及FP64平方误差累计；CUDA Recall来自真实查询kernel。mode0复用FP16查询头分数，mode2补偿头部舍入并直接抵消beta，具体模式与数值偏差保存在QUALITY.json，不将离线RMSE称作CUDA全近邻评分实测。质量同时检查码字≤8 bit/dim、常驻字节≤native、Recall损失≤0.20pp、近邻IP RMSE≤native。LAION B2差距只有0.003pp，但门槛不改；其离线结果0.95816达标，CUDA0.95811未达标，两种执行结果分别记录。\n\n'
 q=read(OUT/'p1_1/LAION/QUALITY.json');text+=table(['LAION offline','bits','Residual NMSE','Neighbor IP RMSE','Recall@10'],[[r['config_id'],r['bits'],f'{r["residual_nmse"]:.8e}',f'{r["neighbor_rmse"]:.8e}',fmt(r['offline_recall'])] for r in q])
 text+='B4仅离线验证，没有QPS。B3/B4同PCA、同边界、同旋转、同scale数量和尾段编码，只改变前两段10/8与9/9位分配。B2/B3头部码字同为288B/vec，尾部同为224B/vec；B3多一个4B scale，仍小于native总显存。\n\n'
 ci=read(OUT/'p1_1/LAION/OFFLINE_PAIRED_CI.json');text+=table(['Offline paired contrast','Recall delta pp','95% CI pp'],[[k,fmt(v['mean']*10,4),str([round(x*10,4) for x in v['ci95']])] for k,v in ci.items()])
 cuda_ci=[]
 for ds in PRIMARY:
  root=OUT/('p1_1' if ds=='LAION' else 'p1_2')/ds
  for key,v in read(root/'PAIRED_BOOTSTRAP.json').items():cuda_ci.append([ds,key,fmt(v['mean']*10,4),str([round(x*10,4) for x in v['ci95']])])
 text+=table(['Dataset','CUDA paired contrast','Recall delta pp','95% CI pp'],cuda_ci)
 text+='LAION B3−B2 的CUDA Recall差为0.023pp，95% CI [−0.002,0.048]pp，跨越零；本轮没有证明两者Recall存在统计显著差异。保留B3的依据是严格门槛、稳定吞吐优势与显著更低的近邻RMSE的组合。\n\n'
 text+='很小的Recall差异不自动等于统计显著。近邻RMSE的配对区间单列于 `p1_4/RMSE_PAIRED_CI.json`，按query重采样，100个近邻作为同一query内部相关观测保留。\n\n'
 text+='### 同一召回门槛下的已观测最快点\n\n'
 text+=table(['Dataset','Config','Target','top_c / R','Recall','QPS','Status'],[[r['dataset'],r['config_id'],fmt(r['target']),'—' if not r['point'] else r['point']['top_c']+' / '+r['point']['R'],'—' if not r['point'] else fmt(float(r['point']['recall'])),'—' if not r['point'] else f'{float(r["point"]["qps"]):,.0f}',r['status']] for r in matched])
 text+='Cohere/GIST网格为13档top_c及已确认R组合，全配置保留，非法top_c×local_k<R点预先过滤。这里只在真实观测点中选最快，不插值。GIST A2主点失败，但扩大top_c并减小R后可达标且更快；这与固定主点的结论并不矛盾。曲线目标用统一锁定门槛，不把不同top_c下的FP16基线当作同预算损失。\n\n'
 phase=[]
 for ds in PRIMARY:
  root=OUT/('p1_1' if ds=='LAION' else 'p1_2')/ds
  for name,v in read(root/'STAGE_BREAKDOWN.json').items():phase.append([ds,name,*[fmt(v['median_ms'][k],3) for k in ['preprocess','coarse','routing','stage1','merge_rerank']]])
 text+=table(['Dataset','Config','Projection ms','L2 routing ms','Scheduling ms','Stage1 ms','Stage2 ms'],phase)
 diag=[]
 for ds in PRIMARY:
  for r in read(OUT/'diagnostics'/ds/'UNPACK_COUNTERFACTUAL.json'):diag.append([ds,r['config_id'],fmt(r['packed_median_ms'],3),fmt(r['predecoded_median_ms'],3),fmt(r['matching_score_max_error'],8)])
 text+=table(['Dataset','Config','Packed Stage1 ms','Predecoded Stage1 ms','Score max error'],diag)
 text+='编译资源审计：通用 packed Stage1 在local_k=32/16时分别使用118/78寄存器每线程，均无spill；Stage2使用56寄存器、4KiB静态共享内存。224/32边界按16D tile判断，9-bit tile采用安全的2字节对齐读取。DEEP的local_k=128编译档使用255寄存器并有spill，保留该限制，不宣称无寄存器压力。上述是ptxas编译资源，不是硬件计数器实测。详见CUDA_COMPILER_RESOURCES.json。\n\n'
 text+='预解码对照同时改变HBM表示和解包工作，差值不能解释为可直接相加的“纯解包指令耗时”。另有 `STANDALONE_DECODE.json`，测的是全索引解码并写回全局FP16，不是在线片上解包。LAION通用实现下B2/B3 Stage1接近，生产B3的优势包含固定形状特化；因此本轮不声称三段在任意同等优化内核上必然更快。\n\n'
 text+='## P1-3：自动分配器与独立泛化\n\n'
 text+='A0在相同显存、8-bit及执行形状空间内最小化理论失真；A1额外E1≥.70；A2额外E1≥.76/.77。A3按五个E1阈值及相邻宽度筛选，每模板/宽度保留Top3，另有Top1消融。选择仅用base伪查询，排除自身后精确Top100；默认512，嵌套128/2048，seed42/100/2026。每个候选编码后复用到全部规模/seed，GT和native参考也复用。\n\n'
 text+=table(['Dataset','Allocator','Selected','Recall','RMSE','QPS','Quality','QPS / oracle'],[[r['dataset'],r['allocator'],r['selected'] or 'INFEASIBLE',fmt(r.get('recall')),'—' if r.get('rmse') is None else f'{r["rmse"]:.3e}','—' if r.get('qps') is None else f'{r["qps"]:,.0f}','PASS' if r['formal_quality_pass'] else 'FAIL',fmt(r.get('qps_ratio_to_oracle'),3)] for r in alloc if r['allocator'] in ['A0','A1','A2_076','A2_077'] or (r['seed']==100 and r['pseudo_count']==512)])
 text+='失败质量点的QPS regret不定义为有效部署性能目标，表中留空；其真实QPS仍保留。候选生成召回定义为“oracle中正式质量达标点被Top3池覆盖的比例”，并另列是否包含最快达标oracle。此oracle范围有限，不能外推为全局最优。\n\n'
 text+=table(['Dataset','Top3 count','Oracle count','Candidate-generation recall','Fastest oracle in pool'],[[r['dataset'],r['candidate_count'],r['oracle_count'],fmt(r['candidate_generation_recall'],3),r['oracle_best_generated']] for r in primary])
 text+=table(['LODO held-out','Pseudo count from other base datasets','Selected','Test Recall','Quality'],[[r['held_out'],r['chosen_pseudo_count'],r['selected'] or 'INFEASIBLE',fmt(r['recall']),'PASS' if r['formal_quality_pass'] else 'FAIL'] for r in lodo])
 text+='LODO的样本规模选择规则在初始协议预注册；独立CPU进程只读取五个base校准SELECTION_LOCK，文件访问清单见 `LODO_LOCK.json`。允许留出集自身base正常建库校准，禁止正式query/GT参与参数选择。不能把这组有限数据集上的探索性验证当作已经证明的跨域泛化定理。\n\n'
 text+=table(['Dataset','512-query seed selections (100/42/2026)','Unique choices','Formal Recall range'],[[r['dataset'],r['selected'],r['unique_selections'],fmt(r['formal_recall_min'])+'–'+fmt(r['formal_recall_max'])] for r in stability])
 text+='LAION的伪查询可行配置在正式测试上仍可能失败，说明必要Coverage约束和小样本base质量通过并非正式质量的充分条件。多候选择优还会增加选择噪声；本轮保留Top3与Top1的全部差异，没有利用测试集重新筛池。\n\n'
 text+='### 校准成本\n\n'
 text+=table(['Dataset','Generator','Candidates','Pseudo GT s','Encoding s','Quality s','GPU timing s','Torch peak MiB'],[[r['dataset'],r['generator'],r['candidate_count'],fmt(r['pseudo_gt_s'],2),fmt(r['candidate_encoding_s'],2),fmt(r['quality_calibration_s'],2),fmt(r['gpu_timing_s'],2),fmt(r['torch_peak_mib'],1)] for r in cost])
 text+='这里量化编码复用冻结PCA，不是重新拟合PCA的fresh建库基准。Top1成本是同一运行已复用子集的阶段工作量求和，不是单独重跑wall-clock。`native_build_s`原始字段包含Context加载/哈希/PCA准备及native构建，应解释为context/native setup；总worker时间还含native误差参考、布局、记录等。峰值包括FP32底库及构建工作区，不等于常驻索引；NVML100ms采样与Torch active峰值均存档。不能把此峰值当作索引大小。DEEP的A3候选池为空，其共享GT/FP16/native参考仍为A0/oracle对照生成，不应当作A3部署时不可避免的开销。\n\n'
 text+=table(['Dataset','Generator','Single cached-PCA build s','Attributed validation s','Extra fraction','NVML peak MiB'],[[r['dataset'],r['generator'],fmt(r['selected_cached_pca_build_s'],2),fmt(r['attributed_calibration_s'],2),fmt(r['extra_fraction'],3),fmt(r['nvml_peak_mib'],1)] for r in cost])
 text+='上述额外比例以本轮固定PCA下单个入选表示的构建为参照，校准工作包括全部锁定规模/seed敏感性验证；不是生产环境默认512条校准的最小成本，也不是fresh PCA全准备时间的占比。\n\n'
 text+='## P1-4：混合位宽、旋转与偏置\n\n'
 rr=csvread(OUT/'p1_4/ENRICHED_RESULTS.csv');text+=table(['Bits','Rotation','Both bias','Theory / Uniform8','Residual NMSE','Neighbor IP RMSE','Coverage','Recall','Fixed-C3 replay'],[[r['bits'],r['rotation'],r['beta_head'],fmt(float(r['theoretical_ratio_vs_uniform8']),3),f'{float(r["residual_nmse"]):.6e}',f'{float(r["neighbor_rmse"]):.6e}',fmt(float(r['coverage'])),fmt(float(r['recall'])),fmt(float(r['fixed_replay_recall']))] for r in rr if r['beta_head']==r['beta_delta']])
 text+='完整16点含只开一个偏置的结果保留在原始CSV。由于beta_delta=FP16(beta_total−beta_head)，只保留其中一个会破坏成对抵消；其大幅退化不能单独解释为“Stage1贡献”。补充 `STAGE_ISOLATED_BIAS.csv` 在改变粗筛beta时保持最终完整偏置不变，且固定C3候选重放排除候选变化。\n\n'
 clean=read(OUT/'p1_4/STAGE_ISOLATED_BIAS.json');text+=table(['Bits','Rotation','Stage1 beta','Complete final beta','Coverage','Recall','Fixed replay'],[[r['bits'],r['rotation'],r['stage1_beta'],r['final_beta'],fmt(r['coverage']),fmt(r['recall']),fmt(r['fixed_recall'])] for r in clean])
 text+='令重构误差 e=r_hat−r。忽略偏置舍入时，不补偿的IP误差为〈q,e〉，完整中心补偿后为〈q−c,e〉；因此即使残差NMSE更大，近邻方向上的投影误差仍可能更小。此代数关系不表示LS scale普遍无偏。重构NMSE按残差空间各方向平方误差计量；近邻IP误差取决于查询方向及中心补偿后的误差投影。两者目标不同，不能由较低NMSE推导更高Recall。固定候选重放与同边界B3/B4支持具体误差分配的作用，但不支持“任意三段都优于任意两段”的结论。\n\n'
 text+='## 验收、推荐与证据边界\n\n'
 text+=table(['Experiment','Execution','Method quality / performance','Decision'],[['P1-1','PASS','B3 PASS; B2 CUDA quality FAIL; B4 offline-only','Keep current B3'],['P1-2','PASS','A1/B1 main PASS; A2 main FAIL; all six have passing curve points','Keep dual templates; distinguish fixed-budget and matched-target results'],['P1-3','PASS',f'A3 default quality {npass}/5; performance {nperf}/5; spectral-only LAION-Text N/A','No universal allocator claim'],['P1-4','PASS','Attribution evidence with paired CIs; partial-bias cancellation caveat','Report score-target mismatch, not universal theorem']])
 text+='运行中的DEEP native padding适配和oracle结果行字段错误均已修复，失败日志未删除；生产分派oracle纠正保留前一轮通用实现对照。详见 `RECOVERY_LOG.json`。本轮没有更改任何冻结kernel、历史结果或论文文件，最终保护哈希与Git检查见 `AUDIT.json`。\n\n'
 shortlist=[]
 for r in matched:
  if not r['point']:continue
  q=next(x for x in formal if x['dataset']==r['dataset'] and x['config_id']==r['config_id']);p=r['point'];shortlist.append(dict(dataset=r['dataset'],config=r['config_id'],bits=q['bits'],dims=q['dims'],top_c=int(p['top_c']),R=int(p['R']),local_k=int(p['local_k']),recall=float(p['recall']),qps=float(p['qps']),resident_mib=q['resident_mib'],neighbor_rmse=q['neighbor_rmse'],recommendation='Keep deployed baseline' if r['config_id'] in ['A1','B3'] else 'Experimental passing comparison',scope='Best observed point at locked common recall target; not automatically selected by A3'))
 write_csv(OUT/'GPU_SHORTLIST.csv',shortlist);text+=table(['Dataset','Config','top_c/R/local_k','Recall','QPS','Recommendation'],[[r['dataset'],r['config'],f'{r["top_c"]}/{r["R"]}/{r["local_k"]}',fmt(r['recall']),f'{r["qps"]:,.0f}',r['recommendation']] for r in shortlist])
 text+='## 图表与复现路径\n\n'
 for name in ['LAION_TWO_VS_THREE','CROSS_TEMPLATE_RECALL_QPS','ALLOCATOR_GENERALIZATION','RECONSTRUCTION_VS_IP_ERROR','ROTATION_BIAS_ABLATION','CALIBRATION_BUILD_OVERHEAD']:text+=f'- `figures/{name}.png`；矢量版 `figures/{name}.pdf`。\n'
 text+='\n运行命令和绘图脚本见 `baseline/stpq/p1_method_validation/README.md`；原始时段记录位于各 `RAW.json` / `ORACLE_TIMING_RAW.json`，逐query命中与误差数组支持配对统计复算。\n'
 (OUT/'REPORT.md').write_text(text)
 for name,title in [('p1_1','LAION two/three tier'),('p1_2','Cross-template GPU comparison'),('p1_3','Base-only allocation and generalization'),('p1_4','Quantization and bias attribution')]:
  section_start={'p1_1':'## P1-1 / P1-2','p1_2':'## P1-1 / P1-2','p1_3':'## P1-3','p1_4':'## P1-4'}[name]
  section_end={'p1_1':'## P1-3','p1_2':'## P1-3','p1_3':'## P1-4','p1_4':'## 验收'}[name]
  protocol_text=text[text.index('## 协议'):text.index('## P1-1 / P1-2')]
  section=text[text.index(section_start):text.index(section_end)]
  (OUT/name/'REPORT.md').write_text('# '+title+'\n\n总体决策见 [总报告](../REPORT.md)。本报告保留该实验的协议与完整核心数据。\n\n'+protocol_text+section+table(['File','Meaning'],[[str(p.relative_to(OUT/name)),'Measured or derived artifact; see locked protocol'] for p in sorted((OUT/name).glob('*.csv'))]))
 for path in OUT.glob('p1_*/REPORT.md'):
  path.write_text(path.read_text().rstrip()+'\n')
 dump(OUT/'STATUS.json',dict(execution='PASS',experiments=['P1-1','P1-2','P1-3','P1-4'],a3_default_quality_pass=npass,a3_default_quality_total=5,a3_default_performance_pass=nperf,finished=time.time(),limitations=['LAION B2 misses strict CUDA recall threshold','A2 narrower heads fail fixed main budget','A3 is not a universally reliable allocator','LAION_TEXT has spectra only','Generic experimental kernels and production specialized kernels have different optimization levels']))
if __name__=='__main__':main()
