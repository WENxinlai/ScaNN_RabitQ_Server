"""Generate research reports from observations, including negative results."""
from .common import *

def fmt(v):
    if v is None or v=='':return '—'
    if isinstance(v,bool):return 'PASS' if v else 'FAIL'
    if isinstance(v,float):return f'{v:.6g}'
    return str(v).replace('|','/').replace('\n',' ')
def table(rows,cols):
    return '| '+' | '.join(label for _,label in cols)+' |\n| '+' | '.join('---' for _ in cols)+' |\n'+''.join('| '+' | '.join(fmt(r.get(k)) for k,_ in cols)+' |\n' for r in rows)+'\n'
def loadcsv(name):return list(csv.DictReader((OUT/name).open()))
def main():
    a=read(OUT/'ANALYSIS.json');audit=read(OUT/'AUDIT.json');p=lock();selected=read(OUT/'constrained_allocator/SELECTION_LOCK.json')['selected']
    u=a['uniform'];w=a['width'];minima=a['minima'];uniform_cols=[('config_id','Config'),('bits','Bits'),('dims','Dims'),('resident_MiB','Resident MiB'),
        ('neighbor_IP_RMSE','Neighbor IP RMSE'),('neighbor_IP_RMSE_vs_cuvs','RMSE / cuVS'),('stage1_GT_coverage','Coverage@R'),('final_recall','Recall@10'),
        ('recall_loss_vs_full_fp16_pp','Loss pp'),('quality_pass','Recall pass'),('RMSE_pass','RMSE pass')]
    us='# P0-1：同宽度 Uniform8 / Mixed Precision 对照\n\n'
    us+='四个配置完整执行。B0/B1 均未通过召回与 RMSE 门槛，B2/B3 均通过。实验执行 PASS 与方案效果 FAIL 分开记录。\n\n'+table(u,uniform_cols)
    us+='## 控制变量与存储\n\n所有方案平均码字 8 bit/dim、Stage 1 256D、R=256、local_k=32、top_c=32，完整 LAION 10K 查询。B0/B2 使用相同 256/256 边界及旋转；B1/B3 使用相同 128/128/256 边界及旋转，变换 SHA256 逐字相同。B0/B2 与 B1/B3 的跨组比较同时改变段数/旋转，不能全部归因于位宽。\n\n'
    us+=table(u,[('config_id','Config'),('average_bits_per_dim','Payload bit/dim'),('stage1_code_bytes_per_vector','Stage1 code B/vec'),('stage2_code_bytes_per_vector','Stage2 code B/vec'),
        ('scale_bytes_per_vector','Scale B/vec'),('resident_bytes','Resident bytes'),('resident_ratio_vs_cuvs','Memory / cuVS'),('theoretical_distortion','Theory distortion'),
        ('theoretical_distortion_vs_uniform8','Theory / Uniform8'),('measured_residual_NMSE','Residual NMSE'),('stage1_neighbor_IP_RMSE','Stage1 neighbor RMSE')])
    us+='Resident 完整计入码字、每非 FP16 段 4B scale、两份 FP16 β 共4B、IDs、offsets、centers、cluster sizes、P′、非零与零向量映射。离线展开的 FP32/FP16 残差、原底库及查询属于验证工作区，不属于部署索引。\n\n'
    us+='## 配对差值与归因\n\n'+table(u,[('config_id','Config'),('recall_delta_vs_B3_pp','Recall delta vs B3 pp'),('paired_bootstrap_low_pp','95% CI low pp'),('paired_bootstrap_high_pp','95% CI high pp'),('stage1_loss_pp','Relative FP16 Stage1 loss pp'),('stage2_loss_pp','Stage2 loss pp')])
    us+='按 query 配对重采样 2000 次，seed=100。B3 相对 B1 提升 **0.096 pp**，95% CI **[0.066975, 0.129] pp**；相对 B2 提升 **0.018 pp**，95% CI **[-0.007, 0.043] pp**，后者不支持显著优势。四组 Stage1 coverage 仅相差0.004 pp，主要精度差别发生在完整表示精排。B2 仅高于质量线0.002 pp，后续 CUDA 归约/舍入可能改变是否达标，不能提前承诺部署通过。\n\n'
    us+='**代理目标存在明确错位**：B3理论失真为Uniform8的1.1529倍，实测残差NMSE为5.4443e-5，甚至高于B1的4.3128e-5；但B3近邻IP RMSE更低、Recall更高。全残差重构MSE与带中心偏置补偿的近邻内积误差并非同一目标，不能用前者的最优性直接保证后者。当前四组没有单独关闭β，因此只能确认目标排序不一致，不能把全部差异单独归因于β。\n\n'
    us+='## 固定 tau=0.90 的语义去重诊断\n\n真值使用精确 GT Top1 的 FP64 内积；预测使用实际近似返回结果的最高近似分数，不做精确 witness 修复。该口径与历史 host-to-host 去重性能实验有区别，不报 QPS。近阈值固定窗口 |GT max IP−0.90|≤0.01。\n\n'
    diag=[dict(config_id=r['config_id'],**d) for r in u for d in r['diagnostics']]
    us+=table(diag,[('config_id','Config'),('group','Subset'),('n','N'),('TP','TP'),('FP','FP'),('FN','FN'),('TN','TN'),('Precision','Precision'),('Recall','Recall'),('classification_flips','Flips'),('returned_witness_score_rmse','Witness score RMSE'),('global_max_score_rmse','Global-max score RMSE')])
    us+='四个配置均找回2238条真重复查询；B0/B2各1个假阳性，B1/B3为0。这个阈值诊断没有证明 Uniform8 可替代高精度 Top10 检索；其 Recall@10 和近邻 RMSE 仍不达标。Global-max 误差还包含检索遗漏，不能当作纯量化误差。\n\n'
    refs=read(OUT/'uniform_study/UNIFORM_COMPARISON.json')['references'];archive=read(PRIOR/'offline/LAION/configs/D512B8_D0B0_D0B0_S1/RESULT.json')
    us+='## 归档参考（不参与新的同宽度四组对照）\n\n'
    us+=f"Full FP16 Recall={p['full_fp16']['LAION']:.5f}；cuVS individual 近邻 RMSE=1.0477612467251752e-4，原生主点 Recall=0.9599816667。历史 Uniform8 单段512D Stage1：Recall={archive['final_recall10']:.5f}，RMSE={archive['neighbor_rmse']:.8g}。512D参考的粗排信息量不同，不能用其结果替代本轮256D公平比较。\n\n"
    us+=table(refs,[('path','Archived source'),('sha256','SHA256')])
    (OUT/'uniform_study/REPORT.md').write_text(us.rstrip()+'\n')

    cs='# P0-2：执行约束分配器\n\n原始 S0 三集选型完全复现，4/7/8/10-bit 高斯常数逐值相同；同输入独立CPU进程重跑，全部候选、选型、标定文件及解压后的整数网格逐字相同。初次CPU分配器先运行自身隔离/标定自检；随后完整CPU/GPU preflight结束，再做独立进程重跑验证，见REPLAY_VERIFICATION.json。所有命名模板6313个切分、完整整数位宽空间695240个执行映射候选均保留（含不可行点）。\n\n'
    cs+='D(θ)=Σ c(b)·Σλ(segment)·4⁻ᵇ；FP16 理论失真记0，真实舍入并非0。谱来自冻结未中心化残差二阶矩，未混用 Section 3 的中心化协方差。高斯标定 seed100、8192×256、41档rho∈[0.55,1]、最优余弦截断+FP32 LS scale，整数2–15-bit，14/15-bit中间码用int32。\n\n'
    cs+='S0=原规则（η=.70、Mode A 必须优于均匀8bit且优先A）；S1=仅完整显存；S2=再加payload≤8bit/dim；S3=再加E1≥.70；S4=再加Stage1≤256D；S5=再加冻结kernel支持。S1–S5 不优先A，统一最小化理论失真。其最佳点的 deployment_status 始终按完整S4/S5判定，故S1行选型PASS与部署INFEASIBLE可以同时成立。\n\n'
    cs+=table([r for r in selected if r['rule'] in ['S0','S1','S2','S3','S4','S5'] and r['scope'] in ['original','A','B','A_or_B']],
        [('dataset','Dataset'),('rule','Rule'),('scope','Scope'),('candidate_count','Count'),('status','Selection'),('bits','Bits'),('dims','Dims'),('stage1_dim','Stage1 D'),('theoretical_distortion','Distortion'),('ratio_vs_uniform8','Ratio / U8'),('deployment_status','Deployment')])
    cs+='## S4 独立预期复核\n\n'+table(audit['S4_expected_check'],[('dataset','Dataset'),('mode','Mode'),('count','Feasible count'),('dims','Best dims'),('status','Check')])
    cs+='LAION 新约束自动找回128/128/256。Cohere/GIST 的Mode A重新进入可行域，但跨模式纯失真最优仍是B；其B形状并非当前CUDA支持。S5只能选择Cohere A160/288/320与GIST A128/576/256，说明“形状可执行”仍不能保证检索质量。\n\n'
    cs+='## 每项约束对候选数量的影响\n\n'+table(loadcsv('constrained_allocator/FEASIBILITY_SUMMARY.csv'),[('dataset','Dataset'),('rule','Rule'),('scope','Scope'),('count','Count')])
    cs+='## 相近模板及固定LAION 256D对照\n\n'+table([r for r in selected if r['rule'] not in ['S0','S1','S2','S3','S4','S5']],
        [('dataset','Dataset'),('rule','Rule'),('template','Template'),('scope','Scope'),('candidate_count','Count'),('status','Status'),('dims','Dims'),('stage1_dim','Stage1 D'),('ratio_vs_uniform8','Ratio / U8'),('deployment_status','Deployment')])
    cs+='## 全整数三段理论下界\n\n'+table(loadcsv('constrained_allocator/INTEGER_LOWER_BOUNDS.csv'),[('dataset','Dataset'),('execution_layout','Layout'),('candidate_count','Count'),('bits','Bits'),('dims','Dims'),('stage1_dim','Stage1 D'),('ratio_vs_uniform8','Ratio / U8')])
    cs+='以上是同存储/码长/E1/256D约束下理论下界，未做其查询质量验证，也不等于可部署配置。全部候选见ALL_INTEGER_CANDIDATES.csv.gz。\n\n'
    cs+='## 真实kernel边界与隔离审计\n\nMode A：FP16 head≤256且16对齐，中段uint8/远尾uint4且各维度4对齐，R≤128；本轮切分统一32对齐。Mode B：当前固定512D、128/128/256、160/128/224B stride、256D粗排、R≤256。两者local_k∈{12,16,32,64,128}、top_c≤2000；共享内存上界和源码SHA见KERNEL_SUPPORT_AUDIT.json。不能把Cohere/GIST上的B理论点标成DEPLOYABLE_NOW。\n\nDEPLOYABLE_NOW是静态CUDA形状兼容；冻结build.py本身只构建指定主点，其他A切分可能还需Python布局适配，本轮没有新CUDA实测。选择器文件访问白名单只有SPECTRA_ONLY.json和旧base-only SELECTION_LOCK.json，query/GT/Recall/QPS文件均未读取，禁止路径自检已阻断；新SELECTION_LOCK已封存SHA256。\n'
    (OUT/'constrained_allocator/REPORT.md').write_text(cs)

    ws='# P0-3：宽度、谱覆盖率与两阶段质量\n\nPCA与真实STPQ各18点全部完成。真实STPQ三集最小达标宽度为256/192/160D；PCA诊断LAION在已锁定的≤256D网格中无达标点。二者评分表示不同，分别报告。\n\n'
    ws+='## 定义与固定表示\n\nPCA诊断：原PCA前h主轴，无跨边界旋转，FP16粗排操作数、FP32累加及匹配β_head；Top-R上使用原坐标全维FP16底库和FP16查询做FP32内积精排。其显存不受8bit约束。STPQ：完整码字、P′、FP16 β_total固定，只调整前缀和匹配β_head/β_delta；完整表示仍按历史离线FP32查询估计器精排。不能把PCA与STPQ最终Recall之差全部归因于粗排宽度。\n\n实际投影能量=tr(Wᵀdiag(λ)W)/Σλ，分数方差代理=||Wᵀdiag(λ)W||²_F/Σλ²，W=PᵀP′[:,:h]。切入旋转段的点同时保存名义PCA E1/E2和真实投影值。FP16段保持原PCA轴，无随机旋转。memory_read_proxy只统计逻辑候选码字字节/向量，未计cache共享、解包、scale/β等开销，不是硬件DRAM实测或QPS。\n\n'
    wc=[('dataset','Dataset'),('stage1_dim','h'),('E1','Nominal E1'),('E2','Nominal E2'),('actual_projected_energy','Actual E1'),('actual_projected_score_variance_proxy','Actual score proxy'),('cuts_rotated_segment','Inside rotation'),('stage1_neighbor_IP_RMSE','Head RMSE'),('route_GT_coverage','Route cov'),('stage1_GT_coverage','Stage1 cov'),('final_recall','Recall'),('recall_loss_vs_full_fp16_pp','Loss pp'),('memory_read_proxy','Code B/vec proxy'),('quality_pass','Quality')]
    for experiment in ['PCA','STPQ']:ws+='## '+experiment+' 全部观测点\n\n'+table(sorted([r for r in w if r['experiment']==experiment],key=lambda r:(DS.index(r['dataset']),r['stage1_dim'])),wc)
    ws+='## 实际最小达标宽度\n\n'+table(minima,[('experiment','Experiment'),('dataset','Dataset'),('status','Status'),('minimum_width','Minimum h'),('E1','E1'),('E2','E2'),('recall','Recall')])
    ws+='这里的最小值仅指预先锁定的离散宽度网格；没有扫描更细宽度或>256D。原始Full FP16基准使用对应离线归档精确值LAION=.96014、Cohere=.96717、GIST=.91400，故门槛为.95814/.96517/.91200；与P1展示的.96716/.91390差别分别为.001/.010pp，均有记录，没有混用。\n\n'
    ws+='## η=.70 与 .77 的实际选择\n\n'+table([r for r in a['thresholds'] if r['metric']=='E1' and r['threshold'] in [.7,.77]],
        [('experiment','Experiment'),('dataset','Dataset'),('threshold','η'),('selected_width','Selected h'),('selected_recall','Recall'),('selected_loss_pp','Loss pp'),('selected_quality_pass','Quality'),('extra_width','Extra h')])
    ws+='## 跨数据集预测\n\n'+table(a['predictors'],[('experiment','Experiment'),('predictor','Predictor'),('pooled_quality_AUC','Pooled quality AUC'),('n','Points'),('positives','Passing points')])
    ws+='此处混合三个数据集计算达标分类AUC，不依赖同一数据集内两个单调谱指标的Spearman相关性。E1优于E2，但仅有3个数据集，不能作为独立泛化结论。实际Stage1分数RMSE依赖查询，是事后诊断而非可供base-only分配器读取的输入。\n\n'
    examples=[]
    for metric,t in [('E1',.70),('E1',.77),('E2',.94),('E2',.98)]:
        rr=[r for r in a['thresholds'] if r['experiment']=='STPQ' and r['metric']==metric and r['threshold']==t]
        examples.append(dict(metric=metric,threshold=t,widths=[r['selected_width'] for r in rr],FFR=rr[0]['false_feasible_rate'],FIR=rr[0]['false_infeasible_rate'],passing_datasets=sum(r['selected_quality_pass'] is True for r in rr),extra_dims=[r['extra_width'] for r in rr]))
    ws+=table(examples,[('metric','Metric'),('threshold','Threshold'),('widths','Selected widths L/C/G'),('FFR','False feasible rate'),('FIR','False infeasible rate'),('passing_datasets','Passing datasets /3'),('extra_dims','Extra dimensions L/C/G')])
    ws+='负额外维度表示选得过窄，不能当成已达标的扫描节省；None表示无可行宽度。\n\n'
    good=[]
    for experiment in ['PCA','STPQ']:
        for metric in ['E1','E2','actual_projected_energy']:
            for t in sorted(set(r['threshold'] for r in a['thresholds'] if r['experiment']==experiment and r['metric']==metric)):
                rr=[r for r in a['thresholds'] if r['experiment']==experiment and r['metric']==metric and r['threshold']==t]
                if all(r['selected_quality_pass'] for r in rr):good.append(dict(experiment=experiment,metric=metric,threshold=t,widths=[r['selected_width'] for r in rr],FFR=rr[0]['false_feasible_rate'],FIR=rr[0]['false_infeasible_rate']))
    ws+='固定阈值使当前三集全部达标的组合：\n\n'+table(good,[('experiment','Experiment'),('metric','Metric'),('threshold','Threshold'),('widths','LAION / COHERE / GIST h'),('FFR','FFR'),('FIR','FIR')])
    ws+='只有STPQ的E1/真实投影能量.76与.77满足；E2没有覆盖三集的统一阈值。PCA组LAION本身没有达标宽度，所以不存在全三集达标阈值。完整预注册阈值及不可行点见ENERGY_THRESHOLD_SWEEP.csv；FFR=FP/(TP+FP)，FIR=FN/(TN+FN)，标准FPR/FNR也单列。\n\n'
    ws+='## Leave-one-dataset-out（探索性）\n\n'+table([r for r in a['lodo'] if r['metric'] in ['E1','E2']],
        [('experiment','Experiment'),('metric','Metric'),('heldout','Held out'),('selected_threshold','Training-only threshold'),('selected_width','Test h'),('heldout_recall','Test Recall'),('heldout_loss_pp','Test loss pp'),('heldout_quality_pass','Test quality'),('status','Width feasibility')])
    ws+='每折只在另两集选阈值，先最小化假可行数量，再假不可行数量，再额外宽度、较低阈值。STPQ E1在留出GIST时选择.75→128D，损失.45pp而失败；留出LAION/Cohere通过。E2留出LAION时无可行宽度、留出GIST时选择96D且失败。当前数据不支持把.77写成已验证的普适常数。下一步可预先锁定小规模base-only伪查询/方向误差校准，在新数据集外测；本轮未执行或证实其有效性。\n\n'
    ws+='## 损失分解与配对不确定性\n\n每query验证Final≤Stage1≤Route，并验证1−Final=(1−Route)+(Route−Stage1)+(Stage1−Final)。GIST零向量作为零分必选候选在Top-R前统一加入，Route同时保留原始路由覆盖与加入强制零候选后的有效覆盖。相对FP16分解采用(FP16−Stage1)+(Stage1−Final)，前项允许为负；不能与绝对路由损失混淆。\n\n'
    ws+=table([r for r in w if r['experiment']=='STPQ'],[('dataset','Dataset'),('stage1_dim','h'),('route_loss_pp','Route loss pp'),('stage1_pruning_loss_pp','Pruning loss pp'),('stage2_ranking_loss_pp','Ranking loss pp'),('recall_delta_vs_deployed_pp','Delta vs deployed pp'),('paired_bootstrap_low_pp','95% CI low'),('paired_bootstrap_high_pp','95% CI high')])
    ws+='GIST只有1000个query，小差值不能直接称显著。PCA LAION h256 coverage=.95984但最终=.95601，Stage2净损失.383pp；这是全维FP16诊断表示在该候选集合上的结果，不应据此声称PCA前缀能量不足或STPQ精排更慢。真实STPQ h256 coverage=.95983、最终=.95834，Stage2损失.149pp。\n\n'
    ws+='## 原部署补偿公式复现\n\n'+table(audit['historical_kernel_compensation_replay'],[('dataset','Dataset'),('mode','Archived scoring formula'),('stage1_GT_coverage','Coverage'),('final_recall','Offline replay Recall')])
    ws+='LAION/Cohere额外按Stage1 FP16查询/候选分数+尾段+delta复算；GIST按FP32头部补偿+direct total复算。主分析仍使用统一历史离线完整表示+beta_head+beta_delta评分。此复现是公式数值对照，不是新CUDA实测。\n'
    (OUT/'width_sensitivity/REPORT.md').write_text(ws)

    report='# STPQ P0：执行感知分配与Stage-1质量验证\n\n## Executive Summary\n\n'
    report+='1. **[8,8]暂不能替代当前模板**：同256D粗排下Recall=.95741、RMSE/cuVS=1.076，双门槛均失败。\n2. **同边界[8,8,8]对照确认混合位宽有质量收益**：[10,8,7] Recall提升.096pp，配对95%CI [.066975,.129]pp；Stage1覆盖几乎不变，主要来自精排。\n3. **[9,7]有竞争力**：Recall=.95816、RMSE/cuVS=.817、511.208MiB，均达标；但召回余量只有.002pp。与[10,8,7]差值CI含0，不能宣称三段显著优于该两段方案。\n4. **硬件约束修复LAION自动选型**：S4自动得到128/128/256；S0三个历史结果及预期S4候选数全部复现。\n5. **可执行不等于粗筛质量合格**：Cohere/GIST的S5理论最优A头部只有160/128D；完整重构失真目标未约束Top-R候选丢失。固定表示的宽度消融分别损失.509/.45pp，提示需独立粗筛约束，不能将这些宽度结果冒充不同切分的实测结果。\n6. **本轮E1优于E2**：真实STPQ跨集达标AUC为1.000对.9375；原η=.70三集选择的宽度均失败。\n7. **仍没有可靠泛化阈值**：.76/.77在当前三集通过，但E1的留一验证2/3通过，GIST失败；PCA诊断LAION≤256D无达标点。\n8. **下一轮优先验证[9,7]，保留[10,8,7]正式基线**；Cohere/GIST保留192/160D当前配置，较宽点仅作成本—精度对照。所有成本均为离线proxy，无新QPS结论。\n\n'
    report+='## 实验协议与复现\n\n起始commit `'+p['start_commit']+'`，分支main。全局锁SHA256 `'+sha(OUT/'EXPERIMENT_LOCK.json')+'`，锁定时间Unix '+str(p['created_epoch'])+'，读取query/GT数组发生在锁定之后。Python3.10.20、PyTorch2.6.0+cu124、CUDA12.4、V100-SXM2-32GB；关闭TF32与FP16降精度归约，worker各4CPU线程。P0-1与P0-3自动分配两张空闲V100、CPU分配器独立执行，PID/UUID/时间/失败尝试见launches、logs与AUDIT.json。\n\n'
    report+='LAION990448×512 / Cohere1000000×768 / GIST1000000×960（GIST10零底库行不编码）。固定cuVS K2000原生分区、PCA、非零映射、L2路由与Top100误差pairs；完整10K/10K/1K查询。预算32/256/32、96/128/32、64/64/16。seed100、冻结分段QR、41档截断+FP32 LS scale、实际紧凑码字解包、FP16粗筛输入+FP32累加，两份FP16偏置共4B/vec。原FP32底库只用于编码和精确误差真值，不参与正式候选排序/精排。\n\n'
    report+='Full FP16原始离线参考=.96014/.96717/.91400；展示值与精确归档差异明确保留。理论谱为未中心化二阶矩，固定PCA和分区不重新训练。FP16理论失真0只是代理模型假设；误差计算与FP16诊断均保留真实舍入。完整输入路径及文件/数组SHA、源码SHA见AUDIT.json及各INPUTS.json/FILE_ACCESS_AUDIT.json。\n\n'
    report+='## P0-1 核心结果\n\n'+table(u,uniform_cols)+'详细字节、NMSE、统计CI、阈值诊断与归档来源见 [P0-1报告](uniform_study/REPORT.md)。\n\n'
    report+='## P0-2 核心结果\n\n'+table([r for r in selected if (r['rule']=='S0' or r['rule'] in ['S4','S5'] and r['scope']=='A_or_B')],
        [('dataset','Dataset'),('rule','Rule'),('mode','Mode'),('dims','Dims'),('stage1_dim','Stage1 D'),('theoretical_distortion','Theory distortion'),('deployment_status','Deployment')])
    report+='S4跨模式选型不是按数据集硬编码；S5剔除了当前不能直接运行的Cohere/GIST Mode B。S4 A/B逐模式最优及完整11模板枚举/整数下界见 [分配器报告](constrained_allocator/REPORT.md)。新选型不反向读取查询质量。\n\n'
    report+='## P0-3 核心结果\n\n'+table(minima,[('experiment','Experiment'),('dataset','Dataset'),('status','Status'),('minimum_width','Minimum h'),('E1','E1'),('E2','E2'),('recall','Recall')])+table(a['predictors'],[('experiment','Experiment'),('predictor','Predictor'),('pooled_quality_AUC','AUC')])
    report+='宽度全表、旋转子空间投影值、阈值扫描、LODO、置信区间与损失分解见 [宽度报告](width_sensitivity/REPORT.md)。额外维度是逻辑成本proxy，未换算成吞吐。\n\n'
    report+='## 验收汇总\n\n'+table(audit['checks'],[('item','Requirement'),('target','Target'),('actual','Observed'),('status','Status')])
    report+='执行层全部完成；方法失败保留：Uniform8两点、PCA LAION所有已测宽度、低宽度点、部分阈值/LODO预测，以及全部不可行形状。启动阶段曾遇NumPy bool JSON序列化错误，已修复新增公共写入器并保留失败日志；未改变候选/seed/预算。GPU驱动约274MiB空闲保留量导致初始调度等待，后以无进程+≤512MiB识别空闲；没有终止外部任务。历史文件哈希保护检查通过。\n\n'
    report+='## 下一阶段GPU实验推荐\n\n'+table(a['shortlist'],[('dataset','Dataset'),('mode','Config'),('stage1_dim','Stage1 D'),('resident_MiB','Resident MiB'),('measured_recall','Recall'),('measured_RMSE','RMSE'),('stage1_bytes','Code B/vec proxy'),('current_kernel_support','Kernel'),('proxy_pareto','Proxy Pareto'),('recommendation','Recommendation')])
    report+='[9,7]需要新的9-bit头部解包及256/256两段边界；Uniform8需要相应执行边界，但本轮检索质量不合格，只保留独立消融。[10,8,7]保留正式模板更稳妥，不过理由应为已验证的质量/部署折衷，不能宣称位宽理论唯一最优。Cohere/GIST增加粗筛宽度会进入量化中段，需要新解包与Stage2补偿边界；禁止将其标为现有FP16头kernel直接可用。本轮没有开发这些kernel或测QPS。\n\n'
    report+='## 图表路径\n\n'
    for fig in sorted((OUT/'figures').glob('*.png')):report+=f'- [{fig.stem} PNG](figures/{fig.name}) / [PDF](figures/{fig.with_suffix(".pdf").name})\n'
    report+='\n本次按用户明确要求同时输出PDF矢量与高分辨率PNG，覆盖旧PNG-only默认约定。图2/3/5将PCA诊断与真实STPQ分别成图，不平滑、不插值、不虚构QPS。所有实验代码/结果都在本轮独立目录，未修改生产kernel、历史报告或论文。\n'
    (OUT/'REPORT.md').write_text(report)
    print(table(u,uniform_cols));print(table(minima,[('experiment','Experiment'),('dataset','Dataset'),('minimum_width','Minimum h'),('recall','Recall'),('status','Status')]))
if __name__=='__main__':main()
