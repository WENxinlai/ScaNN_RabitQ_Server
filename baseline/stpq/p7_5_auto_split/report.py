"""Build the paper-facing report from audited observations. No selection."""
from .common import *
def data(name):return table(OUT/(name+'.csv'))
def rows(seq,**filters):return [r for r in seq if all(r[k]==str(v) for k,v in filters.items())]
def flag(r,k):return int(r.get(k)=='True')
def yes(seq,k):return sum(flag(r,k) for r in seq)
def lo(seq,k):return min(float(r[k]) for r in seq if r.get(k))
def ratio(x):return f'{100*float(x):.2f}%' if x!='' else '—'
def shape(s):return '/'.join(map(str,ast.literal_eval(s))) if s else '拒选'
def num(x,k,p=3):return f'{float(x[k]):.{p}f}' if x.get(k) else '—'
def col(seq,k):return [float(r[k]) for r in seq if r.get(k)]
def run():
    t=data('TARGETS');fr=data('FRESH_TARGETS');tr=data('FRESH_TRIALS');b=data('BUILD_SUMMARY')
    cal=data('CALIBRATION_SUMMARY');ab=data('ABLATION_EXTENDED');w=data('WINDOWS')
    assert len(fr)==225 and len(tr)==105 and len(t)==210
    lines=[];add=lines.append
    def grid(header,body):
        add('| '+' | '.join(header.split())+' |\n|'+'---|'*len(header.split())+'\n'+'\n'.join('| '+' | '.join(map(str,r))+' |' for r in body))
    main=rows(fr,method='main');legacy=rows(fr,method='p7');maintr=rows(tr,method='main')
    a=rows(data('SUMMARY'),budget=120,method='main')[0]
    v=rows(data('SUMMARY'),budget=100,method='main')[0]
    assert all(lock75(d+'/DECISIONS')['main']=='B' for d in DATASETS)
    n= yes(main,'passed');m=yes(maintr,'passed');p=yes(legacy,'direct_fail');q=yes(legacy,'recovered')
    ack=[]
    for name,val,den,threshold,challenge in [
      ('120% recall + fixed index QPS',int(a['passed']),15,15,15),('100% datasets',int(v['datasets']),5,4,5),
      ('120% actual <= cuVS and passing',int(a['same_memory']),5,4,5),
      ('120% fresh targets',n,75,68,72),('120% fresh all goals',m,35,32,34),
      ('build ratio <= 1.10',sum(float(r['ratio_median'])<=1.1 for r in b),7,7,7)]:
        high=int(a['pass95']) if name.startswith('120% recall') else sum(float(r['ratio_median'])<=1 for r in b) if name.startswith('build') else val
        ack.append(dict(metric=name,n=den,basic_value=val,basic_min=threshold,basic='PASS' if val>=threshold else 'FAIL',
                        challenge_value=high,challenge_min=challenge,challenge='PASS' if high>=challenge else 'FAIL'))
    csv_write(OUT/'ACCEPTANCE.csv',ack)
    add('# P7.5 · 固定三段切分的显存与重建验证')
    add('## 可直接汇报的结论')
    grid('问题 观测 结论',[
      ['旧 P7 的失败',f'旧 38 次无可重放状态。本轮同实例 P7 直接推荐失败 {p} 次，扫参恢复 {q} 次','区分参数选择与切分可达性，不回填旧结果'],
      ['纯频谱能否替代校准','120% 档 A 通过 2/5 集，混合 B 通过 5/5 集','保留频谱筛选和小批底库校准'],
      ['主档查询','B 的 15 个目标全部达标，最差实测保持率 '+ratio(lo(rows(t,method='main',budget=120),'ret_ratio')),'达到 95% 挑战值，依赖固定索引后的真实扫参'],
      ['常驻显存','120% 档实际不超过 cuVS 且通过 0/5 集，100% 档通过 4/5 集','放宽上限会用掉额外空间，主档节省目标失败'],
      ['从零重建',f'{n}/75 目标可达，{m}/35 次建库全目标可达，{yes(maintr,"changed")}/35 次切分不同','切分变化独立统计'],
      ['完整建库','3/7 划分的配对时间比 ≤1.10，1/7 ≤1','没有一个划分的置信区间上界小于 1']])
    add('论文建议保留 **E2 确定邻近宽度、128 条底库伪查询、必要时有限回放、部署仅全量编码一次**。当前证据支持把查询参数扫参单独记为评价成本。纯谱拒选和 0.97 高召回吞吐损失限制了它作为唯一方案的可行性。实际等显存优先值得预注册验证，本轮未把两种预算事后拼成一个新算法。')
    add('## 1　历史证据与归因')
    add((OUT/'EVIDENCE.md').read_text().split('\n',1)[1].strip())
    add('旧样本 37/75 只衡量逐次直接推荐。原始 P7_LONG.csv 按目标列出档位、相同切分在冻结池中的可查工作点和缺失项。P7 在固定分区上按原样重复、换伪查询、重拟合 PCA、重新分区各 3 次。下表的计数是三次产生的不同切分数。')
    control=data('CONTROL_SUMMARY')
    grid('Partition Fixed Seed PCA Repartition Min-purity Min-subspace128',[
        [d,*[len({x['s'] for x in rows(control,dataset=d,kind=k)}) for k in ('frozen','seed','pca','partition')],
        *[f'{lo(rows(control,dataset=d,kind="partition"),k):.3f}' for k in ['row_purity','subspace_128']]] for d in ('DEEP256','DBPEDIA','LAION_S100')])
    add('按共同成员列联表区分编号置换与实际归属变化。子空间一致度为前缀基交叉矩阵的平方 Frobenius 范数除以维数，符号翻转不改变该量。CONTROL_SUMMARY.csv 含谱变化、主轴和边界谱隙及可比较的头两名代价差。SAMPLE_DRIFT.csv 用保留状态重算 35 次样本来源。随机抽样固定原始行号，大小分层、大小与范数联合分层会因分区改变而换样。分层核对用 CPU FP32，在七份冻结输入上均与原样本完全吻合。未保存的旧逐轮候选差距和跨分区反事实无法从哈希重建。')
    add('## 2　协议与证据范围')
    add('以 P7 a5abf723 的输入、分区、PCA 和 M1/CF/P11 V5G Gather 为准。K=2000，32D 正分段，前段最多 256D。GT 为归一化全库严格原始 ID Top10。GIST 保留零向量映射，其余版本见 EXPERIMENT_LOCK.json。DBpedia、DEEP-256、GIST 各 1K 查询，Cohere 和三个 LAION 图像划分各 10K。两个显存上限独立应用，参考只计真实可行字节。常驻含码字、尺度、偏置、中心、变换、ID 和 offsets，分配清单在各曲线 JSON。原始查询到 GPU 原始 ID 同步计时，含在线全流程，排除上传、建库、JIT 及审计，无 FP32 底库重排。')
    add('先锁定规则、五折参数和各请求切分，评测进程再读正式查询。聚类后选型只能打开白名单底库二进制。DBpedia 的底库按冻结 base IDs 提取。首次重建因读保护拦截刚写入的状态文件而中断，改成在写入前对序列化字节求哈希，保留原锁、RECOVERY.json 和未计入的预热记录，重新封存 V2 后完整重跑。修复时尚未读取新正式查询，切分和策略未改。' if (OUT/'RECOVERY.json').exists() else '按预注册规则分离选择与评测进程。')
    add('五折留一仅用训练折底库轨迹。互斥验证样本 256 条，验证分数为预测保持率，未用正式性能选择路线。三个 LAION 划分始终在同折，须同时通过。窗口、随机 128、离散档、硬件表预先固定，折内选择路线、阈值及 ε。平局采用 A 优先的成本顺序。每折 B 的归一化失真阈值均为 0.00025，ε=0。DBpedia 留出时 E2=0.90，其他折 0.95。全五集拟合的部署参数见 FOLDS.json 的 deployment，尚无独立域验证。')
    add('## 3　频谱、候选和消融')
    add('固定 C=64、R=128，以 H(S)/H(U) 表示路由后粗筛存活率。相同前段的存活先合并，精排分析按切分统计，邻对只比较同数据集同前段的不同 m。相关系数为描述性汇总。LODO MAE 为按数据集等权线性拟合、七个留出划分误差的简单均值，见 SPECTRAL_TEST.csv。')
    spec=data('SPECTRAL_TEST')
    grid('Proxy Outcome N Pearson Spearman Neighbor-order LODO-MAE',[[r['feature'],r['label'],r['n'],num(r,'pearson'),num(r,'spearman'),ratio(r['ordered']),
        '%.4g'%np.mean(col([x for x in rows(spec,feature=r['feature'],label=r['label']) if x['dataset']!='pooled'],'LODO_linear_MAE'))] for r in rows(spec,dataset='pooled')])
    add('E2 对粗筛存活的跨集线性解释比 E1 强，但不能告诉我们需要探测多少簇。固定 h 的 39 个非平局相邻对中，D 对 RMSE 排序全部正确，对精排损失只有 32/36。GIST 160/448/352 增大中段到 480 时预测失真下降而精排损失增加。HEAD_ROUNDING.csv 的合成高斯 FP16 项约占中尾预测误差的 %.3f%% 至 %.3f%%，仅反映舍入规模，未单独改线上头段。'%(100*lo(data('HEAD_ROUNDING'),'relative_fp16'),100*max(col(data('HEAD_ROUNDING'),'relative_fp16'))))
    grid('Cap Window Ref-h Exists90 Exists95 Unknown90 Proxy90 Unmeasured',[[pct,k if k<8 else 'All',yes(z,'hit_h'),len(rows(z,exists90='YES')),len(rows(z,exists95='YES')),len(rows(z,exists90='UNKNOWN')),sum(x>=.9 for x in col(z,'proxy_grid_ret')),len(rows(z,status='UNMEASURED'))] for pct in [100,120] for k in (1,2,3,5,8) for z in [rows(w,budget=pct,k=k,route='B')]])
    add('每行分母为 7。窗口含参考 h、存在已测好切分、预测单独选对分别统计。Proxy90 为离线不回放的单窗口结果。缺曲线保留未知。120% 下 3 个宽度均含参考 h，但单靠窗口内预测仍会选错中尾段或拒选。')
    cases=['analytic','gpu_step','gpu_C','gpu_M','traffic_step','sample_random_256_100','sample_size_128_100','sample_joint_128_100','B_bits_0','B_equal_0']+[f'B_tolerance_{v}' for v in EPS]
    grid('Case Selected Observed ≥90% Unknown Rejected',[[k,len(z)-len(rows(z,status='REJECT')),len(rows(z,status='OBSERVED'))+len(rows(z,status='DIAGNOSTIC')),sum(x>=.9 for x in col(z,'grid_ret')),len(rows(z,status='UNMEASURED')),len(rows(z,status='REJECT'))] for k in cases for z in [rows(ab,budget=120,case=k)]])
    mono=data('MONOTONICITY');smooth=data('INTERPOLATION')
    add(f'消融按单因素复用 C≤256 轨迹。主池冻结后按底库消融清单内的出现次数降序、切分字典序破同分，每个划分最多补两个缺失控制切分。独立诊断 409 点只用来解释消融，未进入主池或改动验收分母。上述用 120% 档发现网格，未做逐消融独立复测。显存偏好行用所有合法宽度的预筛端点，不与三宽主策略直接相减。预测相邻档 {int(sum(col(mono,"adjacent")))} 对中有 {int(sum(col(mono,"decreasing")))} 对下降、{int(sum(col(mono,"flat")))} 对持平。同一前段的不同 m 多次入表，频次不代表独立样本。只在相邻上升跨越时插值，保留实点，无外推。INTERPOLATION.csv 的留中间档诊断用真实前缀统计和预测精排损失。C 与 M 的平均绝对误差分别为 '+ '、'.join('%.5f'%np.mean([abs(float(x['observed'])-float(x['estimated'])) for x in rows(smooth,unit=k)]) for k in ('C','scans'))+'。COST_RANK.csv 对共同可达的实测切分检查模型排序，未命中候选的损失另见 ABLATION_STATUS.csv。')
    add('抽样比较含随机 64/128/256 × seed 42/100/2026，128 条的两种分层使用 seed 100。与默认 256 条随机样本的重合、抽样和全库 GT 时间见 PROXY_ABLATIONS.csv。各抽样分支均保留完整竞争池。分层在冻结样本与重建样本的平均重合率分别为 '+ '、'.join(ratio(np.mean(col([x for x in data('SAMPLE_DRIFT') if int(x['trial'])],k))) for k in ['size_overlap','joint_overlap'])+'，无法保证换分区后伪查询也不变。')
    add('## 4　选型成本与窗口收缩')
    grid('Partition A-ms P7-ms All-ms B-ms h-all→B Pairs-M GT-ms Scan-ms Replay-ms',[
        [d,*[f'{float(e["seconds"])*1000:.2f}' for e in (aa,p7r,full,x)],f'{int(float(full["max_h"]))}→{int(float(x["max_h"]))}',f'{float(x["pairs"])/1e6:.2f}',*[f'{float(x[k])*1000:.1f}' for k in ('exact','project_scan','replay')]]
        for d in DATASETS for aa,p7r,full,x in [[rows(cal,dataset=d,budget=120,method=k)[0] for k in ('A','p7','full','B')]]])
    add('B 和全宽 B 均为 128 条伪查询，P7 为 256 条。每次重新抽样和计算精确 GT，预热 1 次、交替 5 次。表中各项取独立中位数。投影与扫描是同一统计段。最多只减到窗口最大宽度，仍处理前面的 32D 块。同一批查询的探测向量对数一般不变。GIST 从 256D 缩至 128D，校准约省 62 ms。DBpedia 缩至 192D 仍回放 4 套，校准比全宽略慢。实际访问、归并档数和回放编码行数见 CALIBRATION_TRIALS.csv，P7 未直接记录的回放数量留空。')
    add('## 5　冻结分区验收与显存')
    grid('Cap Method Selected Recall-pass ≥90% ≥95% Datasets ≤cuVS+pass',[[x[k] for k in ['budget','method','selected','reached','passed','pass95','datasets','same_memory']] for x in data('SUMMARY') if x['method']!='main'])
    add('各预算 15 个目标。先从有限网格中找每目标最快达标点，再选最差相对速度最高的单一固定切分为参考。分母来自同预算同目标独立交错复测。低于阈值、没有参考或拒选均不计通过。相同工作点去重，保持率 100% 有时源于与参考共用同一点。两种口径不能混淆。')
    result=[]
    for pct in [120,100]:
        r=rows(t,method='main',budget=pct)
        for d in sorted(DATASETS,key=lambda s:float(rows(r,dataset=s)[0]['bits'] or 'inf')):
            a0=rows(r,dataset=d);x=a0[0]
            result.append(dict(budget=pct,dataset=d,bits=x['bits'],s=shape(x['s']),mib=x['mib'],relative=x['mem_ratio'],
                goals=len(a0),reached=sum(float(y['recall'] or 0)>=float(y['target']) for y in a0),
                min_ret=min(col(a0,'ret_ratio'),default=None),min_speed=min(col(a0,'speed_ratio'),default=None),
                status='PASS' if all(y['status']=='PASS' for y in a0) else next(y['status'] for y in a0 if y['status']!='PASS')))
    csv_write(OUT/'MAIN.csv',result)
    grid('Cap Partition Bits Split MiB vs-cuVS Reached Worst-QPS Min-× Status',[[x['budget'],x['dataset'],num(x,'bits',2),x['s'],num(x,'mib',1),ratio(x['relative']),f"{x['reached']}/{x['goals']}",ratio(x['min_ret']) if x['min_ret'] else '—',f"{x['min_speed']:.2f}" if x['min_speed'] else '—',x['status']] for x in result])
    add('Min-× 为同目标相对 cuVS 最低速度比。每个目标独立查找同一套索引的整数工作点。原 2,571 个 P7 点加新 268 个，旧 G41 数据不参与。56 个独立配对点以正反序各 5 轮、每时段 2 预热和 3 计时，取 10 个组均值的中位数。逐点配对 2,000 次 bootstrap，CI 未校正多重比较。相同测试查询重复测速不构成新测试集。')
    grid('Partition Target C/R Recall QPS Retention-[95%CI] vs-cuVS-[95%CI]',[[x['dataset'],x['target'],x['C']+'/'+x['R'],x['recall'],num(x,'qps',0),*[f"{num(x,p+'_ratio')} [{num(x,p+'_lo')}, {num(x,p+'_hi')}]" for p in ['ret','speed']]] for x in rows(t,budget=120,method='main')])
    add('A 在 LAION 三个划分拒选。DEEP 和 DBpedia 的 A 均达到 0.97，但保持率只有 87.6% 和 85.2%。Cohere、GIST 的 A 均通过。P7 在扩展池的两个 120% 吞吐失败点均来自 LAION S101。新网格只改变了 S101 的 0.95814 和 0.97 两个 120% 目标上界。原池分母和新池分母均保存在 TARGETS.csv 的 old 和 ret 列。')
    add('### 同一个 120% 参考下，使用 100% 预算的 B')
    small=rows(data('SAME_DENOMINATOR'),method='B')
    grid('Partition Smaller Larger Saved-MiB Worst-retention',[[d,shape(z[0]['small']),shape(z[0]['large']),num(z[0],'saved_mib',1),ratio(lo(z,'ratio')) if col(z,'ratio') else '—'] for d in DATASETS for z in [rows(small,dataset=d)]])
    add('这是两个预设预算的事后配对诊断，未据此改选。DEEP 的 0.97 保持率点估计超过 90%，但置信下界低于 90%。DBpedia 在 120% 下选了 m=1312，100% 下 m=960 已有充分竞争力，发现网格中 m=576 的参考还更省。Cohere 同为 8 bit/dim 的 h=160 与 192 在 C=96、R=128 下扫描相同的 50,359 条，Recall 分别为 0.96221 和 0.96649。前者要到 C=128 才跨过目标。GIST 有 31 个查询的第 10、11 名为完全相同的向量，保留严格 ID。cuVS 的复测质量取首个，三次命中波动见 NATIVE_REPEATS.csv。')
    add('## 6　同次分区的扫参恢复与稳定性')
    grid('Partition Direct-miss Recovered P7-reached B-reached B-builds B-change Worst-retention Transfer-miss',[
      [d,yes(l,'direct_fail'),yes(l,'recovered'),f"{yes(l,'passed')}/{len(l)}",f"{yes(z,'passed')}/{len(z)}",f"{yes(k,'passed')}/5",yes(k,'changed'),ratio(lo(z,'retention')) if col(z,'retention') else '—',
       f"{sum(float(x['transfer_recall'])<float(x['target']) for x in tr0)}/{len(tr0)}"]
      for d in DATASETS for l,z,k in [(rows(legacy,dataset=d),rows(main,dataset=d),rows(maintr,dataset=d))] for tr0 in [[x for x in z if x.get('transfer_recall')]]])
    add(f"重建后 P7 直接推荐失败 {p} 次。同一索引扫参后恢复 {q} 次，其中 {sum(flag(x,'recovered') and float(x.get('retention') or 0)<.9 for x in legacy)} 次吞吐低于重建配对参考的 90%。P7.5 的 {75-n} 次目标未达与 {35-m} 次整库未通过分开计算。Transfer 仅限在冻结分区上有同形状达标点的实例，缺失不当失败。")
    add('每轮自动索引按该轮真实中心、成员、PCA 重放，逐张量摘要一致才开始扫参。P7 使用同一状态另行决策。重建配对参考只含两种策略和冻结参考的同分区实测候选，另有失败时的预锁对照。Worst-retention 用该实例的发现网格，分母不是冻结分区 Oracle。完整命中、路由及各级损失、替代切分和固定参数迁移见 FRESH_TARGETS.csv。重建主验收仅考察扫参后的绝对 Recall 与预算。')
    grid('Method Split-changed Builds All-targets Reached ≥90%-paired',[[method,change,len(sub),yes(sub,'passed'),f"{yes(target,'passed')}/{len(target)}",sum(v>=.9 for v in col(target,'retention'))] for method in ('main','p7') for change in ['True','False'] for sub in [rows(tr,method=method,changed=change)] for target in [rows(fr,method=method,changed=change)]])
    add('## 7　从零建库与验收')
    grid('Partition cuVS-s Manual-s Auto-s Selection-s Net-s Ratio 95%-CI Peak-MiB',[[x['dataset'],*[num(x,k+'_median') for k in ('cuVS','manual','automatic','selector','net','ratio')],f"[{num(x,'ratio_low')}, {num(x,'ratio_high')}]",num(x,'peak',0)] for x in b])
    add('各自从 GPU 已归一化 FP32 底库起步，每轮按原生协议重分区，最多 512K 样本、20 轮、seed 137。STPQ 重新采样 100K 残差做二阶矩 PCA，seed 100。自动输出同轮手动切分，因此自动先于手动，cuVS 穿插轮换。每路径完整预热一次，正式五次。比值和净增量按轮配对后取中位数，分项不相加。峰值为自动路径最大 NVML 进程 MiB，10 ms 采样可能遗漏瞬时峰值。手动与自动独立重建，净增量还含分区波动。')
    sweep=data('SWEEP_COST')
    add('耗时单列，按卡累加而非并行墙钟。新增冻结曲线、独立复测和重建扫参的查询计时时段分别为 '+ '、'.join(f'{sum(float(x["measurement_wall_s"]) for x in sweep if f(x)):.1f} s' for f in (lambda x:x['scope']=='new',lambda x:x['file']=='PAIRED.json',lambda x:x['scope'].startswith('fresh_')))+'。含时段预热，排除建库和质量诊断。额外消融诊断时段共 %.1f s。原有 2,571 点本轮未重测整网格。'%sum(col(data('SUPPLEMENT_COST'),'seconds'))+'')
    grid('Metric Basic Result Challenge Result',[[x['metric'],f"{x['basic_value']}/{x['n']} ≥ {x['basic_min']}",x['basic'],f"{x['challenge_value']}/{x['n']} ≥ {x['challenge_min']}",x['challenge']] for x in ack])
    add('挑战档冻结查询看 95% 保持率，建库看耗时比 ≤1。自动分区与编码整体的主要额外开销是底库校准。DBpedia 需要优先控制回放量，Cohere 和 LAION 的投影扫描值得单独优化。建议下轮只验证显存优先和减少回放带来的影响，避免将本轮看到的最佳切分写进选择规则。')
    add('复现入口见 baseline/stpq/p7_5_auto_split/README.md 与 run.sh。协议、方法、输入哈希和失败重启见 PROTOCOL.md、METHOD.md、EXPERIMENT_LOCK.json、SELECTOR_LOCK*.json 与 RECOVERY.json。AUDIT.json 独立记录执行检查和工作区保护。所有图位于 figures/，各有 PNG 和 PDF。')
    (OUT/'REPORT.md').write_text('\n\n'.join(lines)+'\n')
if __name__=='__main__':run()
