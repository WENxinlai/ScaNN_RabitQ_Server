from .collect import *
from .diagnose_results import describe,paired_cal
from .plot import plot
def fmt(x,pat='.3f'):
    if x is None:return '—'
    if isinstance(x,(tuple,list)):return '/'.join(map(str,x)) or 'cuVS'
    if isinstance(x,(float,np.floating)):return format(x,pat)
    return str(x)
def md(headers,rows):
    return '\n'.join(['| '+' | '.join(str(x) for x in h)+' |' for h in [headers,['---']*len(headers),*rows]])
def report():
    z=aggregate()
    totals,cor,errors,sensitivity=describe(z)
    cal=paired_cal()
    plot(z,cal,sensitivity)
    t=z['TARGETS'];b=z['BUILD_SUMMARY'];meta=locked('SELECTOR_LOCK')
    summary=md(['Budget','Method','Reached / 15','≥90% / 15','≥95% / 15','All targets ≥90% / 5'],[[x['budget'],x['method'],x['abs_hits'],x['pass90'],x['pass95'],x['datasets_90']] for x in totals])
    outcomes=[];evidence=[]
    for pct in (120,100):
        for d in DATASETS:
            direct=[x for x in t if x['dataset']==d and x['method']=='direct' and x['budget']==pct]
            s=direct[0].get('s')
            request=meta['choices'][d][str(pct)]
            cols=[x for x in cal if x['dataset']==d and x['budget']==pct]
            selection=request['s']
            outcomes.append([config(s)['average_bits'] if s else 100,pct,d,fmt(s) if s else 'REJECT',fmt(config(s)['average_bits']) if s else '—',fmt(resident(locked(d+'/BASE')['meta'],s)/2**20, '.1f') if s else '—',', '.join(f"{a['C']}/{a['R']}" for a in direct if 'C' in a) or '—',fmt(cols[0]['median']),fmt(cols[1]['median'])])
            for x in direct:
                def look(method):return next(y for y in t if y['dataset']==d and y['budget']==pct and y['target']==x['target'] and y['method']==method)
                y=look('sweep')
                evidence.append([pct,d,x['target'],fmt(x.get('recall'),'.5f'),fmt(x.get('qps'),'.0f'),fmt(x.get('ret_ratio')),fmt(x.get('speed_ratio')),fmt(x.get('speed_lo')),fmt(y.get('recall'),'.5f'),fmt(y.get('ret_ratio')),x['status']])
    decisions=md(['Budget','Dataset','h/m/t','Bits','MiB','C/R by target','P5 s','P7 s'],[x[1:] for x in sorted(outcomes)])
    metrics_table=md(['Budget','Dataset','Goal','Direct R@10','QPS','Ret.','vs cuVS','CI low','Sweep R@10','Sweep ret.','Direct status'],evidence)
    costs=md(['Dataset','Budget','Ready / 5','cuVS s','Manual s','Auto attempt s','Δ s','Ratio','95% CI','Split drift / 5','Fresh misses / checks'],[[x['dataset'],x['budget'],x['success'],fmt(x['cuVS']),fmt(x.get('manual')),fmt(x['auto_attempt']),fmt(x.get('increment')),fmt(x.get('ratio')),fmt(x.get('lo'))+'–'+fmt(x.get('hi')),x['drift'],str(x['qa_miss'])+'/'+str(x['qa_checks'])] for x in b])
    spectrum=md(['Dataset','Indexes','Unique h','E1 vs S/U','E2 vs S/U','E vs RMSE','E vs rerank loss'],[[x['dataset'],x['indices'],x['widths']]+[fmt(x[k]) for k in ['e1_survival','e2_survival','e_rmse','e_loss']] for x in cor])
    sampled=md(['Case','Time s','Saved s','Split flips / 14','Reject','Miss / checked','Neighbors removed','Global Δ pp','Subset Δ pp'],[[x['case'],fmt(x['seconds']),fmt(x['saved']),x['flips'],x['reject'],f"{x['heldout_fail']}/{x['heldout_checked']}",fmt(x['removed']),fmt(x['global_pp']),fmt(x['sub_pp'])] for x in sensitivity])
    signals=md(['Dataset','C','R','h','m','t','Scans','U','A','S','Recall','QPS'],[[x['dataset'],x['C'],x['R'],*x['s'],fmt(x['scans'],'.0f'),*[fmt(x[k],'.5f') for k in ['U','A','S','recall']],fmt(x['qps'],'.0f')] for x in z['GRID'] if x['dataset']=='COHERE' and x['s'] in [[160,288,320],[192,192,384]] and x['C'] in (96,128) and x['R']==128])
    checks=[]
    for d in DATASETS:
        a=read(OUT/d/'VALIDATION.json');p=read(OUT/d/'PROBE.json')
        checks.append([d,max(abs(r['delta_pp']) for r in p[3]['production']),max(abs(r['diff_pp']) for r in a['points']),min(r['overlap'] for r in a['points']),sum(r['diff'] for r in a['ranks']),a['tiny_diff'],a['full_set_diff']])
    score=md(['Dataset','P5 Δ pp','Joint Δ pp','Min Top-R overlap','C order diffs','Tiny GT diff','Global set diff'],checks)
    a=[x for x in b if x['success']==5]
    matched=[x for x in z['MODEL_CHECK'] if x['budget']==120]
    precision=lambda k:np.mean([abs(x['formal']-x[k])*100 for x in matched])
    risk=md(['Dataset','Budget','Goal','Replay','Actual','Class','Cost only retention'],[[x['dataset'],x['budget'],x['target'],fmt(x['replay'],'.5f'),fmt(x['direct'],'.5f'),x['issue'],fmt(x['cost_only_retention'])] for x in errors if x['issue']!='PASS'])
    info=locked('DEVICE_MODEL')
    tail=f"""
## 1. 选择、查询与成本分开判定

100 与 120 分别为 cuVS individual 实际常驻字节的 100% 和 120%。目标依次为 DEEP、DBpedia 的 0.95 / 0.97，Cohere 的 0.96517，GIST 的 0.912，LAION 各划分的 0.95 / 0.95814 / 0.97。拒选保留分母。P5 一列使用旧规则的切分，本轮 V5G 编码后扫参。P5 没有自动查询参数能力，公平的切分对照是 sweep。主方法 direct 使用事前绑定的查询参数。

{decisions}

各划分决策及消融见 FIRST_ROUND.csv、JOINT.json 和 SELECTOR_LOCK.json。主表按平均码长升序，P5 与 P7 为同卡交替校准中位数。与 P5 相比，P7 改用全库近邻、联合搜索和有限候选回放。校准不等于完整建库，50/80/100 ms 都只用于探索。

{metrics_table}

保持率分母为同预算单一固定参考。先逐目标找最高达标 QPS，再最大化各索引的最小保持率，平局优先小显存和小 h、m。只用同轮独立交错复测作正式比值。复测存在波动，保持率可能超过 1。未达到同目标时不计算倍数。CI 下界大于 1 才视为相对 cuVS 明确提速。TARGETS.csv 包含两侧区间、查询配对差和各自的参数。无共同参考与没有单目标结果须分开解释。

### 失败归因

{risk}

Cost only retention 是在同切分、同目标、有完整预测且正式已达标的交集中，用成本模型最小点的实测 QPS 除以该交集最高实测 QPS。它隔离成本排序误差。该事后诊断没有参与选型。未达标但 sweep 可达时优先归为参数预测失败，固定切分达标但保持率不足单列。FAILURE_ATTRIBUTION.csv 同时保存参考点与重放值。

## 2. 频谱和三段的证据

{signals}

{ spectrum }

共同工作点 C=64、R=128。U、A、S 分别为路由、簇内、合并后的全库 Top10 覆盖。前两列 Pearson 相关在同一划分同一 h 先对切分求均值，后两列按索引统计。POOLED 为描述性合并，LAION 有三份，不能当作五个独立样本的泛化统计。E1、E2 在单集通常随宽度同向变化，相关高不足以建立跨集可用阈值。E 的单位是重构误差能量，需通过近邻间隔假设映射到排名风险。120% 档与正式点重合的 {len(matched)} 条回放记录，谱加间隔估计和真实候选回放对正式 Recall 的平均绝对偏差分别为 {precision('pred'):.3f}、{precision('replay'):.3f} pp。不同查询分布带来的偏差仍在。MODEL_CHECK.csv 为匹配范围，ENERGY_CHECK.csv 核验互斥底库残差，HISTORY.csv 的空字段表示未归档。旧曲线及 P6 少数 V5G 点均不参与正式比值。

## 3. 校准工程与抽样

{score}

P5 以探测簇内 Top10 为分母。七划分探测深度 C=64、R=128 的旧规则依次测原版、Dense、Grouped 和共享前缀。EQUIVALENCE.csv 区分 GT 顺序差和集合差，GT_DIAG.json 记录原始 ID 及 FP64 复核。Joint 列用入选宽度与 C≤256 的生产 Stage 1 对照，独立全库核验为前 8 个伪查询。两阶段比较的容差都是 0.05 pp。近似子库固定原路由，无补邻居，未进入探测簇的真邻居仍计入全库分母。

{sampled}

时间为 14 个请求单因素诊断的中位数，节省取各请求配对差的中位数，可能因扩大 C 或改变回放数量而为负。子库偏差先按每划分共同 h/C/R 格点取均值，再取请求中位数。Miss 是已给出参数且有互斥验证结果的目标失败数，拒选单列。采样检验没有改动正式规则。BIAS.csv 按竞争池和 GT 分列各级覆盖，SENSITIVITY.csv 保留最坏偏差。模型未使用跨数据集拟合参数，硬件表只使用无标签合成微基准，耗时 {info['hardware_s']:.2f} 秒，分段标定 {info['calibration_s']:.2f} 秒。更换 GPU 需重新标定。

## 4. 从零建库

{costs}

每轮从 GPU 归一化 FP32 底库开始，重做原生 K=2000、20 轮、seed 137、最多 512K 训练样本的分区。STPQ 独立抽取 100K 残差、seed 100 拟合未中心化二阶矩。自动先产生当轮切分，手动用该切分自行重新训练。各方法一轮预热，五次交替。Auto attempt 包含拒选尝试，拒选不计为就绪。Δ 为可配对自动减手动的中位数，Ratio 为自动除原生的配对比中位数，区间按五轮重采样。{len(a)} 个请求完整建成五轮，其中 {sum(x['passed'] for x in a)} 个比值≤1、{sum(x['ratio']<=1.10 for x in a)} 个≤1.10、{sum(x['stable'] for x in a)} 个区间上界低于 1。手动与自动独立重建会产生分区波动，净差包含这种波动。拆解与峰值见 BUILD.json、BUILD_SUMMARY.csv、CALIBRATION_PAIRED.csv 和各划分 PROFILE.csv。复用前缀到编码的开关未启用，不主张已经收回这部分成本。

## 5. 范围与复现

共 {meta['points']} 个正式曲线点。选择前只允许 base、中心、标签、PCA、工作负载、预算与合成模型。DBpedia 共用源文件，只按 base 行号 gather。算法详见 METHOD.md。按七个划分分进程、分卡；同组固定一张 V100。全批 GPU FP32 到原始 ID，含全部在线工作，排除传输、建库、GT 和 JIT。曲线按固定索引分组，复测时跨索引交错。正反各五轮，时段预热两次、同步计时三次。速度按时段、质量按查询配对 bootstrap 2000 次，区间为逐点结果。复测仍用原查询，不是新域验证。

保留原生 cuVS 重复查询命中不同触发的失败记录。恢复时重新测量该索引，用首次质量结果做判断，并记录另外两次命中与哈希。精确相等断言仍用于 STPQ。AGENTS 默认 PNG，本轮用户明确要求同时交付 PDF。无论文、生产 kernel 或历史结果改动。复现入口见代码目录 README.md 和 run.sh。
"""
    findings = """
**建议保留自动切分与固定索引扫参作为论文证据。直接推荐查询参数和从零建库领先两项均未通过。** 五集按全目标计分，LAION 须三个划分全部通过。下表每档 15 个目标实例，保持率分母是同预算固定参考的交错复测 QPS。

- 120% 档全部给出推荐。直接使用时有 8 个目标召回不足，另有 1 个吞吐不足。保持自动切分不变、允许查询扫参后，15 个目标都达到 90% 保持率，最低为 DBpedia 的 90.91%。用同一 V5G 后端重测 P5 切分仅 5 个通过。P5 拒选了 LAION 三个划分。
- 100% 档两种规则均拒选 LAION 三个划分。参考池在每个划分都只有 0.95 可达，未找到覆盖三个目标的单一索引。其余四集 P7 切分扫参 5/6 通过，DBpedia 在 0.97 仅保留 86.21%，同档 P5 切分为 90.68%。等显存下未证实联合方法更好。
- 11 个完成全部五轮建库的请求均慢于 cuVS。120% 档从零建库配对比为 1.13–1.38。校准仍需 0.329–1.434 秒，未达到 100 ms 探索线。优先缩短共享投影扫描及候选回放，并用互斥底库样本检验查询参数的质量余量。
"""
    if OUT.name!='run_20261223_01':
        findings=''
    header='# P7 · 固定索引与多目标查询参数联合验证\n\n'+findings+'\n'+summary+'\n\n'
    if findings:
        tail=tail.replace('### 失败归因',"""### 失败归因

- DBpedia 的两个 120% 档推荐点，路由覆盖只有 0.9418 和 0.9675，已低于目标。伪查询上的校准结果高估了正式路由质量。保持索引不变，C 从 64/128 提到 96/256 后均可达标。
- LAION 的 224D 前段在 120% 档三个划分都可用。直接推荐只通过 3/9。其余六点的候选覆盖 S 均超过目标，但不足以吸收精排损失。如 S100 在 32/128 时 S=0.95638，精排后仅 0.94796。S102 的三个目标全部失守。校准回放通过不能保证正式查询通过。
- DEEP 的 0.97 推荐在 64/64 达到 0.9723，但只保留 88.63% 吞吐。同切分的 64/32 达到 0.9710 且保留 100%。成本排序与估计可行域的影响应分开检查。""")
        tail=tail.replace('## 3. 校准工程与抽样',"""在 Cohere，R=128 下的 160/288/320 需 C=128 才在上述两档达标。192/192/384 在 C=96 达标，每查询扫描从 67,140 降至 50,359，曲线吞吐从 307,214 到 330,696。两切分的中尾段也变化，不能把全部收益归于头宽。120% 自动切分 192/512/64 的独立复测保持率为 99.78%。以上结果支持让不同头宽竞争。

平方谱对粗筛保留的合并相关高于普通谱。失真代理与近邻误差的相关高于与精排损失的相关。每个 LAION 划分仅有两个头宽，绝对相关为 1 没有泛化含义。不能将相关系数当成达标概率。分数噪声按单向量方差 E/D、两名差值方差 2E/D 计算。

## 3. 校准工程与抽样""")
        tail=tail.replace('## 4. 从零建库',"""64 与 128 条伪查询分别节省 281 与 188 ms，但均改变了 6/14 个切分。PCA 子库移除约 89.8% 真近邻，子库自身 GT 覆盖偏高 2.84 pp，全库 GT 覆盖下降 75.65 pp。整簇抽样 200 和 400 分别保留 10% 和 20% 簇。互斥验证只覆盖 C≤256，两个整簇对照分别有 9 和 3 个已推荐目标未回查，不能用已查部分证明可靠性。正式方案使用全库竞争。

P5 原版、Dense、Grouped、Shared 的相同任务比较见 CALIBRATION.csv。旧规则 14 项切分或拒选均复现。Grouped 在 GIST、Dense 在 S100 各有两个 GT 位置不同，集合相同。CALIBRATION_PAIRED.csv 是另采的交错时段，未使用的分项以 0 占位。联合校准在 DBpedia 的投影扫描和回放分别为 578 和 548 ms，精确 GT 78 ms。LAION 120% 档扫描约 370–373 ms。分项中位数不可当作一次总计时相加。

## 4. 从零建库""")
        tail=tail.replace('## 5. 范围与复现',"""120% 档的 35 次重建有 26 次切分与冻结分区不同。按当轮推荐参数回查，75 个目标实例有 38 个召回未达标。分区随机性与选择波动同时存在，未隔离各自贡献。冻结分区的切分扫参成绩不能代表每次新建都能达标。100% 档 LAION 的三组失败包含扩大 C 后的开销，不计算成功建库时间比。

## 5. 范围与复现""")
    (OUT/'REPORT.md').write_text(header+tail)
if __name__=='__main__':report()
