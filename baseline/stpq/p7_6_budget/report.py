from .common import *
def tab(name):
    return table(OUT/(name+'.csv'))
def fmt(n,spec='.3f'):
    if n is None or n=='':return '—'
    return format(float(n),spec)
def shape(s):
    return '/'.join(map(str,ast.literal_eval(s))) if s else '拒选'
def pct(x):
    return fmt(float(x)*100,'.2f')+'%' if x else '—'
def main():
    output=[]
    put=output.append
    def grid(headers,rows):
        put('| '+' | '.join(headers)+' |')
        put('|'+'---|'*len(headers))
        for row in rows:put('| '+' | '.join(str(x) for x in row)+' |')
        put('')
    mt=tab('MAIN');ds=tab('BY_SPLIT');st=tab('STABILITY');fresh=tab('FRESH_TARGETS')
    totals=tab('ACCEPTANCE');b=tab('BUILD_SUMMARY');cost=tab('CUMULATIVE')
    sav=tab('SAVINGS');delta=tab('DELTA')
    sel=lock75('SELECTOR_LOCK')
    q=lambda name:next(x['actual'] for x in totals if x['item']==name)
    put('# P7.6 · 两级预算的 STPQ 自动切分\n')
    put('**推荐冻结 V2，作为 P8 的候选对照，保留 V0 回退。** 本轮未启动 P8，也没有替换生产默认。冻结分区使用同一个 120% 参考池。选择器只输出切分，C/R 来自独立网格，部署仍需提供查询参数。\n')
    put(f"冻结分区 15 个目标全部达到绝对召回和 90% 保持率，14 个达到 95%。最弱点为 Cohere 的 93.46%。4/5 数据集显存不超过 cuVS，只有 LAION 三划分进入第二层。重建后绝对召回通过 {q('rebuild absolute')}/75，同时达到 90% 吞吐保持率的有 {q('rebuild >=90%')}/75。整次建库通过 {q('complete builds')}/35。**未通过重建联合性能和七划分建库目标**，LAION 三个划分建库均超过 1.10 倍。\n")
    grid(['Split','Tier','h/m/t','bit/dim','MiB','vs cuVS','Min QPS kept','Build ratio','Fresh recall','Fresh ≥90%'],[
        (x['dataset'],x['tier'],shape(x['s']),fmt(x['bits']),fmt(x['mib'],'.2f'),pct(x['rel']),pct(x['min_ret']),fmt(x['paired_build']),x['fresh_recall']+'/'+x['n_fresh'],x['fresh90']+'/'+x['n_fresh']) for x in ds])
    put('四个等显存数据集的五轮重建均停在第一层。LAION 的第一层在冻结分区最高可用前段为 160D，扩窗后仍然没有同一切分预测能覆盖全部目标，于是第二层引入 224D。该结论只描述已搜索的集合。S102 第三轮新分区例外，选了第一层的 160/32/320。\n')
    put('## 实测与验收\n')
    grid(['Metric','Count','Basic','Challenge','Basic status','Challenge status'],[(x['item'],x['actual']+'/'+x['denominator'],x['minimum'],x['challenge'],x['basic'],x['stretch']) for x in totals])
    put('冻结 95% 保持率和建库 1.00 倍是单列的挑战指标。按目标、按建库和按数据集分别判定。LAION 需要所有划分通过。\n')
    weighted=tab('EQUAL_WEIGHT')
    put('对每个数据集内部按目标汇总，再对五集等权，重建绝对召回达标率为 '+pct(np.mean([float(x['fresh_ratio']) for x in weighted]))+'，联合达标率为 '+pct(np.mean([float(x['fresh90_ratio']) for x in weighted]))+'。\n')
    put('## 1　冻结分区与独立复测\n')
    put('先在 P7.5 的 2,839 个冻结网格点内按各目标取最快实测达标点，再由单一固定索引最大化相对各目标上界的最坏保持率。V2 没有新增切分，409 个补充诊断点没有混入参考池。独立复测去重后共 '+str(sum(len(lock75(d+'/RETEST')['points']) for d in DATASETS))+' 点。GPU FP32 查询至 GPU 原始 Top10 ID，含所有在线操作，不读原始库重排。正反序五轮，每时段两次预热加三次同步计时。以十个时段均值的中位数计算 QPS。表中区间按时段配对重采样 2,000 次。按查询重采样的召回差区间见 TARGETS.csv。\n')
    def ci(x,key):return fmt(x[key+'_ratio'])+' ['+fmt(x[key+'_lo'])+', '+fmt(x[key+'_hi'])+']'
    grid(['Split','Goal','C/R','Recall@10','QPS','Ref h/m/t','QPS kept [95% CI]','vs cuVS [95% CI]'],[
        (x['dataset'],x['target'],x['C']+'/'+x['R'],x['recall'],fmt(x['qps'],',.0f'),shape(x['reference']),ci(x,'ret'),ci(x,'speed')) for x in mt])
    put('保持率以点估计判定。DEEP 的 0.97 目标区间跨过 90%，不能据此宣称统计非劣。参考与 V2 采用同一实际工作点时只有一份测量，保持率恒为 1。上述 15 个加速比相对 cuVS 的逐点置信下界均大于 1。两者达到相同召回门槛，实际召回不要求完全相等。不同目标之间可调整 C/R，但每个划分的 V2 只用一套索引。\n')
    put('### V0 改为 V2 的代价\n')
    grid(['Split','V0 → V2','Saved MiB','QPS change by goal','Calibration Δ ms'],[
        (d,shape(xs[0]['V0'])+' → '+shape(xs[0]['V2']),fmt(xs[0]['saved_mib'],'.2f'),', '.join(x['target']+' '+fmt(x['qps_change_pct'],'+.2f')+'%' for x in xs),fmt(xs[0]['delta_ms'],'+.1f'))
        for d in DATASETS for xs in [[x for x in delta if x['dataset']==d]]])
    put('V1 单独以等显存为上限，四集选择和 V2 完全相同，LAION 三个划分均拒选。原 V0 在 120% 单级上限内直接比较最差相对预测时间，不先判断小预算。它的 15 个目标保持率均达到 95%，但所有划分都超过 cuVS。Cohere 省下的显存最多，代价是前段由 192 降到 160，V2 需探测 128 簇。\n')
    put('## 2　每次从零构建的实测\n')
    put('每条路径从 GPU 已归一化 FP32 底库开始。原生 K=2000，20 轮，seed 137，训练最多 512K。STPQ 用新分区重新抽取 100K 残差，seed 100，拟合二阶矩 PCA。完整计入自动选择、变换、V5G Gather、偏置、布局与同步。每路径一轮预热加五次正式，自动先于同切分手动，cuVS individual 轮换。手动独立分区。表中各列分别取中位数，比值为逐轮比的中位数。净增量含两次分区波动。峰值为 10 ms NVML 采样进程峰值，可能遗漏瞬时峰值。\n')
    grid(['Split','Auto s','Manual s','cuVS s','Auto−manual s','Selection s','Ratio [95% CI]','Peak MiB'],[
        (x['dataset'],*[fmt(x[k+'_median']) for k in ('automatic','manual','cuVS','net','selector')],fmt(x['ratio_median'])+' ['+fmt(x['ratio_low'])+', '+fmt(x['ratio_high'])+']',fmt(x['peak'],'.0f')) for x in b])
    put('没有一个划分的耗时比置信上界低于 1。即便配对中位数低于 1，也不能宣称稳定领先。LAION 的增量主要出现在第一层耗尽候选后，扩大探测范围并按第二层宽度重新投影。单独校准和完整建库样本分开计量。\n')
    put('## 3　重建后的稳定性\n')
    put('每轮实际自动索引在计时后保存最小状态及索引张量哈希。封存新旧选择后，按同一状态恢复编码并逐字段核验，复测 V2、当轮单级 B、冻结参考切分。只称同分区小池配对参考。每个切分遍历合法整数网格，无跨分区吞吐拼接。该网格累计计时 '+fmt(sum(float(x['seconds']) for x in tab('SWEEP_COST')),'.1f')+' GPU 秒，多卡并行，排除于线上成本。\n')
    grid(['Split','Tier 1 / 5','Split changed','All goals / 5','Recall','Recall + ≥90%','Worst kept'],[
        (x['dataset'],x['tier1'],x['drift'],x['build_ok'],x['fresh_recall']+'/'+x['n_fresh'],x['fresh90']+'/'+x['n_fresh'],pct(min((float(r['retention']) for r in fresh if r['method']=='V2' and r['dataset']==x['dataset'] and r['retention']),default=None))) for x in ds])
    fail=[x for x in fresh if x['method']=='V2' and (x['passed']!='True' or float(x['retention'] or 0)<.9)]
    grid(['Miss','Trial','Target','Chosen','C/R','Recall','QPS kept','Paired ref'],[(x['dataset'],x['trial'],x['target'],shape(x['s']),x['C']+'/'+x['R'],x['recall'],pct(x['retention']),shape(x['ref'])) for x in fail])
    put('DEEP 的 0.97 目标有四轮达到了绝对召回，但未达到吞吐保持率。GIST 全部五轮切分都变了，却都保住了召回及 90% 吞吐。切分漂移与性能失效需要分开判定。失败对应的路由与截断分项见 FRESH_TARGETS.csv。\n')
    put('DEEP 固定选择 64/64/128。0.97 目标的四个慢点都使用 C=96、R=64，而配对参考 96/96/64 在 C=64、R=32 达标。第二轮 V2 用 C=64、R=128 达标，保持率 94.75%。冻结分区的结论无法保证新分区仍能用同样的探测预算。\n')
    put('LAION S102 第三轮在第一层回放后判定 160/32/320 可行。实际 C=1024、R=256 达到网格最高 0.95027，路由覆盖 0.99999，局部截断损失 2.518 pp，合并损失 1.143 pp，精排损失 1.311 pp。其 0.95 目标最快点 C=512、R=256，实际 0.95018，约 101,032 QPS。相同分区的 224/64/224 在 96/256 已达到 0.97265。因此这次失败能定位到小预算误放行，不能归因于所有候选均受路由上界限制。见 REBUILD_75.csv 的成对参数、实扫量与最高召回损失分解。\n')
    put('## 4　校准开销与消融\n')
    put('以下单位为 ms。冷串行为 V1 拒选后从头执行 V0。差值按独立开发时段的中位数计算，正值表示节省。分项中位数不可当成整段耗时相加。\n')
    grid(['Split','Cold serial','V2 final','Cache saved','Replay saved in stage','Replay wall saved','Prefix wall saved'],[(x['dataset'],*[fmt(x[k],'.2f') for k in ['serial_ms','V2_ms','saved_cache_ms','saved_replay_component_ms','saved_replay_wall_ms','saved_prefix_wall_ms']]) for x in sav])
    grid(['Split','GT','Project','Local scan','Merge','Replay','Total'],[(x['dataset'],*[fmt(1000*float(x[k]),'.2f') for k in ['gt','project','scan','merge','replay','seconds']]) for x in tab('CALIBRATION_SUMMARY') if x['step']=='2'])
    put('P7.5 本来就合并同切分跨 C/R 的候选 ID。Replay-1 增加一次逆映射、复用位置、批量回收命中数。主要收益来自减少无用宽度和重复扫描。Replay-2 采用原有 0.005 边界触发，与原规则等价。Replay-3 只在回放占比超过 25% 的 GIST 做关闭回放计时，其余只使用已有轨迹，缺路径不推断后续决策。没有用关回放版替换 V2。\n')
    put('首次按新增列拼接投影在 LAION 三划分造成分数或候选排列差异。保留 CHECK_2_rejected.json，按最大 h 和原分块恢复投影并使依赖缓存失效后，全七划分重新校验伪查询 GT、选择、候选、回放位置、码字、scale、偏置与最终 ID 哈希。最终版只在等价前提下共享。把校准头段直接交给 V5G 的试验在七划分均有头段差异，已禁用。首次开发的非扩窗样本沿用等价路径计时，修复后全部重新做了正确性检查，正式计时统一用冻结版。\n')
    put('V3 的 40 个可追溯容忍度对照中，DEEP 的 120% 请求在四种 ε 下均改选 64/128/64，GIST 的 100% 请求在 5% 和 10% 下改为 128/448/384。仅来自原回放子集，没有实测这些改选的独立收益。\n')
    put('在正式建库内部，LAION S100、S101、S102 触发第二层的次数为 5、5、4 次，第二层本身的耗时中位数依次为 133.4、114.4、122.8 ms，不含已在第一层完成的 GT。相对冷串行，单独校准的共享缓存节省 235–256 ms，前缀改造另节省约 1.67–1.75 秒。GIST 关闭回放耗时 187.6 ms，保留原触发的对照为 287.3 ms，冻结切分未变。这项单集诊断不足以证明关闭回放在其他分区也安全。\n')
    put('## 5　累计成本模型\n')
    put('下表仅取新建库中与冻结 V2 同切分的配对样本。以配对耗时差中位数和冻结分区同目标独立复测的 QPS 估算。新旧分区不同，**均为情景估算**。查询按整批运行，忽略上传、调参与负载变化。d=1/Q_native−1/Q_auto，累计差为 ΔB−N×d。d>0 时取 max(0,ceil(ΔB/d)) 再向上取整至批量。d≤0 只报告建库或有限区间优势。正值代表节省。\n')
    grid(['Split','Target','Pairs','Queries','Full batch','100K Δs','1M Δs','10M Δs'],[(x['dataset'],x['target'],x['n_pairs'],x['first'] or '—',x['first_full_batch'] or '—',*[fmt(x['saved_'+str(n)]) for n in (100000,1000000,10000000)]) for x in cost])
    put('GIST 的新建库与冻结切分均不匹配，主表不计算。Cohere 只有一组匹配。CUMULATIVE_FRESH.csv 逐次配对自动建库及其真实扫描结果，仍使用冻结分区的 cuVS 吞吐，不能当作同一重建实例的双方实测。该模型不代表语义去重端到端时延。\n')
    put('## 6　历史诊断与后续建议\n')
    put('P7.5 各折都采用 B、128 条随机伪查询、同一硬件表、D≤0.00025、ε=0，DBpedia 折 E2=0.90，其余 0.95。两档没有分别训练。8-bit 优先、等显存优先和 ε 曾有预测消融及部分网格匹配，未作为双层在线建库或独立配对版本实测。V3.csv 仅在存有完整最终回放名单和全部工作点的 10 个档位请求上重算四种 ε，另外四个档位请求标缺。原宽度全域的真实回放表没有保存。不能将预测排名当作验收。\n')
    put('P7.5 历史配对 QPS 从 100% 到 120% 的变化见 P75_TRADEOFF.csv。DEEP 额外 61.04 MiB 换得约 3.47–3.97%，DBpedia 额外 167.68 MiB 换得约 2.50–3.64%，Cohere 额外 183.11 MiB 换得约 7.11%，GIST 额外 76.29 MiB 换得约 0.92%。LAION 小预算拒选，无可比增幅。DBpedia 大预算整段选型 810 ms，其中回放 407 ms，投影和扫描合计 328 ms。旧记录不能再拆分后两项。\n')
    put('建议将等显存优先和冻结查询结果作为本轮可复现证据。P8 若开展，应先检查 DEEP 高召回下的吞吐稳定性、LAION 扩窗成本及重复分区下的参数敏感性，并独立验证统一部署参数。没有据正式结果更换阈值。回退方式和最坏工作量见 METHOD.md。\n')
    put('## 7　复查入口与图表\n')
    put('通过 [复现说明](../../../../baseline/stpq/p7_6_budget/README.md)、[协议](PROTOCOL.md)、[方法](METHOD.md) 和 [选择锁](SELECTOR_LOCK.json) 复核输入与路径。MAIN.csv 为逐工作点主表，REBUILD_75.csv 的 combined_status 同时验收召回和保持率。FRESH_TARGETS.csv 的 passed 仅判断召回与字节。BUILD_TRIALS.csv 和 BUILD_TIERS.csv 分别保留完整建库与内部选型。\n')
    for name,title in [('MEMORY_RETENTION','常驻显存与吞吐保持率'),('FIXED_QPS_RECALL','固定切分网格'),('CALIBRATION','校准分解'),('BUILD','配对建库'),('STABILITY','各轮重建'),('CUMULATIVE','累计成本估算')]:
        put(f'- [{title}](figures/{name}.png) · [PDF](figures/{name}.pdf)')
    put('')
    (OUT/'REPORT.md').write_text('\n'.join(output))
if __name__=='__main__':main()
