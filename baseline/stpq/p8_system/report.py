"""Generate the narrative tables without selecting new operating points."""
from .analysis import *
from .appendix import auxiliary,dedup
from . import redraw

def md(header,rows):
    f=lambda row:'| '+' | '.join(map(str,row))+' |'
    return '\n'.join([f(header),f(['---']*len(header))]+[f(x) for x in rows])+'\n'

def fmt(x,n=3):
    return f'{float(x):.{n}f}' if x is not None and x!='' else '—'
def shape(x):return '/'.join(map(str,x)) if x else '—'
def short(d):return redraw.labels[d]
def ci(x,key):
    if x.get(key+'_ratio') is None:return '—'
    return f"{x[key+'_ratio']:.3f} [{x[key+'_lo']:.3f}, {x[key+'_hi']:.3f}]"
def table_build(b):
    return md(['Split','N s','Q s','F s','F/N [95% CI]','F/Q','F select s','≤1.10'],[
        [short(x['dataset']),*[fmt(x[k+'_median']) for k in 'NQF'],
         f"{x['F_N_median']:.5f} [{x['F_N_lo']:.3f}, {x['F_N_hi']:.3f}]",fmt(x['F_Q_median']),
         fmt(x['F_calibration_median']),'PASS' if x['pass110'] else 'FAIL'] for x in b])

def table_main(m):
    return md(['Split','Goal','F split','Tier','b/D','MiB','% N','C/R','Recall','QPS','F/Q','F/N'],[
        [short(x['dataset']),x['target'],shape(x['s']),x['tier'],fmt(x['bits'],2),fmt(x['mib'],2),
         fmt(100*x['mem_ratio'],2),f"{x['F_C']}/{x['F_R']}" if x['absolute'] else '—',
         fmt(x.get('F_recall'),5),fmt(x.get('F_qps'),0),fmt(x.get('FQ_ratio')),fmt(x.get('FN_ratio'))] for x in m])
def diagnosis(m):
    c=rows('GRID');detail=[]
    for x in m:
        d=x['dataset']
        for k in 'QSF':
            pts=[z for z in c if z['dataset']==d and z['path']==k]
            r=max(pts,key=lambda z:float(z['recall']))
            detail.append(dict(dataset=d,path=k,target=x['target'],s=r['s'],maximum=r['recall'],at_C=r['C'],at_R=r['R'],
                     route=r.get('U'),local=r.get('A'),merged=r.get('S'),QPS=r['qps'],retest_recall=x.get(k+'_recall'),
                     retest_qps=x.get(k+'_qps'),retest_pass=(x.get(k+'_recall',0)>=x['target'])))
    write('FRONTIER_MAX',detail)
    return md(['Split','Target','Q QPS','S QPS','S/Q','F/S','F/Q [95% CI]','F/N [95% CI]'],
              [[short(x['dataset']),x['target'],fmt(x.get('Q_qps'),0),fmt(x.get('S_qps'),0),fmt(x.get('SQ_ratio')),
                fmt(x.get('FS_ratio')),ci(x,'FQ'),ci(x,'FN')] for x in m])

def route():
    p=rows('PARTITION_COST')
    a=rows('ROUTE_MATCH')
    z=[]
    for d in DATASETS:
        costs={x['path']:x for x in p if x['dataset']==d}
        r=next(x for x in a if x['dataset']==d and x['C']=='64')
        z.append([short(d),*[fmt(costs[k]['partition_outer_s']) for k in ['Q','F','matched']],
                  fmt(r['Q_U'],5),fmt(r['F_U'],5),fmt(r['Q_rows'],0),fmt(r['F_rows'],0),r['matched_budget_F_C'],fmt(r['matched_U'],5)])
    return md(['Split','Native s','Full b3 s','512K b3 s','Q U64','F U64','Q rows','F rows','C under Q rows','U under Q rows'],z)

def dedup_table(g):
    lines=[]
    for r in g:
        timefmt=lambda k:fmt(1000*r[k+'_median'],2) if k+'_median' in r else '—'
        lines.append([short(r['dataset']),r['tau'],r['batch'],r['target'],r['window'],r.get('F_positive',r.get('N_positive','—')),
            fmt(r.get('N_recall_min'),4),fmt(r.get('F_recall_min'),4),timefmt('N'),timefmt('F'),fmt(r.get('ratio'))])
    return md(['Task','τ','Q','Goal','Window','Pos','N min','F min','N ms','F ms','N/F'],lines)

def render(build,main,reb,stab,g,c,aux):
    st=rows('BY_SPLIT')
    q=rows('SWEEP_COST')
    sweep=[x for x in q if x['paired']=='False']
    acc=sum(float(x['seconds']) for x in sweep)
    count=sum(int(x['n']) for x in sweep)
    pairs=sum(int(x['n']) for x in q if x['paired']=='True')
    n=sum(int(x['n']) for x in q if x['file'].endswith('MAIN_PAIRED.json'))
    old=rows('HISTORICAL_STATES');ss=rows('SHADOW')
    flags=sum(x['flag']=='True' for x in ss)
    sh=locked('DEEP256/SHADOW')
    mem=rows('MEMORY')
    rn=rows('N_REPEAT')
    u=sum(v['different_ids']=='True' for v in rn)
    aerr=sum('error' in v for v in aux)
    result=[]
    findings=[]
    for cold in (x for x in g if x['window']=='cold' and x['batch']==10000):
        pair=[r for r in g if all(r[k]==cold[k] for k in ('dataset','tau','target','batch'))]
        def desc(x):
            return ('{:.2f}× [{:.2f}, {:.2f}]'.format(x['ratio'],x['lo'],x['hi']) if x['comparable'] else '—')
        findings.append([short(cold['dataset']),cold['tau'],cold['target'],cold.get('F_positive','—'),*[desc(x) for x in pair]])
    text10=md(['Task','τ','Goal','Pos','Cold N/F','Hot N/F','Three batches N/F'],findings)
    for w in ('cold','hot','stream'):
        r=[z for z in g if z['window']==w];ok=[x for x in r if x['comparable']]
        result.append([w,len(r),len(ok),sum(x['ratio']>1 for x in ok),sum(x['stable_saving'] for x in ok),len(r)-len(ok)])
    de=md(['Window','Requests','Paired','N/F > 1','CI low > 1','Unpaired'],result)
    stbl=md(['Split','Reach','Joint ≥90%','Builds','Min paired ratio','Full-grid trials'],[
        [short(x['dataset']),x['rebuilt']+'/'+x['retest_goals'],x['retained']+'/'+x['retest_goals'],x['complete']+'/5',
         fmt(min((r['keep_ratio'] for r in reb if r['dataset']==x['dataset'] and 'keep_ratio' in r),default=None)),
         len({r['trial'] for r in reb if r['dataset']==x['dataset'] and r['scope']=='full'})] for x in st])
    ds=md(['Split','Goal','Paired C/R','Q Route','S Route','S Local','F Local','S Top-R','F Top-R','S Recall','F Recall'],[
        [short(x['dataset']),'.97','96/256',*[fmt(x[k],5) for k in ('Q_U','S_U','S_A','F_A','S_S','F_S','S_recall','F_recall')]]
        for x in rows('SAME_PARAMETERS') if 'LAION' in x['dataset'] and x['C']=='96' and x['R']=='256'])
    doc=f"""# P8 · 球面分区与 V2、V5G 合流

**保留可回退实验入口，暂缓生产候选评审。** F 在 {c['absolute']}/15 个目标达到绝对召回，{c['migration']}/15 个同时保持 Q 的 95% 吞吐，{c['migration100']}/15 个至少持平。相对 N 的吞吐比区间下界超过 1 的有 {c['stable']}/15 个。达到 1.10 建库线的只有 {c['build110']}/7 个划分。以下归因文字针对 run_20261226_01，复现运行以各自的表、审计和未舍入结果为准。以 P7.6 为回退，建议 P9 先验证固定切分下的分区收益。

|Gate|Observed|Required|Status|
|---|---:|---:|---|
|Frozen absolute|{c['absolute']}/15|15|{'PASS' if c['absolute']>=15 else 'FAIL'}|
|F/Q ≥95%|{c['migration']}/15|15|{'PASS' if c['migration']>=15 else 'FAIL'}|
|F/N lower CI >1|{c['stable']}/15|15|{'PASS' if c['stable']>=15 else 'FAIL'}|
|Within B0, storage alone|{c['space_only']}/5|4|{'PASS' if c['space_only']>=4 else 'FAIL'}|
|Within B0 and query pass|{c['space_query']}/5|4|{'PASS' if c['space_query']>=4 else 'FAIL'}|
|Within Bmax|{sum(x['budget_ok'] for x in main)}/15|15|{'PASS' if c['Bmax']==15 else 'FAIL'}|
|Rebuild Recall|{c['rebuild']}/75|72|{'PASS' if c['rebuild']>=72 else 'FAIL'}|
|Rebuild joint|{c['joint']}/75|72|{'PASS' if c['joint']>=72 else 'FAIL'}|
|Complete builds|{c['complete']}/35|34|{'PASS' if c['complete']>=34 else 'FAIL'}|
|Build F/N ≤1.10|{c['build110']}/7|7|{'PASS' if c['build110']>=7 else 'FAIL'}|

**合流判断**　球面分区沿用原切分的 S 在全部 15 个目标达到绝对召回，但换用 F 自动切分后，LAION 有两个目标不可达。七个划分都未发现 F 建库稳定快于 N 的证据。跨集去重的 18 个质量请求中，双方共同达标的 10 项均有热批收益，含建库的冷启动均较慢。建议保留原生路径，分开验证等训练量球面分区和切分迁移风险。

## 1　主表

N 为原生 cuVS 8-bit IVF-RaBitQ individual，Q 为原生分区上的 V2，S 在球面分区沿用 Q 宽度，F 在同一球面分区重新运行 V2。三段统一 V5G。一套固定索引覆盖一组目标，C/R 由离线曲线选出。下表 QPS 是同期复测。空项代表没有可比较的工作点。数值展示四舍五入，验收使用原值。

{table_main(main)}
DBpedia、GIST、DEEP、Cohere 实际字节均不超过 B0，LAION 三划分均走第二层。DBpedia 高目标吞吐保持率仅 86.7%，因此同时满足空间和查询的只有 {c['space_query']} 集。分母是同期 Q，未重测完整 P7.6 的 120% 固定索引池，相对旧 Oracle 的保持率为 N/A。

## 2　分区、固定宽度和重新选型

{diagnosis(main)}
同一目标下 S/Q 衡量保留切分时换分区的结果，F/S 衡量在新分区重新选型的结果。两者允许改变离线工作点。相同 C/R 的逐点结果见 SAME_PARAMETERS.csv，Q 的曲线为历史发现数据。主表所有速度比和区间仅用 P8 复测。五个正反序轮次成块抽样 2000 次，逐查询 Recall 差及区间见 MAIN.csv。样本小且经过选点，点级区间不提供全表同时保证。

- DBpedia 0.97 从 Q 的 C=256、R=128 改为 S 的 512/256，吞吐降至 Q 的 58.6%。重新选型后 F 恢复到 256/128，但头段由 192D 增至 256D，仍慢于 Q。Cohere 由 128/128 改为 96/64，F 吞吐略增。GIST 的 31 条查询在精确第 10 和第 11 名出现相同向量，严格原始 ID 继续计分，详见 QUERY_EVENTS.csv。
- DEEP 同切分迁移后 0.97 从 96/64 改到 64/128，吞吐提升 11.8%。同一球面实例的两组诊断 h×C 都是 6144。64D×96 的 h×M 约 327 万，96D×64 约 330 万，每查询局部槽位 3072 和 2048。固定 R=64，Stage 1 事件中位数约 1.92 和 1.70 ms，合并精排约 0.37 和 0.34 ms，Recall 为 0.9681 和 0.9772。宽预算参考还改变了中尾段。事件不能直接解释全部 wall-clock 差异，详见 DEEP_EVENTS.csv。
- LAION 两套索引均为 646970884 字节。S100、S101、S102 的 F 最高实测 Recall 分别为 0.96984、0.97021、0.96898。S101 达到 0.97 需 C=512 的入选工作点，F/Q 仅 24.4%。S 在三份分区均能达到 0.97。S102 的最小反例见下表，路由相同，粗筛和合并已产生差距，尾段精排的改善不足以补回。切分同时改变了几段，无法从此对照单独估计旋转的贡献。

{ds}
### 分区剖析与工作量

{route()}
C=64 时七个球面实例路由覆盖更高，但实际扫描量也更大。末两列用 Q 在 C=64 的平均扫描行数作硬上限，取球面网格中路由覆盖最高的观测点，离散网格无法精确配平所有行数。逐查询路由、列表大小、命中行数和局部候选见 ROUTE_Q/F 配套压缩记录。两路 C=2000 时所有全库 Top10 均进入探测域。精排和粗筛仍会造成损失。

分区秒数来自单独的分项剖析。原生训练上限 512K，球面主线为全部非零向量。匹配训练量时球面分区更快，尚未验收该变体的质量、选择稳定性和完整建库，不能作为正式替代。原生与自研同时改变初始化、训练量、更新及分配实现。详见 PARTITIONS.csv、ROUTE_MATCH.csv 和 PARTITION_COST.csv。

## 3　完整建库和稳定性

{table_build(build)}
独立完整计时，GPU 已归一化 FP32 底库到查询就绪。21 次预热和 105 次正式构建，三条路径均包含聚类、分配、所需映射和实际编码，Q、F 另含各自的残差 PCA 和自动选择。每列的秒数取五轮中位数，比值按轮配对后取中位数。DEEP 的 1.10157 严格超过上限。仅 {c['build100']}/7 达到挑战线，{c['build_stable']}/7 的配对区间上界小于 1。LAION 各划分仅 Tier 2 的校准增量中位数约 109–113 ms，全量训练的球面分区未能抵消这部分开销。建库 NVML 采样最高 {max(float(r['nvml_peak_mib']) for r in mem):.0f} MiB，全部常驻分项见 MEMORY.csv。各轮 N 与 Q 的标签哈希单列。35 对 N 与 Q 的标签哈希均不一致，N 与 Q 的性能差不能只归于量化。

{stbl}
重建质量与联合指标按五集等权为 {100*c['equal_weight_absolute']:.2f}% 和 {100*c['equal_weight_joint']:.2f}%。Q 另做了 35 次真实从零构建，按缩减安排不重扫 Q 的重建网格。F 的对照仅含同一球面实例上的 F、单级 B 和冻结参考切分。各实例先用已知工作点及邻域，触发时补全，详见 REBUILD_75.csv 的 scope 和 observed。邻域通过只表明在已测范围内通过。计时相同的别名不会被当作独立测速。

**稳定性限度**　同一划分五次 F 均独立重新训练，保存的分区和 PCA 状态摘要在划分内完全一致。重复构建检验固定 seed 的可重复性和设备波动，不能据此推断对新 seed 也稳定。DEEP 的 0.97 在五轮均达到 90% 保持率，0.95 第五轮仅 88.18%。LAION S100、S102 的 0.97 目标五次均不可达，S101 的该目标吞吐只有参考的约 29.5%。P7.6 原生分区联合通过 68/75，建库达到 1.10 有 4/7，分区与参考范围不同，不用历史样本作配对检验。

## 4　风险标志与复现

历史 S102 第三轮 160/32/320 的状态已按哈希还原。伪查询在 C=512、R=256 时给出 0.971875，离 0.97 仅 0.1875 pp。正式全网格最高 0.95027。原始 SHADOW.json 中 Python 元组和 JSON 列表比较为假，序列化后逐字段相同，原文件保留，更正见 SHADOW_RECHECK.json。历史 {sum(r['shadow']=='True' for r in old)}/35 触发，捕获一次 Tier 1 误放行，另外十次误报。

本轮只有 {flags}/35 次触发，集中在 DEEP。首个触发实例用互斥 128 条复核耗时 {sh['validation_s']:.3f} s，仍返回第一层。强制继续放宽的增量实测 {sh['forced_second']['seconds']:.3f} s。规则只监测 Tier 1，未捕捉 LAION 的 Tier 2 风险，不干预主方法。误放行按整次建库有目标不可达定义，吞吐未过另计。

## 5　静态跨集去重

{de}
### 10K 与连续三批

{text10}
Cohere 的 0.95 重复召回目标下，冷启动 F 约 2.61 秒，N 约 2.40 秒。索引就绪后，两阈值下三批 F 分别约 20.7 和 20.6 ms，N 约 65.0 和 55.9 ms。重复召回要求提高到 0.99 后，N 没有五轮同时满足同一门槛，不能继续报这些倍率。小批次要结合阳性数量解读。例如 100 条、阈值 0.925，18 条真重复中漏 1 条即只有 94.44%。

### 全部请求和失败点

{dedup_table(g)}
原顺序 LAION 的 10K 批含 2238 个真重复。目标 99% 时三批累计从 N 的 46.47 ms 减至 F 的 17.41 ms，但首次冷启动从 1.51 s 增至 1.90 s。没有证据支持单次从零处理 10K 可降低总耗时。

N min 和 F min 为五次重复中的最低重复召回。N/F 为两路径五轮均满足 Precision ≥99.9% 和目标召回后的配对耗时比中位数。表中空倍率不表示耗时相同。每个工作点的实际 TP、FP、FN、TN、Wilson 区间、峰值和传输见 DEDUP_TIMINGS.csv、DEDUP_MEMORY.csv。重复目标可能指向同一工作点。

Cohere 用独立验证集选点，LAION Image 用文件原顺序，前 990448 条作为固定底库，末 10000 条作查询，与 ANN 随机划分分开，只报告测试集观测前沿。增量查询不加入底库。三批累计共用索引，顺序为 100、1000、8900 个互斥样本，未包含建库。冷测含主存到 GPU 传输、归一化、从零建库、检索、Top10 原向量 FP32 核验和主存输出。热测只传本批查询并接收决策和保留 ID。验证 S 额外常驻显存分别为 3072000000 和 2028437504 字节，主存保留原始输入，无额外 FP32 主存整库副本。此结果只适用于规定的向量阈值。

NeMo 官方簇内工作流含 S–S，历史跨集适配和 SemHash 的 CPU USearch 还包括 FP64 核验及见证输出。保留历史 DEDUP_HISTORICAL.csv，未计算跨口径加速比。GGNN 缺兼容入口。IVF-Flat、两种 LUT 的 IVF-PQ 8-bit、CAGRA 单独列 AUX_TARGETS.csv，903 个设置中 258 个复用历史、645 个在 cuvs_env 补测，{aerr} 个记录错误。该附表不用作配对主分母。

## 6　边界、成本与下一步

核心 892 行中 267 来自 P7.6 冻结 Q，DEEP 的 51 个 S 点与 F 为同一实例，新测 574 个。N 以第一份原生导出状态重构，底库前 32 条往返检查见 NATIVE.json。原生结果在 {u}/{len(rn)} 个曲线及复测记录中三次 ID 哈希有差异，保留首次严格命中和全部重复摘要。独立复测入选的 N 工作点三次复核都保持各自的绝对目标。合计新测核心和重建发现 {count} 个实际点，累加各卡的发现窗口 {acc:.1f} 秒，含交错调度与检查，不代表并行墙钟。独立复测 {n} 个核心工作点及 {pairs-n} 个重建工作点。扫参不计入建库和在线成本。GT、分项剖析及辅助基线另计。

优先验证同一预算下球面分区的选型误差。固定当前分区、探测与局部截断，使用预留的独立底库样本比较 192D 与 224D 的近邻存活率，观察能否提前识别高召回不可达。另需验证 512K 训练版本在同一流程下的实际代价和吞吐。以上均留待下一阶段。复现命令、输入和可重放限制见 METHOD.md、INPUT_DIFFERENCES.md、AUDIT.json。
"""
    (OUT/'REPORT.md').write_text(doc)
    if RUN!='run_20261226_01':
        (OUT/'REPORT.md').write_text('# P8 再运行实测表\n\n本次结果按当前数据重新生成。历史文字说明仅适用于首轮。\n\n'+
            table_main(main)+'\n'+diagnosis(main)+'\n'+route()+'\n'+table_build(build)+'\n'+stbl+'\n'+de+'\n'+text10+'\n'+dedup_table(g))

def main():
    build=construction()
    main,reb,stab=summarize()
    diagnostics()
    counts=grades(main,reb,stab,build)
    extra=auxiliary()
    records=dedup()
    render(build,main,reb,stab,records,counts,extra)
    redraw.main()
    print(counts)
if __name__=='__main__':main()
