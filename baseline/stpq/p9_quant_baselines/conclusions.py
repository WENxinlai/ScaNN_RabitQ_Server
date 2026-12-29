from common import *
def report(rows,rank,missing):
    ds=['DEEP256','DBPEDIA','COHERE','GIST']
    a={(r['dataset'],r['method']):r for r in rows}
    def get(d,m):return a[d,m]
    def under(d):return a.get((d,'SAQfit'),a[d,'SAQ8'])
    def nwin(m,k):return sum(get(d,'SMQ')[k]<get(d,m)[k] for d in ds)
    def fmt(x):return 'N/A' if x is None else f'{x:.5g}'
    def rng(v,scale=1):return f'{min(v)*scale:.3f}–{max(v)*scale:.3f}'
    def speed(k):return [get(d,'RaBitQ')[k]/get(d,'SMQ')[k] for d in ds]
    lines=['# SpectraDedup P9 · 固定球面分区下的 SMQ 量化微基准','',
        '本轮只比较量化表示和固定分区后的建库工作。所有结果均为新测。固定 C=64 后的全表示排序不含原向量精排，也不衡量线上吞吐。','',
        '## 核心表','',
        '近邻误差为真 Top100 的 IP RMSE。Recall 为同一候选池内按完整表示直接取 Top10。时间为 5 次正式构建的中位秒数，MiB 为可查询索引的常驻数组大小。SAQ fit 为预先筛选的预算内点。','',
        '|数据|方法|硬件|MiB|实际码字 bit/dim|残差 NMSE|近邻误差|Recall@10|B1 秒|B2 秒|',
        '|---|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for d in ds:
        for m in ['SMQ','RaBitQ','SAQ8','SAQfit','FP16']:
            if (d,m) not in a:continue
            r=get(d,m)
            lines.append(f"|{d}|{m}|{r['device']}|{r['MiB']:.3f}|{r['payload_bpd']:.4f}|{fmt(r['nmse'])}|{fmt(r['near100'])}|{r['recall']:.5f}|{r['B1']:.5f}|{r['B2']:.5f}|")
    lines+=['','## 固定位宽与预算对照','',
        f"四集中 SMQ 的 Top100 IP RMSE 低于 RaBitQ 的有 {nwin('RaBitQ','near100')} 集，低于 SAQ8 的有 {nwin('SAQ8','near100')} 集。预算内 SAQ 对照下为 {sum(get(d,'SMQ')['near100']<under(d)['near100'] for d in ds)} 集。未按测试质量挑选 SAQ 位宽。各档实际字节差如下。",'',
        '|数据|SAQ8 段宽×位宽|预算内 SAQ 名义位宽|预算内 SAQ 比 SMQ 少 MiB|SMQ / 预算内 SAQ 近邻误差|SMQ / RaBitQ 残差 NMSE|SMQ / RaBitQ 近邻误差|',
        '|---|---|---:|---:|---:|---:|---:|']
    for d in ds:
        u=get(d,'SMQ');r=get(d,'RaBitQ');s=under(d)
        plan=' + '.join(f'{k}×{l}' for k,l in load(d+'/SAQ8.json')['segments'])
        lines.append(f"|{d}|{plan}|{s['requested_bpd']:.4f}|{u['MiB']-s['MiB']:.4f}|{u['near100']/s['near100']:.3f}|{u['nmse']/r['nmse']:.3f}|{u['near100']/r['near100']:.3f}|")
    lines+=['','## 时间边界与成本','',
        f"同卡实测 B1 中 RaBitQ 时间除以 SMQ 时间为 {rng(speed('B1'))}。B2 的 SMQ 总准备时间较短的是 {', '.join(d for d in ds if get(d,'SMQ')['B2']<get(d,'RaBitQ')['B2']) or '无'}。B1 的输出分配、内存写入和最终转置边界有差异，主要比较以 B2 为准。CPU 与 GPU 两组不作算法归因。",'',
        '|数据|B2 内 SMQ 校准 ms|B2 内融合编码与布局 ms|独立 B1 ms|SMQ / RaBitQ B2 时间|SMQ 相对 FP16 Recall 损失 pp|',
        '|---|---:|---:|---:|---:|---:|']
    for d in ds:
        s=get(d,'SMQ')
        lines.append(f"|{d}|{s['selector']*1000:.2f}|{s['encode']*1000:.2f}|{s['B1']*1000:.2f}|{s['B2']/get(d,'RaBitQ')['B2']:.3f}|{100*(get(d,'FP16')['recall']-s['recall']):+.3f}|")
    lines+=['','## 候选保留','',
        '在四集实测中，SMQ、RaBitQ、SAQ8、预算内 SAQ 和 FP16 的完整表示在 R=32 时已保留所有经路由进入的真 Top10。最终只取 10 条时，排序差异才反映到 Recall。图 05 合并完全重合的曲线。','',
        '下表为全库真实 Top10 的覆盖率。头段有局部截断，全码独立排序无局部截断。两列工作量不同。条件保留、R=64/128 和全部方法见 CANDIDATE_RETENTION.csv。','',
        '|数据|路由|SMQ 头 R32|头 R256|SMQ 全 R32|RaBitQ 全 R32|SAQ8 全 R32|',
        '|---|---:|---:|---:|---:|---:|---:|']
    for d in ds:
        s=load(d+'/SMQ.json')
        lines.append('|'+d+'|'+ '|'.join(f'{v:.5f}' for v in [s['head'][0]['route'],*[s['head'][k]['retained'] for k in [0,-1]],*[get(d,m)['top32'] for m in ['SMQ','RaBitQ','SAQ8']]])+'|')
    lines+=['','DBpedia 的 SMQ 和 RaBitQ 近邻误差不同，但这次最终 Recall 均为 0.9428。相同保留率可以对应不同距离误差。不能以误差单独预测排名、候选预算或生产查询速度。','',
        '## MRQ 低码长独立组','',
        '图中 MRQ (a) 和 (b) 依次对应下表各集前两行。MRQ+ 采用 (a) 的位数。按当前取分位置，MRQ+ 与同位数 MRQ 的全池排序摘要及误差统计一致。该检查不能衡量剪枝或原生精排的收益。','',
        '只使用剪枝界和精排之前的 tmp_dist。主码压缩倍数为 32D/B，相对于一份 FP32 原向量。完整总量包含未量化投影、因子和打包副本。','',
        '|数据|版本|B|主码压缩倍数|精排 MiB|完整 MiB|近邻误差|R32 覆盖|R256 覆盖|',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in rows:
        if r['method'].startswith('MRQ'):
            d=r['dataset'];m=r['method']
            lines.append(f"|{d}|{m}|{r['payload_bpd']*r['D']:.0f}|{32/r['payload_bpd']:.1f}|{r['rerank_bytes']/2**20:.2f}|{r['MiB']:.2f}|{r['near100']:.6g}|{r['top32']:.5f}|{load(d+'/'+m+'.json')['retention'][-1]['retained']:.5f}|")
    lines+=['','## 执行、限制与可复算材料','',
        '12 月 28 日完成原始测量后，归档入口调用出图函数时缺少参数。12 月 29 日修复参数传递，从既有检查点重建表图，未重跑正式计时。复现方法见代码目录 README.md。','',
        '按 LOCK.json 和 PROTOCOL.md 执行。GPU 0 被占用，首个进程由独占检查中止，尚未读入实验向量。全部 GPU 数据来自同一张 7 号 V100。DEEP 先做自检，其余数据分别校验。CPU 固定 24 个物理核。数值差异和版本详见 BASELINE_AUDIT.md、CHECKS.csv 与 AUDIT.json。','',
        '本轮没有按输赢设验收门槛。结果限于单种子、固定分区和工作集。完整时间排除聚类，不代表端到端建库。存储只计查询必需数值数组，包含必要的精排底库。Python、驱动、容器和分配器开销仅反映在进程观测中。','',
        'ERROR_SUMMARY.csv 给出 MAE、Bias、P95/P99 和两种 NMSE。ENCODING_TIME.csv 给出均值、样本标准差、分位数、吞吐和进程峰值。RAW_TRIALS.csv 含预热，STAGES.csv 只汇总正式轮。作图数据为 MAIN.csv、CANDIDATE_RETENTION.csv 与 LOCK.json，图见 figures，独立片段见 quantizers.tex。']
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n')
    (out/'PAPER_CLAIMS.md').write_text(f"""# 论文可用范围

## 可以直接引用
- 在四份公开标明的 seed100 分区上，SMQ 实际码字均为 8 bit/dim。对照名义 8 位 SAQ 的实际分段和物理字节见 SAQ_SEGMENTS、STORAGE。相同名义位宽不能推出相同常驻量。
- 预算内 SAQ 在四集的 Top100 IP RMSE 都低于 SMQ。SMQ 在 DEEP 的残差 NMSE 是 RaBitQ 的 10.35 倍，近邻 IP RMSE 为其 1.027 倍。这两种误差的相对差距不能互相替代。
- 同一候选池下 SMQ 在 {nwin('RaBitQ','near100')}/4 集的 Top100 IP RMSE 低于 individual RaBitQ。逐集给表，不省略反例。误差例子用图 01、02、06。
- 建库阶段用图 03 和 STAGES。B1 与 B2 独立实测，自动校准开销只存在于 B2。四集采样、原始 ID、GT 和 SMQ 字段已经核验。

## 必须附条件
- 图 04 只表示查询必需数组。SAQ fit 是受实际容量约束的离散点。MRQ 和 MRQ+ 为低码长单独组，原生精排需要 FP32 数据。
- 图 05 的分母是已路由真命中。完整表示排序和 FP16 头段截断分别报告。固定分区替换了各方法的聚类步骤，无法外推其原生全系统。
- 原空间 NMSE 和残差 NMSE 采用同一重构误差分子。SQ-L2 的方向重构不包含标量范数修正。

## 证据不足
不支持对不同设备的编码时间作算法因果归因，不支持全局最优、跨域、端到端去重、原生 ANN QPS 或无损保证。单个种子没有给出跨分区置信区间。
""")
