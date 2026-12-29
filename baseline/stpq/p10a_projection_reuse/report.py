"""Translate the archived data into the experiment report."""
from .common import *
from .summarize import order
names=dict(zip(order,['DEEP','DBpedia','Cohere','GIST']))
def rows(name):return table(OUT/(name+'.csv'))
def by(k):return {(r['dataset'],r['window'],r['method']):r for r in rows(k)}
def fmt(x,p=1):return f'{float(x):.{p}f}'
def ci(r,prefix,dec=3):
    v=[fmt(r[prefix+k],dec) for k in ('median','lo','hi')]
    return f'{v[0]} [{v[1]}, {v[2]}]'
def tab(head,data):
    return '\n'.join(['| '+' | '.join(map(str,x))+' |' for x in [head,['---']*len(head),*data]])+'\n'
def main():
    a=by('ABLATION');s=by('STAGE_BREAKDOWN');m=by('MEMORY')
    audit=read(OUT/'AUDIT.json')
    assert audit['formal_complete'] and audit['equivalent']
    def med(b,d,v):return fmt(a[d,b,v]['ms_median'])
    def num(b,d,v):return float(a[d,b,v]['ms_median'])
    def dif(d,b):return ci(a[d,b,'A4'],'saved_A0_ms_',1)
    def pair(d,b):return ci(a[d,b,'A4'],'vs_N_')
    def step(d,k):return ' → '.join(fmt(s[d,'B2',v][k+'_ms']) for v in ('A0','A4'))
    def mem(d,b):return ' → '.join(fmt(float(m[d,b,v]['peak_max'])/1024,2) for v in ('A0','A4'))
    lead=audit['B2_faster_than_N']
    stage={r['stage']:r for r in rows('STAGE_PAIRS') if (r['dataset'],r['window'],r['method'])==('DBPEDIA','B2','A4')}
    behind=[d for d in order if d not in lead]
    gaps='、'.join(names[d]+' 仍慢 '+fmt(100*(float(a[d,'B2','A4']['vs_N_median'])-1))+'%' for d in behind)
    text=f"**配对统计**　A4 对 A0 的 B2 和 B3 各有 {sum(float(a[d,'B2','A4']['vs_A0_hi'])<1 for d in order)}/4 和 {sum(float(a[d,'B3','A4']['vs_A0_hi'])<1 for d in order)}/4 个区间上界小于 1。与 cuVS 比较，完整建库有 {sum(float(a[d,'B3','A4']['vs_N_hi'])<1 for d in order)}/4 个区间上界小于 1。B2 的四集全胜目标未达到，{gaps}。"
    lines=['# SpectraDedup SMQ · P10-A 投影复用与校准加速',
       f"""A4 在四集全部保持 P9.5 的决策、索引字段、常驻字节与返回 ID。推荐保留为实验候选，原版 A0 继续作为回退。A4 采用校准残差缓存和编码输入共享。DBpedia 的底库校准 GEMM 次数仍是 93 次。A1B 虽将其减至 62 次，但未在开发阶段超过 A1。

**目标核验**　B2 耗时比中位数低于原生 individual 的有 {len(lead)}/4 集（{'、'.join(names[d] for d in lead)}）。下表 N 为同轮 cuVS IVF-RaBitQ individual 8-bit。耗时单位 ms，方括号是按六轮配对的 95% 区间。小于 1 表示 A4 更快。""",
       tab(['底库','B2 原版','B2 A4','B2 N','B2 A4/N','B3 原版','B3 A4','B3 N','B3 A4/N'],
          [[names[d],*[med('B2',d,k) for k in ('A0','A4','N')],pair(d,'B2'),
                       *[med('B3',d,k) for k in ('A0','A4','N')],pair(d,'B3')] for d in order]),
       text,
       '## 复用收益与代价',
       'B1 是参数就绪后的纯编码，A4 的编码部分即 A2。B2 是共享分区后的全部准备，B3 从 GPU 归一化底库重新建库。B1 的原生路径预备输出空间并融合倒排写入。各窗口均独立计时。下表节省按同轮原版减优化版计算，单位 ms，三列不能相加。',
       tab(['底库','B1 A0','B1 A2','B1 N','B1 节省','B2 节省','B3 节省'],
          [[names[d],*[med('B1',d,k) for k in ('A0','A2','N')],ci(a[d,'B1','A2'],'saved_A0_ms_',1),dif(d,'B2'),dif(d,'B3')] for d in order]),
       '### B2 单因素消融',
       '下表为 B2 中位数（ms）。A1 缓存残差和交叉项，A1B 在首次扩窗后重算一次最大宽度并复用，A2 仅共享正式编码输入，A4 组合 A1 和 A2。最后一列显示替换 A1 后的配对时间增量。负数表示 A1B 更快。',
       tab(['底库','A0','A1','A1B','A2','A4','A1B − A1'],
          [[names[d],*[med('B2',d,k) for k in ('A0','A1','A1B','A2','A4')],
            fmt(-float(a[d,'B2','A1B']['saved_A1_ms_median']))] for d in order]),
       '各阶段的中位数为 A0 → A4（ms）。投影列包含访存、GEMM、FP16 转换与偏置。扫描、归并和回放单独统计。见 STAGE_BREAKDOWN.csv 与 STAGE_PAIRS.csv。',
       tab(['底库','校准合计','其中投影','其中精确 GT','其中回放','编码及布局','PCA'],
          [[names[d],*[step(d,k) for k in ('select','project','exact','replay','encoding','pca')]] for d in order]),
       f"""DBpedia 每窗访问同一组 998,848 行，A1 省下 1,997,696 行重复残差准备，覆盖原三次访问的 66.7%。A4 相对 A0 的配对投影节省 {ci(stage['project_ms'],'saved_',1)} ms，校准节省 {ci(stage['select_ms'],'saved_',1)} ms，编码及布局节省 {ci(stage['encoding_ms'],'saved_',1)} ms。投影已经包含在校准内。

独立事件样本中，DBpedia 原版投影路径的 Gather、残差、交叉项分别约 96.9、67.3、89.6 ms，底库 GEMM 合计约 132.9 ms。A1 仍执行三种宽度的投影与偏置，后两窗省掉绝大部分输入准备。A1B 只对底库计算 128 和 256 两种宽度，避免约 491 GFLOP（29.4%），仍需保存原始投影、读取子矩阵、重算各宽度中心投影和偏置。减少的算术量没有形成相对 A1 的实测净优势。其他三集在历史校准中只访问一个窗口，不能依赖跨窗口复用获得同等节省。

### 临时显存

进程峰值为六轮最大采样值（GiB），含上下文与内存池，可能遗漏短暂峰值。常驻为种子 100 的可查询索引（MiB）。B3 每轮另对照相同种子的字节数。A4 的校准缓存和编码临时输出先后使用，无需将两段峰值相加。""",
       tab(['底库','B2 峰值 A0 → A4','B3 峰值 A0 → A4','B3 峰值 N','A0 与 A4 常驻','N 常驻'],
          [[names[d],mem(d,'B2'),mem(d,'B3'),fmt(float(m[d,'B3','N']['peak_max'])/1024,2),
            fmt(m[d,'B2','A4']['index_MiB'],2),fmt(m[d,'B2','N']['index_MiB'],2)] for d in order]),
       'DBpedia 完整残差占 5,852.6 MiB。开发时单测校准，原版、仅缓存交叉项、缓存前八块、缓存全部残差的进程峰值分别为 7,996、8,810、9,464、13,802 MiB。对应中位耗时为 704.6、640.8、616.3、539.0 ms。显存紧张时有分块对照证据，未在正式组合版自动切换缓存策略。',
       'A2 对 A0 的 B1 进程峰值增量为 '+ '、'.join(names[d]+' '+fmt(float(m[d,'B1','A2']['peak_max'])-float(m[d,'B1','A0']['peak_max']),0)+' MiB' for d in order)+'。完整建库的分区训练可以主导显存峰值。采样值的细微差异不足以证明节省了显存。',
       '## 数值边界和负结果',
       '开发阶段 DBpedia 的各项计数按所有访问窗口累计，同一个原始元素在不同窗口可以出现多次。即便最终切分相同，投影或候选分数不同仍不合格。最后一项是后续独立开发时段，正式配对见上表。',
       tab(['开发策略','校准 ms','FP32 不同','FP16 不同','候选记录相同','严格通过'],
          [[r['variant'],fmt(1000*float(r['seconds'])),r['fp32_diff'],r['fp16_diff'],r['candidates_same'],r['valid']] for r in rows('DEVELOPMENT')
            if r['dataset']=='DBPEDIA' and r['variant'] in ['maximum','increment','adaptive','hybrid']]),
       'P7.6 直接复用校准头段在四集均有字段变化。以下是不同版本的分开诊断，按共同 ID 统计 FP16 元素差异数。P10-A 四列依次更改行序及子集、块大小、实际矩阵和投影宽度，均与正式编码头段比较。各列是累积控制，不能相加。',
       tab(['底库','P7.6 头段','P7.6 β_head','新行序与子集','再改块长','再用 PCA 切片','再用校准宽度'],
          [[names[d],*[next(r[k] for r in rows('HISTORICAL_REUSE') if r['dataset']==d) for k in ('head','beta_head')],
            *[r['fp16'] for r in rows('NUMERICS') if r['dataset']==d and r['test'] in ('order_and_subset','row_batch_and_order','order_batch_stride','direct_calibration')]] for d in order]),
       'GIST 的顺序与子集对照已有 36 处差异，改宽度后为 107,604。Cohere 在改变块长后差异明显增加。四个种子 100 的头矩阵切片与编码矩阵实际 stride 一致。不同形状的 FP32 结果在转 FP16 前即出现偏差，已舍入的数值又参与中心交叉项。对 32,768 行单块单独反序或连续化 PCA 切片，所有受测宽度均无 FP16 差异。单独分成两个 16,384 行块时，DBpedia、Cohere 和 GIST 跨受测宽度分别出现 10,472、11,298 和 26,145 处 FP16 差异。具体 cuBLAS 规约路径未采集，不能把历史差异全部归因于某个内核。没有采纳跨阶段头段直用。',
       '## 检索与真实跨集去重',
       '20/20 决策与 20/20 索引逐字段一致，30/30 历史参数下的 Top10 原始 ID 完全一致。种子 100 的四个索引匹配 P9，量化误差与保留率见 QUANT_REUSE.csv，历史 SAQ、MRQ 等参见 REUSE_MANIFEST.csv。下表为新计时，QPS 采用整批吞吐。与 P9.5 旧 QPS 的变化只有描述意义，跨轮未配对。',
       tab(['底库','目标','A4 C/R','A4 Recall','N Recall','A4 QPS','N QPS','A4/N 倍率与区间','A4 相对历史'],
          [[names[r['dataset']],r['target'],r['C']+'/'+r['R'],r['recall'],r['N_recall'],fmt(r['qps'],0),fmt(r['N_qps'],0),
            ('%.2f [%.2f, %.2f]'%tuple(float(r[k]) for k in ('speedup','lo','hi'))) if r.get('lo') else 'N/A',
            fmt(r['historical_change_pct'],2)+'%'] for r in rows('QUERY_REGRESSION')]),
       'Cohere 1M 底库，10K 跨集查询，余弦阈值 0.925。双方都持有额外 3,072,000,000 字节 GPU FP32 核验库。TP、FP、FN 及每轮质量保存在 DEDUP_TRIALS.csv。下表给出时间中位数与六轮最低质量，仅在全部正式轮达标后计算 N/A4 配对时间比。',
       tab(['窗口','A4 ms','N ms','A4 Precision / Recall','N Precision / Recall','N/A4 倍率与区间'],
          [[r['window'],fmt(r['P_ms_median'],3),fmt(r['N_ms_median'],3),
            *[fmt(r[k+'_precision_min'],5)+' / '+fmt(r[k+'_recall_min'],5) for k in ('P','N')],
            ci(r,'speedup_',2) if r.get('speedup_lo') else 'N/A'] for r in rows('DEDUP_REGRESSION')]),
       '六轮 A4 与 P9.5 的去重索引字段和最终判重均相同。2,147 个正例中，每轮检出 2,049 个，漏检 98 个，无误报。原生基线各轮检出量有变化，其最低召回高于 A4。速度结论限定在两侧都满足预设门槛的条件下。双方同轮冷、热判定完全相同。ANN 的额外三次原生质量复查中，Cohere 和 GIST 的命中总数各有 1 次命中波动，均未改变通过判定。',
       '## 剩余瓶颈和适用条件',
       f"DBpedia B2 的编码和布局从 A0 到 A4 为 {step('DBPEDIA','encoding')} ms，校准内部单是投影路径就有 {fmt(s['DBPEDIA','B2','A4']['project_ms'])} ms。后者仍含三次投影、FP16 转换、中心投影和逐宽偏置。其余三集没有宽度扩窗的重复残差可以消除。GIST 的回放中位数为 {fmt(s['GIST','B2','A4']['replay_ms'])} ms，需和投影分开归因。对显存宽裕且与本轮硬件、精度、形状一致的部署，建议优先保留 A2 与完整残差缓存。若移植到不同 GPU 或矩阵库，应重新核验位级一致性。本轮未评估新硬件及新数据分布。",
       '## 复核与交付',
       '完整协议见 PROTOCOL.md、METHOD.md 和四份锁文件。每个数据集的 B1/B2/B3、ANN、IDS、verify 和开发记录在同名目录。所有窗口包含 48 次预热和 288 次正式构建，跨集去重另有 24 次正式测量。详见 AUDIT.json。原始数据与索引不进 Git。实验入口与重画命令见 [README](../../../../baseline/stpq/p10a_projection_reuse/README.md)。',
       '论文素材包括 [校准分解](figures/calibration.pdf)、[消融](figures/ablation.pdf)、[量化准备](figures/preparation.pdf)、[完整建库和显存](figures/build_peak.pdf) 以及 [LaTeX 表格](tables.tex)。所有隔离改动限于 P10-A，保留 P9.5，未启动 P10-B。']
    (OUT/'REPORT.md').write_text('\n\n'.join(lines)+'\n')
if __name__=='__main__':main()
