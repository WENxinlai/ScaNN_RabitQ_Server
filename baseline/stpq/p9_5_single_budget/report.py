"""Redraw from summary tables without loading models, raw embeddings or CUDA."""
from pathlib import Path
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import csv, ast
from types import SimpleNamespace

out=Path('V100/stpq/p9_5_single_budget')/os.environ.get('P95_RUN','run_20261229_01')
figs=out/'figures'
figs.mkdir(exist_ok=True)
def value(x):
    if not x:return None
    try:return ast.literal_eval(x)
    except (ValueError,SyntaxError):return x

def read(file):
    with (out/(file+'.csv')).open() as src:
        return [SimpleNamespace(**{k:value(v) for k,v in r.items()}) for r in csv.DictReader(src)]
def col(rows,key):
    return np.array([getattr(x,key) for x in rows])

b=read('BUILD_SUMMARY')
q=read('QUERY_REGRESSION')
q=[x for x in q if x.seed==100]
d=read('DEDUP_REGRESSION')
m=read('QUANT_REGRESSION')
diag=read('THRESHOLD_DIAGNOSTIC')
eq=read('EQUIVALENCE')
la=read('LAION_BOUNDARY')
names=dict(DEEP256='DEEP',DBPEDIA='DBpedia',GIST='GIST',COHERE='Cohere')
navy,teal,gray,orange='#173655','#007C78','#99ADBF','#B45122'
plt.rcParams.update({'font.size':9,'font.family':'DejaVu Sans','pdf.fonttype':42,'axes.spines.top':False,
 'axes.spines.right':False,'axes.labelcolor':navy,'text.color':navy,'axes.titleweight':'bold',
 'axes.titlesize':10,'axes.edgecolor':gray,'xtick.color':navy,'ytick.color':navy,'ytick.major.size':0})
def save(fig,name):
    for ext in ('png','pdf'):
        fig.savefig(figs/(name+'.'+ext),bbox_inches='tight',dpi=260,pad_inches=.08,
                    metadata={'CreationDate':None,'ModDate':None} if ext=='pdf' else None)
    plt.close(fig)

def draw():
    fig,(ax,c)=plt.subplots(1,2,figsize=(7.25,2.6),layout='constrained')
    y=np.arange(len(b))
    for j,(k,label,color) in enumerate([('P','SMQ 8',teal),('N','cuVS',gray)]):
        w=col(b,k+'_median')
        ax.barh(y+(2*j-1)*.18,w,.32,label=label,color=color)
        for i,v in enumerate(w):ax.text(v+.04,i+(2*j-1)*.18,f'{v:.2f}',va='center',fontsize=8)
    ax.set(yticks=y,yticklabels=[names[x.dataset] for x in b],xlim=(0,4.2),xlabel='Median time (s)')
    ax.legend(frameon=False,loc='lower right',ncol=2,fontsize=8,bbox_to_anchor=(1,.96))
    ax.set_title('Full build',loc='left')
    ax.invert_yaxis()
    a=col(b,'P_N_median')
    c.errorbar(a,y,xerr=[a-col(b,'P_N_lo'),col(b,'P_N_hi')-a],fmt='o',color=teal,capsize=4)
    c.axvline(1,ls='--',lw=1,color=orange)
    for i,v in enumerate(a):c.text(v+.042,i,f'{v:.3f}',va='center')
    c.set(xlim=(.67,1.04),ylim=(len(b)-.5,-.5),yticks=y,yticklabels=[],xlabel='Time ratio, SMQ / cuVS')
    c.set_title('Five paired builds · 95% CI',loc='left')
    save(fig,'build')
    fig,ax=plt.subplots(figsize=(6.7,2.9),layout='constrained')
    y=np.arange(len(q))
    for j,r in enumerate(q):
        if not np.isfinite(r.ratio):
            ax.text(.1,j,'No common pass',va='center',color=orange)
            continue
        ax.hlines(j,1,r.ratio,color='#BAE0DA',lw=5)
        ax.errorbar(r.ratio,j,xerr=[[r.ratio-r.lo],[r.hi-r.ratio]],fmt='o',color=teal,capsize=4)
        ax.text(r.hi+.2,j,f'{r.ratio:.2f}×',va='center')
    ax.axvline(1,ls='--',color=orange,lw=1)
    ax.set(yticks=y,yticklabels=[f'{names[r.dataset]}   {r.target:g}' for r in q],
           xlabel='QPS ratio, SMQ / cuVS   (×)',xlim=(0,max(col(q,'hi'))+1.8))
    ax.invert_yaxis()
    ax.set_title('Fixed ANN points   /   seed 100   /   paired 95% CI',loc='left')
    save(fig,'query')
    fig,axs=plt.subplots(1,2,figsize=(6.7,2.3),layout='constrained')
    for i,row in enumerate(d):
        ax=axs[i];w=1000**i
        for j,k in enumerate(['P','N']):
            v=getattr(row,k+'_median')*w
            ax.barh(j,v,.46,color=[teal,gray][j])
            ax.text(v*.95,j,f'{v:.3f}' if not i else f'{v:.2f}',color='white',weight='bold',ha='right',va='center')
        ax.set_title(['Cold start','Warm index'][i]+f'    {row.speedup_median:.2f}×',loc='left')
        ax.set(yticks=[0,1],yticklabels=['SMQ','cuVS'],ylim=(1.6,-.6),
               xlabel='Median time ('+['s','ms'][i]+')')
    fig.suptitle('Cohere 10K   /   duplicate recall ≥ 95%   /   paired time ratio cuVS / SMQ',fontsize=10)
    save(fig,'dedup')
    fig,ax=plt.subplots(figsize=(6.6,2.6),layout='constrained')
    y=np.arange(len(m))
    for j,(key,label,clr) in enumerate([('B2_P9_s','P9',gray),('B2_median','P9.5',teal)]):
        ax.barh(y+(j-.5)*.37,1000*col(m,key),.32,label=label,color=clr)
        for k,v in enumerate(col(m,key)):ax.text(v*1000+18,k+(j-.5)*.37,f'{v*1000:.1f}',va='center',fontsize=8)
    ax.set(yticks=y,yticklabels=[names[x.dataset] for x in m],xlabel='Median preparation time (ms)',xlim=(0,1920))
    ax.set_title('Fixed partition   /   SMQ with selection and encoding',loc='left')
    ax.invert_yaxis();ax.legend(frameon=False,loc='lower right',ncol=2)
    save(fig,'preparation')

def table(header,rows):
    return '\n'.join('| '+' | '.join(map(str,r))+' |' for r in [header.split(),['---']*len(header.split()),*rows])

def shape(v):return '/'.join(map(str,v)) if v else '拒选'
def interval(a,lo,hi):return f'{a:.3f} [{lo:.3f}, {hi:.3f}]'
def report():
    space=read('CANDIDATE_SPACE')
    hist=read('HISTORY_30')
    points=read('THRESHOLD_POINTS')
    trials=read('BUILD_TRIALS')
    g=[x for x in diag if x.path=='G']
    t=read('DEDUP_TRIALS')
    n=sum(x.pass_all for x in eq)
    valid=[x for x in q if x.passed and x.N_recall>=x.target]
    agg=table('数据集 seed100切分 P秒 N秒 配对P/N及95%区间 P相对旧轮 P/N常驻MiB P/N峰值MiB',[
        [names[x.dataset],shape(next(v.s for v in m if v.dataset==x.dataset)),f'{x.P_median:.4f}',f'{x.N_median:.4f}',
         interval(x.P_N_median,x.P_N_lo,x.P_N_hi),f'{x.P_delta_pct:+.2f}%',f'{x.P_bytes/2**20:.1f} / {x.N_bytes/2**20:.1f}',
         f'{x.P_peak_MiB:.0f} / {x.N_peak_MiB:.0f}'] for x in b])
    ann=table('数据集 目标 C/R/L P召回 N召回 P吞吐 N吞吐 P/N及95%区间 P对旧轮',[
        [names[x.dataset],x.target,f'{x.C}/{x.R}/{x.L}',x.recall,x.N_recall,f'{x.qps:,.0f}',f'{x.N_qps:,.0f}',
         interval(x.ratio,x.lo,x.hi) if x in valid else 'N/A',f'{x.qps_delta_pct:+.2f}%'] for x in q])
    parts=table('数据集 分区 PCA 选型 其中GT 其中投影 其中回放 编码及布局',[
        [names[x.dataset]]+[f'{v*1000:.1f}' for v in [x.partition_s,x.pca_s,x.calibration_s,x.exact_s,x.project_s,x.replay_s,x.encoding_s]] for x in b])
    quant=table('数据集 来源 随机RMSE Top10 Top100 残差NMSE P9纯编码秒 P9准备秒 本轮准备秒 其中校准秒',[
        [names[x.dataset],x.source,f'{x.random:.5g}',f'{x.near10:.5g}',f'{x.near100:.5g}',f'{x.residual_nmse:.5g}',f'{x.B1_P9_s:.5f}',f'{x.B2_P9_s:.5f}',f'{x.B2_median:.5f}',f'{x.calibration_s:.5f}'] for x in m])
    dedup=table('窗口 P秒 N秒 配对N/P及95%区间 P对FinalEvidence P召回率 N召回率区间',[
        [x.window,f'{x.P_median:.6f}',f'{x.N_median:.6f}',interval(x.speedup_median,x.speedup_lo,x.speedup_hi) if x.all_pass else 'N/A',
         f'{x.P_delta_pct:+.2f}%',f'{x.P_recall_min:.5f}',f'{x.N_recall_min:.5f}–{x.N_recall_max:.5f}'] for x in d])
    th=table('种子 原切分 诊断切分 原/诊断建库秒 诊断结果（目标→召回）',[
        [x.seed,shape(p.s),shape(x.s),f'{p.seconds:.3f} / {x.seconds:.3f}',
         '，'.join(f'{v.target} → {v.recall}' for v in points if v.seed==x.seed) or '同索引，未重测'] for x in g
        for p in diag if p.seed==x.seed and p.path=='P'])
    boundary=table('划分 上限 最大h 选择 耗时秒 原因或固定点召回',[
        [x.dataset,x.B_avg,x.max_h,shape(x.s),f'{x.seconds:.3f}',x.reason or ' / '.join(str(getattr(x,k)) for k in ('recall_0.95','recall_0.95814','recall_0.97'))] for x in la])
    text=f"""# SpectraDedup · P9.5 单预算 SMQ 定稿复核

**建议冻结单预算实现和原留一折参数，限定在四集已验证的适用范围。** 8 bit/dim 下，四集各五个种子有 {n}/20 个实例在同种子新旧对照中完全匹配。六个主工作点有 {len(valid)}/6 个双方达到绝对目标。DBpedia 的统一阈值实验以及 LAION 的有限诊断均有失败，不能以四集的等价性替代这两项验证。未启动 P10。

## 完整建库

P 为单预算 SMQ 及采样球面分区，N 为原生 cuVS IVF-RaBitQ individual 8-bit。V100-SXM2-32GB，同一数据集在同卡交错，GPU 归一化 FP32 输入到索引可查询并同步。每条路径一轮预热、五轮正式。时间列为中位数，比值列先求每轮 P/N 再取中位数。区间来自 2,000 次整轮配对重采样。常驻取首种子，峰值为各路径正式轮 NVML 最大观测，包含输入和分配器缓存。

{agg}

四集配对区间上界均低于 1。四集所有种子的 P 常驻均低于本轮对应 N，但 P 构建峰值均更高。P 相对历史 P8.5 的中位数变化在 {min(x.P_delta_pct for x in b):+.2f}% 到 {max(x.P_delta_pct for x in b):+.2f}% 之间。同期 cuVS 的时间也变了，四集 P/N 均高于旧轮。跨轮无配对证据，不能将比值变化归因于预算简化。分区种子 100–104 与噪声共同影响这五轮，N 固定 137。

### 分项中位数（毫秒）

{parts}

GT 是分配器自己的精确伪查询真值。GT、投影、回放已包含在选型。编码包含参数生成和布局，各中位数不相加。完整记录见 BUILD_TRIALS.csv 和 BUILD_SUMMARY.csv。

## 候选与决策

十组候选表中 {sum(x.same_order and x.same_stats for x in space)}/10 组按顺序及字段匹配，逐项差集见 CANDIDATE_SPACE.csv。8 位对旧 Tier 1 的 DEEP、DBpedia、Cohere、GIST、LAION 依次为 7、276、84、132、35 个，LAION 三划分分别核对。9.75 位与 LAION 旧 Tier 2 各有 65 个。两种约束在这些输入上的吻合没有给其他规模提供字节保证。BUDGET_TESTS.csv 和 test_budget.py 同时覆盖更低、更高及紧贴边界的上限。

EQUIVALENCE.csv 对照原始分区、中心、行号、偏移、PCA、128 条伪查询与精确 GT、候选顺序、预测和回放、决策、每字段索引哈希和字节。GIST 的切分随种子变化，顺序为 {'，'.join(shape(x.new) for x in eq if x.dataset=='GIST')}。每个种子与自身旧结果比较。新旧 ID 在旧快照重建和本轮新建库状态重放上直接比较，另核对原归档逐查询命中。历史没有原始返回 ID 文件。旧算法没有被用作新算法的拒选回退。

## ANN 原点回归

{ann}

C 相同，R 和 L 仅适用于 P。吞吐单位为 queries/s。DEEP、DBpedia、GIST 各 1K，Cohere 10K。GPU FP32 查询到 GPU 原始 Top10 ID，含在线步骤，排除上传、编译、建库和 GT。以 5 轮正反两个时段、每段 2 预热加 3 同步测量得到 10 个均值，延迟取中位数。吞吐区间整轮成块，召回差按查询配对，详见 QUERY_REGRESSION.csv。Cohere 的 N 三次校验有 96,698、96,698、96,697 个命中，GIST 对应为 9,485、9,492、9,486，均沿用首次结果。

历史对照中，P 吞吐变化为 {min(x.qps_delta_pct for x in q):+.2f}% 至 {max(x.qps_delta_pct for x in q):+.2f}%。保留所有下降点。不同轮次没有同步配对，无法断定系统性回归或等速。HISTORY_30.csv 中 {sum(x.eligible for x in hist)}/30 个工作点满足复用条件。P8.5 的 30/30 绝对召回和 20/30 联合通过均为历史记录，联合分母是同分区小池参考。留出种子核查 ID，未重做其吞吐网格。

## 量化回归

{quant}

B2 从冻结分区起，重新构造映射、拟合 PCA、自动选择、编码至可查询，四组独立一预热加五轮。B1 纯编码时间取 P9。索引、估计器、分区、映射及 Top100 数值复核均满足复用条件时，采用 P9 的随机、近邻、重构、存储和候选保留结果。Top100 重算最大绝对差为 {max(x.difference for x in m):.3g}。准备时间相比 P9 的变化为 {min(100*(x.B2_median/x.B2_P9_s-1) for x in m):+.2f}% 至 {max(100*(x.B2_median/x.B2_P9_s-1) for x in m):+.2f}%。候选保留率按 R=32/64/128/256 记录在 QUANT_REGRESSION.csv。未重跑第三方基线。

## Cohere 真实跨集去重

{dedup}

1M 底库和 10K 查询。沿用 Final Evidence 独立验证选点 P 4/32、N 8。Top10 后以相同 GPU FP32 原向量核验，阈值 ≥0.925，2,147 个正例。P 每轮 TP 2,049，FP 0，FN 98。两侧全部正式轮满足 Precision ≥99.9% 和重复召回 ≥95%，N 的实际召回更高。额外 FP32 底库 {t[0].verify_bytes/2**20:.2f} MiB，两侧均保留。冷测包含主机输入、归一化与传输、从零建库、检索、核验和主机输出，热测复用已就绪索引与核验底库。两者均排除读盘、离线 GT、JIT 与选点。配对加速取每轮 N/P 的中位数，95% 区间来自五轮配对。新版两窗口的中位时间均高于 Final Evidence，保留该观察，未配对历史不作因果归因。

## DBpedia 统一阈值诊断

{th}

同一预算、分区和 PCA，E2 从 0.90 改为 0.95 后有 {sum(not x.same_index for x in g)}/5 个索引变化。变化项的历史锁定点只有 {sum(x.passed for x in points)}/{len(points)} 达标。该结果仅针对原工作点。没有搜索新阈值或新工作点。独立 API 默认 η=0.95，复现论文需传入 LOCK.json 里的原折参数。历史标定使用过两档 cuVS 预算，运行时准入只看用户指定的码字位宽。

## LAION 边界

{boundary}

三列召回依次对应 32/128、48/128、96/256，目标为 0.95、0.95814、0.97。S102 在 9.75 位下首窗只评估 h=128、160、192，选中 192 后停止，三个预锁点全部未过。其余拒选区分预测与回放阶段，均未触发额外 256 条复核。不能由这些点推断整张网格不可达。

历史动机来自 Final Evidence 的 LAION_CASE.csv。P8 全量球面 S101 上，同为 646,970,884 字节，192/160/160 与 224/64/224 达到 0.97 的最小实测平均扫描行数分别为 274,001.76 和 51,935.31，相差 5.28 倍。该案例与 P9.5 的采样分区、原顺序去重是不同实验。旧 LAION 真实去重依赖 Tier 2，本轮没有对应成绩。

## 证据与复现

- P8.5 17b04a4f、Final Evidence 4e6cca0b、P9 f21d024b。文件指纹见 REUSE_MANIFEST.csv、LOCK.json、SELECTOR_LOCK.json。每组的 JSON 记录逐次时间和验证依据。
- DEEP 原始 split 标志曾直接比较元组和列表。汇总按序列化后三份整数切分逐个比对，保留原字段。第一次查询输出汇总把整张计时字典传给单点函数，四集均在提交检查点前失败。修正索引后重测原点，旧失败日志保留，未用于统计。
- 图表在 figures 下，build、preparation、query、dedup 依次取自 BUILD_SUMMARY、QUANT_REGRESSION、QUERY_REGRESSION、DEDUP_REGRESSION。PNG 和矢量 PDF 共用数据。命令见代码目录 README.md。锁定与执行通过不代表所有诊断通过。
"""
    (out/'REPORT.md').write_text(text)
if __name__=='__main__':
    draw()
    report()
