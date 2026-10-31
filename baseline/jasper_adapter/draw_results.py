"""Add validated Jasper measurements to archived resident-query ANNS curves."""
import csv
import json
from pathlib import Path
import statistics
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'draw'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import LogFormatterMathtext
from draw_five_method_publication import rows_for, frontier, sha256, COLORS, MARKERS, LINESTYLES
from draw_query_round10 import selected

OUT=ROOT/'V100/similarity_join_analysis/20261030_jasper'
HISTORY=ROOT/'V100/query_optimization/20261011_routing_transfer/PLOT_SOURCES.json'


def main():
    provenance=json.loads(HISTORY.read_text())
    datasets=['SIFT','T2I','LAION'];batches=[1000,10000]
    methods=['Ours','CAGRA','GGNN','GANNS','BANG','Jasper']
    colors={**COLORS,'Jasper':'#7b3294'};markers={**MARKERS,'Jasper':'v'};styles={**LINESTYLES,'Jasper':'--'}
    runs={ds:json.loads((OUT/ds/'RESULT.json').read_text()) for ds in datasets}
    assert all(v['status']=='complete' and len(v['builds'])==3 and len(v['measurements'])==28 for v in runs.values())
    data={};sources={};raw=[];targets=[];build_rows=[]
    for ds in datasets:
        run=runs[ds]
        for b in batches:
            for method in methods:
                if method=='Jasper':
                    path=OUT/ds/'RESULT.json';values=[v for v in run['measurements'] if v['batch_size']==b]
                    assert all(v['valid'] for v in values)
                else:
                    src=provenance[f'{ds}/{b}/{method}'];path=ROOT/src['path']
                    assert sha256(path)==src['sha256'], f'Historical source changed: {path}'
                    historic=json.loads(path.read_text())
                    if method=='Ours':values=selected(historic,b)
                    else:values=[v for v in rows_for(historic,method) if v['batch_size']==b]
                data[ds,b,method]=values
                sources[f'{ds}/{b}/{method}']=dict(path=str(path.relative_to(ROOT)),sha256=sha256(path),historical=method!='Jasper')
                raw.extend(dict(dataset=ds,batch_size=b,method=method,recall_at_10=v['recall_at_10'],qps=v['qps']) for v in values)
                for threshold in [.85,.9,.95,.98,.99]:
                    eligible=[v for v in values if v['recall_at_10']>=threshold]
                    best=max(eligible,key=lambda v:v['qps']) if eligible else None
                    targets.append(dict(dataset=ds,batch_size=b,method=method,target=threshold,recall_at_10=best['recall_at_10'] if best else None,qps=best['qps'] if best else None))
        times=[v['total_s'] for v in run['builds']]
        build_rows.append(dict(dataset=ds,method='Jasper',seconds_mean=statistics.mean(times),seconds_median=statistics.median(times),rep0=times[0],rep1=times[1],rep2=times[2]))
    fig,axes=plt.subplots(3,2,figsize=(13.2,11))
    for i,ds in enumerate(datasets):
        for j,b in enumerate(batches):
            ax=axes[i,j];visible=[]
            for m in methods:
                pts=frontier(data[ds,b,m])
                visible.extend(v['qps'] for v in pts if .85<=v['recall_at_10']<=1)
                ax.plot([v['recall_at_10'] for v in pts],[v['qps'] for v in pts],label=m,color=colors[m],marker=markers[m],linestyle=styles[m],markerfacecolor='white',markersize=4.5,linewidth=1.3)
            ax.set(xlim=(.85,1),yscale='log',xlabel='recall@10',ylabel='QPS',title=f'{ds} 1M, batch={b}')
            ax.set_ylim(min(visible)*.72,max(visible)*1.55)
            ax.set_xticks([.86,.88,.90,.92,.94,.96,.98,1.0]);ax.yaxis.set_major_formatter(LogFormatterMathtext())
            ax.grid(which='both',alpha=.18)
    handles=[Line2D([0],[0],label=m,color=colors[m],marker=markers[m],linestyle=styles[m],markerfacecolor='white') for m in methods]
    fig.legend(handles=handles,loc='upper center',ncol=6,bbox_to_anchor=(.5,.98),frameon=False)
    fig.suptitle('GPU ANNS similarity-join comparison',y=.999)
    fig.text(.5,.93,'GPU-resident queries; Jasper: 4-bit RaBitQ + FP16 rerank; other methods: archived measurements',ha='center',fontsize=9)
    fig.tight_layout(rect=(0,0,1,.92));fig.savefig(OUT/'QPS_RECALL_6METHODS_JASPER.png',dpi=220);plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4))
    bars=ax.bar(datasets,[v['seconds_mean'] for v in build_rows],color=colors['Jasper'])
    ax.bar_label(bars,fmt='%.2f s');ax.set(ylabel='Complete index build time (s)',title='Jasper 1M: conversion + graph + RaBitQ (mean of 3 builds)')
    fig.tight_layout();fig.savefig(OUT/'JASPER_BUILD_TIME.png',dpi=220);plt.close(fig)
    for name,rows in [('ALL_POINTS',raw),('RECALL_TARGETS',targets),('BUILD_TIMES',build_rows)]:
        with (OUT/f'{name}.csv').open('w') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
    (OUT/'SOURCES.json').write_text(json.dumps(sources,indent=2)+'\n')
    lines=['# Jasper 三数据集百万规模评测', '',
           '已完成 SIFT/T2I/LAION 各1M、两个batch、每batch14个搜索预算，共84个正式点；每数据集3次fresh build。', '',
           '**本轮结论：** 当前Jasper配置的完整建索引时间低于所复用的Ours/CAGRA历史构建均值；在Recall≥.95门槛下，其最快实测查询QPS在六个场景均低于Ours和CAGRA历史点。它呈现构建快、提高Recall后查询代价上升的取舍。LAION最高Recall仅.97480/.97457，本轮网格未达到.98/.99，不能当作这些门槛下的完整对照。具体实际Recall与配置均保留如下。', '',
           '用户确认协议：`baseline/jasper_adapter/FORMAL_PROTOCOL.md`。单卡V100 GPU0，数据集独立进程串行；FP32归一化输入、独立query、cosine精确GT、k=10。Jasper固定R64/L_build64/alpha1.2、4-bit RaBitQ、FP16图向量和末尾精排。', '',
           '## 建索引时间', '',
           '从GPU中的共同FP32输入计时，包含FP16转换、完整建图、量化和同步；排除初始上传、文件读取、JIT。下面每项均为3次fresh build；查询使用第3次的固定图。索引写出及SHA校验合计时间单列于JSON的saved_index.save_s，不能当作纯写出时间。', '',
           '| 数据集 | 三次完整构建(s) | 均值(s) | 中位数(s) | 转换/建图/量化均值(s) |',
           '|---|---|---:|---:|---|']
    for ds,row in zip(datasets,build_rows):
        vals=runs[ds]['builds']
        parts='/'.join(f'{statistics.mean(v[k] for v in vals):.3f}' for k in ['convert_s','graph_s','quantize_s'])
        lines.append(f"| {ds} | {row['rep0']:.3f}/{row['rep1']:.3f}/{row['rep2']:.3f} | {row['seconds_mean']:.3f} | {row['seconds_median']:.3f} | {parts} |")
    lines+=['', '### 与历史构建结果对照', '',
            'Ours使用2026-09-22的cuda_cached_fused三次完整构建均值，CAGRA使用原ANNS评测的三次构建均值。两者为历史参考，本轮未同场重测；Ours当时的构建记录不含后来新增的静态查询context准备。', '',
            '| 数据集 | Ours历史(s) | CAGRA历史(s) | Jasper本轮(s) |', '|---|---:|---:|---:|']
    for ds,row in zip(datasets,build_rows):
        op=ROOT/f'V100/index_build_optimization/20260922/{ds}.json'
        cp=ROOT/provenance[f'{ds}/1000/CAGRA']['path']
        om=json.loads(op.read_text())['methods']['cuda_cached_fused']['build_mean_s']
        cm=json.loads(cp.read_text())['build_mean_s']
        lines.append(f"| {ds} | {om:.3f} | {cm:.3f} | {row['seconds_mean']:.3f} |")
        sources[f'{ds}/historical_build/Ours']=dict(path=str(op.relative_to(ROOT)),sha256=sha256(op),historical=True)
        sources[f'{ds}/historical_build/CAGRA']=dict(path=str(cp.relative_to(ROOT)),sha256=sha256(cp),historical=True)
    lines+=['', '## 查询结果', '',
            'QPS采用GPU常驻口径：FP32 query在GPU → FP16转换 → RaBitQ查询准备 → 图搜索 → FP16向量精排 → GPU上完整top10。计入动态分配、输出整理与同步；排除H2D/D2H。预热2次＋3组×3次调用，QPS=batch/三组平均秒数。', '',
            '其余五方法复用第十三轮汇总的原始来源，SIFT小batch的Ours沿用第十二轮；历史数据并非本轮同场重测。Hitcher采用host-to-host口径，未混入此图。', '',
            '### 各方法达到95% Recall的最快实测点', '',
            '| 数据集/batch | Ours QPS / Recall | CAGRA QPS / Recall | Jasper QPS / Recall |',
            '|---|---:|---:|---:|']
    for ds in datasets:
        for b in batches:
            cells=[]
            for m in ['Ours','CAGRA','Jasper']:
                row=next(v for v in targets if v['dataset']==ds and v['batch_size']==b and v['method']==m and v['target']==.95)
                cells.append(f"{row['qps']/1000:.1f}k / {row['recall_at_10']:.5f}" if row['qps'] else '未达到')
            lines.append(f'| {ds}/{b} | '+ ' | '.join(cells)+' |')
    lines+=['', '门槛表列出实际Recall，不能将不同实际Recall的比值称为严格等Recall加速比；完整85/90/95/98/99%门槛见RECALL_TARGETS.csv。', '',
            '### Jasper实测覆盖', '', '| 数据集/batch | 最低–最高Recall | 最高Recall点QPS | 有效点数 |', '|---|---:|---:|---:|']
    for ds in datasets:
        for b in batches:
            vals=data[ds,b,'Jasper'];best=max(vals,key=lambda v:v['recall_at_10'])
            lines.append(f"| {ds}/{b} | {min(v['recall_at_10'] for v in vals):.5f}–{best['recall_at_10']:.5f} | {best['qps']:.1f} | {len(vals)} |")
    lines+=['', '## 正确性与适用范围', '',
            '接入的24项小规模检查通过，覆盖128/200/512维、低到高beam与保存/加载；正式每点检查ID有效/不重复、分数有限有序、重复输出一致、返回距离与FP16存储向量的独立FP64计算一致。精排基于FP16存储向量；最终Recall始终使用原FP32 cosine GT。', '',
            'Jasper采用官方2026-10-20提交a0173f4的RaBitQ路径，补丁仅涉及sm70构建和R64/L2模板裁剪。该路径与论文不同修订版本、其他GPU或其他参数设置的结果应分开讨论。当前结果只能说明已确认配置的表现；未搜索更多R/alpha/量化位宽，也未启用directional beam search。', '',
            '高beam耗时增长已经实测，具体瓶颈尚未profiling，不能据此归因于某个kernel。未达到目标Recall的区域不外推。展示图使用有效实测Pareto点，全部原始点及结果数组均保留。', '',
            '如后续需要LAION的.98/.99对照，应另行确认诊断范围，区分图的连通/覆盖、4-bit候选排序与FP16精排带来的误差，再决定增加构建L/R、位宽或其他官方搜索路径；当前数据不足以证明Jasper方法本身的Recall上限。', '',
            '## 产物', '',
            '- `QPS_RECALL_6METHODS_JASPER.png`：六方法汇总，原图保留，横轴0.85–1.00、纵轴10的幂次。',
            '- `JASPER_BUILD_TIME.png` / `BUILD_TIMES.csv`：Jasper完整构建3次统计。',
            '- `ALL_POINTS.csv` / `RECALL_TARGETS.csv` / `SOURCES.json`：全部汇总点、门槛与来源SHA。',
            '- `{SIFT,T2I,LAION}/RESULT.json` / `run.log` / `*_neighbors.npz`：计时分组、参数、检查、GPU监测和实际输出。',
            '- `../20261030_jasper_setup/`：编译、来源与正确性证据。', '']
    (OUT/'REPORT.md').write_text('\n'.join(lines))
    (OUT/'SOURCES.json').write_text(json.dumps(sources,indent=2)+'\n')
    print(OUT/'QPS_RECALL_6METHODS_JASPER.png')


if __name__=='__main__':main()
