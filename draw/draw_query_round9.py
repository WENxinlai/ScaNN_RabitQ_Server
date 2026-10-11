"""LAION large-batch layout experiment; retain historical panels and sources."""
import csv
import json
from pathlib import Path
import statistics as st
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
from matplotlib.lines import Line2D
from draw_five_method_publication import ROOT, DATASETS, BATCHES, METHODS, COLORS, MARKERS, LINESTYLES, source_path, rows_for, frontier, sha256

OUT=ROOT/'V100/query_optimization/20261011_prefetch'
r=json.loads((OUT/'LAION.json').read_text());assert r['status']=='complete' and r['same_index_as_p0']
s=r['selections']['10000'];b=10000
refs={v['top_c']:v for v in r['full'] if v['variant']=='reference'}
prev={v['top_c']:v for v in r['full'] if v['variant']==s['previous']}
final=[v for v in r['full'] if v['variant']==s['final_variant']]
candidate=[v for v in r['full'] if v['variant']==s['tile_winner']]
ratios=[v['qps']/prev[v['top_c']]['qps'] for v in candidate]
summary=dict(selection=s, candidate_min=min(ratios),candidate_median=st.median(ratios),candidate_max=max(ratios),regressions=[v['top_c'] for v in candidate if v['qps']<prev[v['top_c']]['qps']],final_vs_reference_median=st.median(v['qps']/refs[v['top_c']]['qps'] for v in final))
sources={'LAION/10000/Ours':dict(path=str((OUT/'LAION.json').relative_to(ROOT)),sha256=sha256(OUT/'LAION.json'))}
allrows={}
for ds in DATASETS:
    allrows[ds]={}
    for m in METHODS:
        if m=='Ours':
            values=[]
            for batch in BATCHES:
                if ds=='LAION' and batch==10000:
                    values+=final
                    continue
                p=ROOT/(f'V100/query_optimization/20261011_t2i/{ds}.json' if ds=='T2I' else f'V100/query_optimization/20261011_transfer/{ds}.json')
                old=json.loads(p.read_text())
                variant=old['selections'][str(batch)]['final_variant']
                values += [v for v in old['full'] if v['batch_size']==batch and v['variant']==variant]
                sources[f'{ds}/{batch}/Ours']=dict(path=str(p.relative_to(ROOT)),sha256=sha256(p))
            allrows[ds][m]=values
        else:
            p=source_path(ds,m);allrows[ds][m]=rows_for(json.loads(p.read_text()),m)
        sources[f'{ds}/{m}/historical']=dict(path=str(p.relative_to(ROOT)),sha256=sha256(p))
fig,ax=plt.subplots(figsize=(8,5))
for name,values,col,mark,ls in [('Original',list(refs.values()),'#777777','x','--'),('Ours',final,COLORS['Ours'],'o','-')]:
    pts=frontier(values);ax.plot([v['recall_at_10'] for v in pts],[v['qps'] for v in pts],label=name,color=col,marker=mark,linestyle=ls,markersize=4,markerfacecolor='white')
visible=[v['qps'] for v in final if .85<=v['recall_at_10']<=1]
ax.set(xlim=(.85,1),ylim=(0,max(visible)*1.12),xlabel='recall@10',ylabel='QPS',title='LAION 1M, batch=10000 — original / final')
ax.yaxis.set_major_formatter(FuncFormatter(lambda x,pos:f'{x/1000:g}k'));ax.grid(alpha=.2);ax.legend();fig.tight_layout();fig.savefig(OUT/'QPS_RECALL_BEFORE_AFTER.png',dpi=180);plt.close(fig)
fig,axs=plt.subplots(3,2,figsize=(13.2,11))
for i,ds in enumerate(DATASETS):
    for j,batch in enumerate(BATCHES):
        ax=axs[i,j];visible=[]
        for m in METHODS:
            pts=frontier([v for v in allrows[ds][m] if v['batch_size']==batch]);visible.extend(v['qps'] for v in pts if .85<=v['recall_at_10']<=1)
            ax.plot([v['recall_at_10'] for v in pts],[v['qps'] for v in pts],label=m,color=COLORS[m],marker=MARKERS[m],linestyle=LINESTYLES[m],markersize=4.5,markerfacecolor='white',linewidth=1.3)
        ax.set(xlim=(.85,1),ylim=(min(visible)*.72,max(visible)*1.55),yscale='log',xlabel='recall@10',ylabel='QPS',title=f'{ds} 1M, batch={batch}');ax.grid(which='both',alpha=.2)
handles=[Line2D([0],[0],label=m,color=COLORS[m],linestyle=LINESTYLES[m],marker=MARKERS[m],markerfacecolor='white') for m in METHODS]
fig.legend(handles=handles,loc='upper center',ncol=5,bbox_to_anchor=(.5,.98),frameon=False)
fig.suptitle('GPU ANNS similarity-join comparison',y=.999)
fig.text(.5,.93,'LAION batch=10000 Ours: round 9; remaining panels/methods: archived measurements',ha='center',fontsize=10)
fig.tight_layout(rect=(0,0,1,.92));fig.savefig(OUT/'QPS_RECALL_5METHODS.png',dpi=220);plt.close(fig)
lines=['# 第九轮：LAION大batch寄存器预取','',
'用户确认的LAION 1M、batch10000、单V100；相同索引和独立query，cosine精确GT，k10。预热2次＋3×3；包含预处理/任务准备/扫描/最终topk，其他baseline未重测。','',
f"最终后端：`{s['final_variant']}`；新候选接纳：{s['accepted']}。候选相对配对v6的全44预算倍率：{min(ratios):.4f}–{max(ratios):.4f}×，中位{st.median(ratios):.4f}×；回退预算{summary['regressions']}。",'',
f"最终配置相对原版全预算QPS中位倍率{summary['final_vs_reference_median']:.3f}×，包含此前各轮累计收益。所有ID/分数/Recall一致，默认reference保持。每条曲线固定一个配置，没有逐预算挑选不同实现。",'',
'## 消融','', '| 候选 | 三预算最小倍率（对v6 q32 alias） | 几何均值 |','|---|---:|---:|']
for variant,v in s['ablation_vs_previous'].items():lines.append(f"| {variant} | {v['min']:.4f}× | {v['geomean']:.4f}× |")
lines+=['','## Recall门槛对照','',
'取达到门槛的最快实测点，双方实际Recall可能不同；CAGRA为历史数据，不等同严格等Recall同场比较。','',
'| 门槛 | 原版QPS | 配对v6 QPS | 最终QPS | 历史CAGRA QPS | 最终Recall | CAGRA Recall |','|---|---:|---:|---:|---:|---:|---:|']
targets=[]
for target in [.9,.95,.98]:
    row={'target':target}
    for name,values in [('reference',refs.values()),('previous',prev.values()),('final',final),('cagra',[v for v in allrows['LAION']['CAGRA'] if v['batch_size']==10000])]:
        best=max((v for v in values if v['recall_at_10']>=target),key=lambda v:v['qps']);row[name+'_qps']=best['qps'];row[name+'_recall']=best['recall_at_10']
    targets.append(row);lines.append(f"| {target:.2f} | {row['reference_qps']/1000:.1f}k | {row['previous_qps']/1000:.1f}k | {row['final_qps']/1000:.1f}k | {row['cagra_qps']/1000:.1f}k | {row['final_recall']:.5f} | {row['cagra_recall']:.5f} |")
lines+=['','## 实现与限制','',
'- 独立prefetch_v7.cu，在当前16候选WMMA前发出下一组uint8码读取，16个uint32寄存器槽位/线程；保持48KiB shared，D512/Q32/alias。候选顺序、维度累加顺序、评分与稳定top-10不变。',
'- 该候选同时采用D512专用、固定16项循环展开；本轮测量的是这份预取实现的整体收益，尚未单独消融维度特化/展开与访存重叠的贡献。',
'- 编译生产kernel125寄存器/线程（v6为72），stack/local均0；寄存器增长说明预取有成本。编译资源不当作实测占用率或性能收益。',
'- 原版和全部历史CUDA保留，默认reference。新增后端只支持D512，其他维度明确拒绝。',
'- 无context、无新增静态缓存；runner历史context准备不被查询使用，单列归build/load；无新三次build结果。',
'- 所有原始消融、132条全预算记录、反序复核和GPU监测保留。汇总图仅LAION大batch Ours本轮复测，其余来自最近接纳配置和历史baseline。',
'- 插桩周期只做诊断，不参与QPS；不把局部收益或历史baseline比较当作同场严格等Recall优势。', '',
'## 本轮结论','',
f"预取候选相对同场v6的QPS变化范围{(min(ratios)-1)*100:.2f}%到{(max(ratios)-1)*100:.2f}%，中位{(st.median(ratios)-1)*100:.2f}%；回退点数{len(summary['regressions'])}。最终{'接纳预取候选' if s['accepted'] else '保留v6整条曲线，预取版维持实验状态'}。所有已测ID、分数、Recall一致。", '',
'下一步依据本轮真实结果安排，不自动扩大搜索预算或修改接纳配置。LAION小batch D128布局作为后续独立实验。']
analysis=OUT/'ANALYSIS.md'
if analysis.exists():lines+=['',analysis.read_text().rstrip()]
(OUT/'REPORT.md').write_text('\n'.join(lines)+'\n')
(OUT/'SUMMARY.json').write_text(json.dumps(summary,indent=2)+'\n')
(OUT/'PLOT_SOURCES.json').write_text(json.dumps(sources,indent=2)+'\n')
with (OUT/'RECALL_TARGETS.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=list(targets[0]),lineterminator='\n');w.writeheader();w.writerows(targets)
# Expose incremental performance even if the candidate is rejected.
fig,ax=plt.subplots(figsize=(8,5))
for name,values,col in [('Previous v6',list(prev.values()),'#0072B2'),('Ours',candidate,'#D55E00')]:
    pts=frontier(values)
    ax.plot([v['recall_at_10'] for v in pts],[v['qps'] for v in pts],label=name,color=col,marker='o',markersize=4,markerfacecolor='white')
visible=[v['qps'] for v in candidate+list(prev.values()) if .85<=v['recall_at_10']<=1]
ax.set(xlim=(.85,1),ylim=(0,max(visible)*1.12),xlabel='recall@10',ylabel='QPS',title='LAION 1M, batch=10000 — incremental comparison')
ax.yaxis.set_major_formatter(FuncFormatter(lambda x,pos:f'{x/1000:g}k'));ax.grid(alpha=.2);ax.legend();fig.tight_layout();fig.savefig(OUT/'QPS_RECALL_CANDIDATE.png',dpi=180);plt.close(fig)
print(json.dumps(summary,indent=2))
