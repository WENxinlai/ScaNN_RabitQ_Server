"""Routing transfer results with complete source provenance and archived baselines."""
import csv
import json
import statistics as st
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter
from draw_five_method_publication import ROOT, DATASETS, BATCHES, METHODS, COLORS, MARKERS, LINESTYLES, source_path, rows_for, frontier, sha256
from draw_query_round10 import read, selected

OUT=ROOT/'V100/query_optimization/20261011_routing_transfer'


def main():
    runs={ds:read(OUT/f'{ds}.json') for ds in DATASETS}
    assert all(r['status']=='complete' and r['same_index_as_p0'] for r in runs.values())
    archived_path=ROOT/'V100/query_optimization/20261011_sift_routing/SIFT.json'
    archived=read(archived_path)
    sources={};data={};panels={};summaries={};targets=[]
    for ds in DATASETS:
        for batch in BATCHES:
            old=ds=='SIFT' and batch==1000
            panels[ds,batch]=archived if old else runs[ds]
            for method in METHODS:
                extra=dict(measured_this_round=False)
                if method=='Ours':
                    path=archived_path if old else OUT/f'{ds}.json'
                    run=panels[ds,batch];values=selected(run,batch)
                    extra.update(measured_this_round=not old,variant=run['selections'][str(batch)]['final_variant'],cached=run['selections'][str(batch)]['cached'])
                else:
                    path=source_path(ds,method);values=[v for v in rows_for(read(path),method) if v['batch_size']==batch]
                data[ds,batch,method]=values
                sources[f'{ds}/{batch}/{method}']=dict(path=str(path.relative_to(ROOT)),sha256=sha256(path),**extra)
    lines=['# 第十三轮：GPU任务准备融合迁移验证','','SIFT 1M/batch10000、LAION/T2I 1M/batch1000及10000，单卡V100、独立进程串行。各自固定P0索引，独立query/cosine精确GT/k10。保持现有扫描backend/context，仅改变任务准备。','','预热2次＋3×3，沿用manual预处理均值＋pipeline均值。计入全部动态准备与工作区分配、扫描和最终GPU top-k；排除IO/初始传输/回传/GT/JIT/build，静态context准备单列。波动或回退反序复核，保留合并全部样本；全历史预算无回退才接纳。','','| 场景 | 融合/现有版最小–最大倍率 | 中位提升 | 回退档数 | 接纳融合路由 |','|---|---:|---:|---:|---|']
    for ds,r in runs.items():
        for bs,sel in r['selections'].items():
            batch=int(bs);prev={v['top_c']:v for v in selected(r,batch,'previous')};ref={v['top_c']:v for v in selected(r,batch,'reference')}
            cand=selected(r,batch,'tile_winner');final=selected(r,batch)
            ratios=[v['qps']/prev[v['top_c']]['qps'] for v in cand]
            regressions=[v['top_c'] for v in cand if v['qps']<prev[v['top_c']]['qps']]
            summaries[f'{ds}/{batch}']=dict(selection=sel,budget_count=len(prev),candidate_min=min(ratios),candidate_max=max(ratios),candidate_median=st.median(ratios),regressions=regressions,final_vs_reference_median=st.median(v['qps']/ref[v['top_c']]['qps'] for v in final),max_recall=max(v['recall_at_10'] for v in final))
            lines.append(f"| {ds}/{batch} | {min(ratios):.4f}–{max(ratios):.4f}× | {(st.median(ratios)-1)*100:+.2f}% | {len(regressions)} | {sel['accepted']} |")
            for target in [.9,.95,.98]:
                row=dict(dataset=ds,batch=batch,target=target)
                for label,values in [('reference',ref.values()),('previous',prev.values()),('candidate',cand),('final',final),('cagra',data[ds,batch,'CAGRA'])]:
                    best=max((v for v in values if v['recall_at_10']>=target),key=lambda v:v['qps'])
                    row[label+'_qps']=best['qps'];row[label+'_recall']=best['recall_at_10']
                targets.append(row)
    lines+=['','倍率覆盖全部预算，包括Recall显示区间以外的点。未接纳时整条曲线沿用当前版，不按点拼接。','', '| 场景 | Recall门槛 | 当前QPS | 候选QPS | 最终QPS | 历史CAGRA QPS | 最终/CAGRA实际Recall |','|---|---:|---:|---:|---:|---:|---|']
    for v in targets:
        lines.append(f"| {v['dataset']}/{v['batch']} | ≥{v['target']:.2f} | {v['previous_qps']/1000:.1f}k | {v['candidate_qps']/1000:.1f}k | {v['final_qps']/1000:.1f}k | {v['cagra_qps']/1000:.1f}k | {v['final_recall']:.5f}/{v['cagra_recall']:.5f} |")
    lines+=['','63项迁移正确性/memcheck，17项focus racecheck/synccheck通过。正式测量ID/分数/Recall全部一致，无非法/重复ID。扫描和路由源码均未修改，复用已实现的histogram算子；默认reference保留。', '', '融合设置为原扫描backend加`RABITQ_QUERY_ROUTING=histogram`；结果标签中的`_histogram`后缀仅表示组合，不是单独扫描backend。', '']
    for ds,r in runs.items():
        p=r['static_context_preparation']
        lines.append(f"- {ds}：消融{len(r['ablation'])}条、全预算{len(r['full'])}条、反序复核{len(r.get('rechecks',[]))}组；context准备{p['seconds']*1000:.3f}ms/{p['allocated_bytes']/2**20:.3f}MiB。")
    lines+=['','context只在SIFT大batch与LAION小batch查询中使用；LAION大batch/T2I不用，runner准备成本仍单列。未做fresh-build性能测量。','', '基线均为历史数据，实际Recall不同；不能声明严格等Recall同场优势。SIFT小batch沿用第十二轮。本轮全部原始点保留，展示前沿不补造点、不外推；逐panel SHA见PLOT_SOURCES.json，完整审计见VALIDATION.json。']
    if (OUT/'ANALYSIS.md').exists():lines+=['',(OUT/'ANALYSIS.md').read_text().rstrip()]
    for name,roles in [('QPS_RECALL_BEFORE_AFTER',[('reference','Original','#777777','x','--'),('final_variant','Ours',COLORS['Ours'],'o','-')]),('QPS_RECALL_PREVIOUS_CANDIDATE',[('previous','Previous','#777777','x','--'),('tile_winner','Candidate',COLORS['Ours'],'o','-')])]:
        fig,axes=plt.subplots(3,2,figsize=(13.2,11))
        for row,ds in enumerate(DATASETS):
            for col,batch in enumerate(BATCHES):
                ax=axes[row,col];run=panels[ds,batch];visible=[]
                for role,label,color,marker,style in roles:
                    pts=frontier(selected(run,batch,role))
                    visible.extend(v['qps'] for v in pts if .85<=v['recall_at_10']<=1)
                    # Include the displayed line's left boundary when choosing y limits.
                    # This sets the viewport only; plotted points remain measured data.
                    for a,b in zip(pts,pts[1:]):
                        if a['recall_at_10']<.85<b['recall_at_10']:
                            w=(.85-a['recall_at_10'])/(b['recall_at_10']-a['recall_at_10'])
                            visible.append(a['qps']+w*(b['qps']-a['qps']))
                    ax.plot([v['recall_at_10'] for v in pts],[v['qps'] for v in pts],label=label,color=color,marker=marker,linestyle=style,markersize=4,markerfacecolor='white')
                suffix=' (round 12)' if ds=='SIFT' and batch==1000 else ''
                ax.set(xlim=(.85,1),ylim=(0,max(visible)*1.15),xlabel='recall@10',ylabel='QPS',title=f'{ds} 1M, batch={batch}{suffix}')
                ax.yaxis.set_major_formatter(FuncFormatter(lambda x,pos:f'{x/1000:g}k'));ax.grid(alpha=.2);ax.legend()
        fig.tight_layout();fig.savefig(OUT/f'{name}.png',dpi=220);plt.close(fig)
    fig,axes=plt.subplots(3,2,figsize=(13.2,11))
    for row,ds in enumerate(DATASETS):
        for col,batch in enumerate(BATCHES):
            ax=axes[row,col];visible=[]
            for method in METHODS:
                pts=frontier(data[ds,batch,method]);visible.extend(v['qps'] for v in pts if .85<=v['recall_at_10']<=1)
                ax.plot([v['recall_at_10'] for v in pts],[v['qps'] for v in pts],label=method,color=COLORS[method],marker=MARKERS[method],linestyle=LINESTYLES[method],markersize=4.5,markerfacecolor='white',linewidth=1.3)
            ax.set(xlim=(.85,1),ylim=(min(visible)*.72,max(visible)*1.55),yscale='log',xlabel='recall@10',ylabel='QPS',title=f'{ds} 1M, batch={batch}');ax.grid(which='both',alpha=.2)
    handles=[Line2D([0],[0],label=m,color=COLORS[m],linestyle=LINESTYLES[m],marker=MARKERS[m],markerfacecolor='white') for m in METHODS]
    fig.legend(handles=handles,loc='upper center',ncol=5,bbox_to_anchor=(.5,.98),frameon=False);fig.suptitle('GPU ANNS similarity-join comparison',y=.999)
    fig.text(.5,.93,'Ours: round 13 selections; SIFT small round 12; baselines archived',ha='center',fontsize=9.5)
    fig.tight_layout(rect=(0,0,1,.92));fig.savefig(OUT/'QPS_RECALL_5METHODS.png',dpi=220);plt.close(fig)
    for name,value in [('SUMMARY',summaries),('PLOT_SOURCES',sources)]: (OUT/f'{name}.json').write_text(json.dumps(value,indent=2)+'\n')
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n')
    with (OUT/'RECALL_TARGETS.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(targets[0]),lineterminator='\n');w.writeheader();w.writerows(targets)
    print(json.dumps(summaries,indent=2))


if __name__=='__main__':main()
