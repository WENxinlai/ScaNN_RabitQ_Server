"""SIFT small-batch two-warp results, preserving every historical panel source."""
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
OUT=ROOT/'V100/query_optimization/20261011_sift_twowarp'

def main():
    r=read(OUT/'SIFT.json');assert r['status']=='complete' and r['same_index_as_p0']
    sel=r['selections']['1000'];prev={v['top_c']:v for v in selected(r,1000,'previous')}
    cand=selected(r,1000,'tile_winner');ref={v['top_c']:v for v in selected(r,1000,'reference')};final=selected(r,1000)
    ratios=[v['qps']/prev[v['top_c']]['qps'] for v in cand]
    summary=dict(selection=sel,budgets=len(prev),candidate_min=min(ratios),candidate_median=st.median(ratios),candidate_max=max(ratios),regressions=[v['top_c'] for v in cand if v['qps']<prev[v['top_c']]['qps']],final_vs_reference_median=st.median(v['qps']/ref[v['top_c']]['qps'] for v in final),max_recall=max(v['recall_at_10'] for v in final))
    sources={};data={}
    for ds in DATASETS:
        for batch in BATCHES:
            for method in METHODS:
                extra=dict(measured_this_round=False)
                if method=='Ours':
                    if ds=='SIFT' and batch==1000:path=OUT/'SIFT.json';extra['measured_this_round']=True
                    elif ds=='LAION' and batch==10000:path=ROOT/'V100/query_optimization/20261011_prefetch/LAION.json'
                    elif ds=='T2I':path=ROOT/'V100/query_optimization/20261011_t2i/T2I.json'
                    else:path=ROOT/f'V100/query_optimization/20261011_prefetch_transfer/{ds}.json'
                    run=read(path);values=selected(run,batch)
                    extra.update(variant=run['selections'][str(batch)]['final_variant'],cached=run['selections'][str(batch)]['cached'])
                else:
                    path=source_path(ds,method);values=[v for v in rows_for(read(path),method) if v['batch_size']==batch]
                sources[f'{ds}/{batch}/{method}']=dict(path=str(path.relative_to(ROOT)),sha256=sha256(path),**extra);data[ds,batch,method]=values
    targets=[]
    for target in [.9,.95,.98]:
        row=dict(target=target)
        for label,values in [('reference',ref.values()),('previous',prev.values()),('candidate',cand),('final',final),('cagra',data['SIFT',1000,'CAGRA'])]:
            best=max((v for v in values if v['recall_at_10']>=target),key=lambda v:v['qps'])
            row[label+'_qps']=best['qps'];row[label+'_recall']=best['recall_at_10']
        targets.append(row)
    for name,roles in [('QPS_RECALL_BEFORE_AFTER',[('reference','Original','#777777','x','--'),('final_variant','Ours',COLORS['Ours'],'o','-')]),('QPS_RECALL_PREVIOUS_CANDIDATE',[('previous','Previous','#777777','x','--'),('tile_winner','Candidate',COLORS['Ours'],'o','-')])]:
        fig,ax=plt.subplots(figsize=(7,4.8))
        for role,label,color,marker,style in roles:
            pts=frontier(selected(r,1000,role));ax.plot([v['recall_at_10'] for v in pts],[v['qps'] for v in pts],label=label,color=color,marker=marker,linestyle=style,markersize=4,markerfacecolor='white')
        ax.set(xlim=(.85,1),ylim=(0,None),xlabel='recall@10',ylabel='QPS',title='SIFT 1M, batch=1000');ax.yaxis.set_major_formatter(FuncFormatter(lambda x,pos:f'{x/1000:g}k'));ax.grid(alpha=.2);ax.legend();fig.tight_layout();fig.savefig(OUT/f'{name}.png',dpi=220);plt.close(fig)
    fig,axes=plt.subplots(3,2,figsize=(13.2,11))
    for i,ds in enumerate(DATASETS):
        for j,batch in enumerate(BATCHES):
            ax=axes[i,j];visible=[]
            for method in METHODS:
                pts=frontier(data[ds,batch,method]);visible.extend(v['qps'] for v in pts if .85<=v['recall_at_10']<=1)
                ax.plot([v['recall_at_10'] for v in pts],[v['qps'] for v in pts],label=method,color=COLORS[method],marker=MARKERS[method],linestyle=LINESTYLES[method],markersize=4.5,markerfacecolor='white',linewidth=1.3)
            ax.set(xlim=(.85,1),ylim=(min(visible)*.72,max(visible)*1.55),yscale='log',xlabel='recall@10',ylabel='QPS',title=f'{ds} 1M, batch={batch}');ax.grid(which='both',alpha=.2)
    handles=[Line2D([0],[0],label=m,color=COLORS[m],linestyle=LINESTYLES[m],marker=MARKERS[m],markerfacecolor='white') for m in METHODS]
    fig.legend(handles=handles,loc='upper center',ncol=5,bbox_to_anchor=(.5,.98),frameon=False);fig.suptitle('GPU ANNS similarity-join comparison',y=.999)
    fig.text(.5,.93,'Ours: SIFT small round 11; other panels retain latest accepted results; baselines archived',ha='center',fontsize=9.5)
    fig.tight_layout(rect=(0,0,1,.92));fig.savefig(OUT/'QPS_RECALL_5METHODS.png',dpi=220);plt.close(fig)
    for name,obj in [('SUMMARY',summary),('PLOT_SOURCES',sources)]: (OUT/f'{name}.json').write_text(json.dumps(obj,indent=2)+'\n')
    with (OUT/'RECALL_TARGETS.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(targets[0]),lineterminator='\n');w.writeheader();w.writerows(targets)
    lines=['# SIFT小batch：64线程扫描验证','', '单卡V100、1M、batch1000、固定P0索引、独立query/cosine精确GT/k10。原版、当前v8 q32、v9 q32 64线程；后两者使用context。预热2次＋3×3，预处理均值＋完整pipeline均值；静态准备单列build/load，排除IO/传输/GT/JIT/build。', '',
           f"三预算消融{len(r['ablation'])}条，全25预算{len(r['full'])}条；反序复核{len(r.get('rechecks',[]))}组，保留合并全部计时。ID/分数/Recall全部一致，0非法/重复ID。", '',
           f"候选/当前版全预算倍率：最小{min(ratios):.4f}×、中位{st.median(ratios):.4f}×、最大{max(ratios):.4f}×，回退{len(summary['regressions'])}档。接纳={sel['accepted']}，最终配置`{sel['final_variant']}`。原版累计中位{summary['final_vs_reference_median']:.3f}×，不能归因于本轮单一改动。", '',
           '| Recall门槛 | 当前v8 QPS | 候选v9 QPS | 最终QPS | 历史CAGRA QPS | 最终/CAGRA实际Recall |','|---|---:|---:|---:|---:|---|']
    for v in targets:lines.append(f"| ≥{v['target']:.2f} | {v['previous_qps']/1000:.1f}k | {v['candidate_qps']/1000:.1f}k | {v['final_qps']/1000:.1f}k | {v['cagra_qps']/1000:.1f}k | {v['final_recall']:.5f}/{v['cagra_recall']:.5f} |")
    p=r['static_context_preparation'];lines+=['',f"context准备{p['seconds']*1000:.3f}ms、{p['allocated_bytes']/2**20:.3f}MiB；原先已有，无新增静态缓存。未重测fresh build或baseline。",'', '16项边界/同分/stream测试及memcheck、7项focus racecheck/synccheck、2项真实context组合及memcheck通过。默认reference、历史kernel保留。计时/源码/索引/GT/GPU/绘图来源审计见VALIDATION.json。', '', '汇总仅更新SIFT小batch；其余Ours保留第8/9/10轮接纳结果。CAGRA等为历史数据，不能声明严格等Recall同场优势；逐panel SHA见PLOT_SOURCES.json。所有原始点保留，显示前沿不补造点，不外推Recall。']
    if (OUT/'ANALYSIS.md').exists():lines+=['',(OUT/'ANALYSIS.md').read_text().rstrip()]
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n');print(json.dumps(summary,indent=2))

if __name__=='__main__':main()
