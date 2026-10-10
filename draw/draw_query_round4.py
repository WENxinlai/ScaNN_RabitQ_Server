"""Draw fixed-configuration round-4 results without modifying historical data."""
import argparse
import csv
import json
import statistics as st
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
from matplotlib.lines import Line2D
from pathlib import Path
from draw_five_method_publication import ROOT, DATASETS, BATCHES, METHODS, COLORS, MARKERS, LINESTYLES, source_path, rows_for, frontier, sha256


def main():
    p=argparse.ArgumentParser();p.add_argument('--results',type=Path,required=True);a=p.parse_args();out=a.results.resolve()
    runs={ds:json.loads((out/f'{ds}.json').read_text()) for ds in ['LAION','SIFT']}
    assert all(v['status']=='complete' and v['same_index_as_p0'] for v in runs.values())
    selected={};original={};summary=[];sources={};targets=[]
    for ds,r in runs.items():
        sources[ds]={'path':str((out/f'{ds}.json').relative_to(ROOT)),'sha256':sha256(out/f'{ds}.json')}
        selected[ds]={};original[ds]={}
        for b in BATCHES:
            s=r['selections'][str(b)];rows=[v for v in r['full'] if v['batch_size']==b]
            original[ds][b]=[v for v in rows if v['variant']=='reference']
            refs={v['top_c']:v for v in original[ds][b]}
            prev={v['top_c']:v for v in rows if v['variant']==s['previous']}
            rr=[v for v in rows if v['variant']==s['final_variant']];selected[ds][b]=rr
            assert len(rr)==len(refs) and {v['top_c'] for v in rr}==set(refs)
            assert all(v['ids_equal'] and v['scores_equal'] and v['recall_at_10']==refs[v['top_c']]['recall_at_10'] for v in rr)
            speed=[v['qps']/refs[v['top_c']]['qps'] for v in rr];delta=[v['qps']/prev[v['top_c']]['qps'] for v in rr]
            summary.append(dict(dataset=ds,batch=b,variant=s['final_variant'],candidate=s['tile_winner'],accepted=s['accepted'],cached=s['cached'],points=len(rr),speedup_min=min(speed),speedup_median=st.median(speed),speedup_max=max(speed),vs_round3_min=min(delta),vs_round3_median=st.median(delta),vs_round3_max=max(delta)))
    allrows={}
    for ds in DATASETS:
        allrows[ds]={}
        for m in METHODS:
            if m=='Ours' and ds in selected:allrows[ds][m]=sum(selected[ds].values(),[]);continue
            path=source_path(ds,m);allrows[ds][m]=rows_for(json.loads(path.read_text()),m)
            sources[f'{ds}/{m}']={'path':str(path.relative_to(ROOT)),'sha256':sha256(path)}
    fig,axs=plt.subplots(2,2,figsize=(13,8.5))
    for i,ds in enumerate(['LAION','SIFT']):
        for j,b in enumerate(BATCHES):
            ax=axs[i,j];visible=[]
            for label,rr,col,mark,ls in [('Original',original[ds][b],'#777777','x','--'),('Ours',selected[ds][b],COLORS['Ours'],'o','-')]:
                pts=frontier(rr);visible.extend(v['qps'] for v in pts if .85<=v['recall_at_10']<=1)
                ax.plot([v['recall_at_10'] for v in pts],[v['qps'] for v in pts],label=label,color=col,marker=mark,linestyle=ls,markersize=4,markerfacecolor='white')
            ax.set(xlim=(.85,1),ylim=(0,max(visible)*1.12),xlabel='recall@10',ylabel='QPS',title=f'{ds} 1M, batch={b}')
            ax.yaxis.set_major_formatter(FuncFormatter(lambda x,pos:f'{x/1000:g}k'));ax.grid(alpha=.2);ax.legend()
    fig.suptitle('Round 4: paired original / final configuration');fig.tight_layout();fig.savefig(out/'QPS_RECALL_BEFORE_AFTER.png',dpi=180);plt.close(fig)
    fig,axs=plt.subplots(3,2,figsize=(13.2,11))
    for i,ds in enumerate(DATASETS):
        for j,b in enumerate(BATCHES):
            ax=axs[i,j];visible=[]
            for m in METHODS:
                pts=frontier([v for v in allrows[ds][m] if v['batch_size']==b]);visible.extend(v['qps'] for v in pts if .85<=v['recall_at_10']<=1)
                ax.plot([v['recall_at_10'] for v in pts],[v['qps'] for v in pts],label=m,color=COLORS[m],marker=MARKERS[m],linestyle=LINESTYLES[m],markersize=4.5,markerfacecolor='white',linewidth=1.3)
            ax.set(xlim=(.85,1),ylim=(min(visible)*.72,max(visible)*1.55),yscale='log',xlabel='recall@10',ylabel='QPS',title=f'{ds} 1M, batch={b}');ax.grid(which='both',alpha=.2)
    handles=[Line2D([0],[0],label=m,color=COLORS[m],linestyle=LINESTYLES[m],marker=MARKERS[m],markerfacecolor='white') for m in METHODS]
    fig.legend(handles=handles,loc='upper center',ncol=5,bbox_to_anchor=(.5,.98),frameon=False)
    fig.suptitle('GPU ANNS similarity-join comparison',y=.999)
    fig.text(.5,.93,'LAION/SIFT Ours: round 4 validated configuration; T2I and other methods: historical',ha='center',fontsize=10)
    fig.tight_layout(rect=(0,0,1,.92));fig.savefig(out/'QPS_RECALL_5METHODS.png',dpi=220);plt.close(fig)
    lines=['# 第四轮查询优化结果','','同一张V100，LAION/SIFT独立进程串行；相同索引、独立query、cosine精确GT、k10；预热2次＋3×3计时。预处理＋完整pipeline包含任务准备、扫描和最终top-k。','', '| 数据集 | batch | 最终配置 | 新候选通过完整网格 | 原版倍率范围 | 原版倍率中位数 | 第三轮倍率中位数 |','|---|---:|---|---|---:|---:|---:|']
    for s in summary:lines.append(f"| {s['dataset']} | {s['batch']} | {s['variant']} | {s['accepted']} | {s['speedup_min']:.3f}–{s['speedup_max']:.3f}× | {s['speedup_median']:.3f}× | {s['vs_round3_median']:.3f}× |")
    accepted=[x for x in summary if x['accepted']]
    lines.insert(2, f"本轮新候选通过完整预算准入的场景：{len(accepted)}/4。未通过的场景整体保留第三轮后端；原版倍率包含前三轮已经获得的收益，不能归因于本轮。")
    lines+=['','每个batch固定一套配置重放全部预算，只有全部预算不低于本轮配对第三轮实现才接纳新候选；否则整条曲线保留第三轮实现。未混用不同预算的最快实现。所有最终ID/分数/Recall与reference一致。默认reference保持。','', '## 消融与选择','','| 数据集 | batch | 候选 | 诊断预算相对第三轮最小倍率 | 几何均值 |','|---|---:|---|---:|---:|']
    for ds,r in runs.items():
        for b,s in r['selections'].items():
            for v,x in s['ablation_vs_round3'].items():lines.append(f"| {ds} | {b} | {v} | {x['min']:.3f}× | {x['geomean']:.3f}× |")
    lines+=['','## Recall门槛对照','','以下取达到门槛的最快实测点；双方实际Recall不同，CAGRA为历史计时，不能当作精确等Recall的同场比较。','','| 数据集 | batch | 门槛 | 原版QPS | 最终QPS | 历史CAGRA QPS | 最终Recall | CAGRA Recall |','|---|---:|---:|---:|---:|---:|---:|---:|']
    for ds in runs:
        for b in BATCHES:
            for target in [.9,.95,.98]:
                rec={'dataset':ds,'batch':b,'target':target}
                for name,rr in [('original',original[ds][b]),('optimized',selected[ds][b]),('cagra',allrows[ds]['CAGRA'])]:
                    best=max((v for v in rr if v['batch_size']==b and v['recall_at_10']>=target),key=lambda v:v['qps']);rec[name+'_qps']=best['qps'];rec[name+'_recall']=best['recall_at_10']
                targets.append(rec);lines.append(f"| {ds} | {b} | {target:.2f} | {rec['original_qps']/1000:.1f}k | {rec['optimized_qps']/1000:.1f}k | {rec['cagra_qps']/1000:.1f}k | {rec['optimized_recall']:.5f} | {rec['cagra_recall']:.5f} |")
    lines+=['','## 静态准备和诊断限制','']
    for ds,r in runs.items():
        c=r['static_context_preparation'];lines.append(f"- {ds}: context准备{c['seconds']*1000:.3f}ms，{c['allocated_bytes']/1048576:.3f}MiB；属于build/load成本，此次不作为三次构建评测。")
    lines+=['- 插桩诊断保存在JSON，含barrier等待和插桩扰动；不参与QPS。正式计时、交替复测、输入/索引/源码哈希与GPU监测完整保留。','- 此轮未改变分区、评分精度、量化和搜索预算，未提高原Recall上限，未重测其他baseline。','- 原版与前三轮代码保留；原图保留，仅生成两张新PNG。','']
    lines += ['', '## 本轮结论及下一步', '',
              '- 本轮四个场景均保留第三轮。表中对第三轮的1.0倍率表示沿用同一份配置/记录，不代表第四轮候选与第三轮同速；当前两图的Ours是第三轮后端本轮重新测量。',
              '- 查询复用增加shared占用；协作评分增加写回、barrier和部分元数据读取。这些开销可能抵消收益，但本轮没有硬件counter能将回退完全归因到某一项。',
              '- 后续优先研究同一warp内完成WMMA结果读取、评分和有序top-10，减少跨warp同步；再验证D256在重复装载与shared占用之间的折中。以上尚未实现或验证，新性能网格需确认。',
              '- 暂不继续增加整块query常驻shared或全block评分并行。保持候选、评分精度和搜索预算，保留全部负结果供复核。', '']
    (out/'REPORT.md').write_text('\n'.join(lines));(out/'SUMMARY.json').write_text(json.dumps(summary,indent=2)+'\n');(out/'PLOT_SOURCES.json').write_text(json.dumps(sources,indent=2)+'\n')
    with (out/'RECALL_TARGETS.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(targets[0]),lineterminator='\n');w.writeheader();w.writerows(targets)

if __name__=='__main__':main()
