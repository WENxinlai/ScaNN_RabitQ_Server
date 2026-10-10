"""Publish only completed LAION/SIFT round-2 measurements; preserve older PNGs."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import statistics as st
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
from matplotlib.lines import Line2D
from draw_five_method_publication import ROOT, DATASETS, BATCHES, METHODS, COLORS, MARKERS, LINESTYLES, source_path, rows_for, frontier, sha256


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--results',type=Path,required=True);a=p.parse_args();out=a.results
    runs={ds:json.loads((out/f'{ds}.json').read_text()) for ds in ['LAION','SIFT']}
    assert all(r['status']=='complete' and r['same_index_as_p0'] for r in runs.values())
    fallback_path=out/'SIFT_B1000_FALLBACK.json'
    fallback=json.loads(fallback_path.read_text())
    assert fallback['status']=='complete' and fallback['index_fingerprints']==runs['SIFT']['index_fingerprints']
    fallback_ok=all(v['speedup_vs_reference']>=1 for v in fallback['measurements'] if v['variant']=='scan_split')
    # Replace the whole small-batch experiment, including its paired reference.
    # Never splice the fastest configuration separately at each budget.
    runs['SIFT']['full']=[v for v in runs['SIFT']['full'] if v['batch_size']!=1000]+fallback['measurements']
    runs['SIFT']['selections']['1000']={'tile_winner':'scan_split' if fallback_ok else 'reference','cached':fallback_ok}
    selected={};summary=[];sources={}
    sources['SIFT/b1000_fallback']={'path':str(fallback_path.relative_to(ROOT)),'sha256':sha256(fallback_path),'accepted':fallback_ok}
    for ds,r in runs.items():
        selected[ds]={}
        sources[ds]={'path':str((out/f'{ds}.json').relative_to(ROOT)),'sha256':sha256(out/f'{ds}.json')}
        for b in BATCHES:
            s=r['selections'][str(b)];variant=s['tile_winner'];cached=s['cached']
            rr=[v for v in r['full'] if v['batch_size']==b and v['variant']==variant and v['cached']==cached]
            refs={v['top_c']:v for v in r['full'] if v['batch_size']==b and v['variant']=='reference' and not v['cached']}
            assert len(rr)==len(refs)>0
            assert all(v['recall_at_10']==refs[v['top_c']]['recall_at_10'] and v.get('ids_equal',variant=='reference') and v.get('scores_equal',variant=='reference') for v in rr)
            selected[ds][b]=rr
            ss=[v['qps']/refs[v['top_c']]['qps'] for v in rr]
            previous=('scan_split_d128' if b==1000 else 'scan_split') if ds=='LAION' else 'reference'
            previous_rows={v['top_c']:v for v in r['full'] if v['batch_size']==b and v['variant']==previous and not v['cached']}
            ps=[v['qps']/previous_rows[v['top_c']]['qps'] for v in rr]
            summary.append(dict(dataset=ds,batch=b,variant=variant,cached=cached,points=len(rr),speedup_min=min(ss),speedup_median=st.median(ss),speedup_max=max(ss),all_points_nonregressing=min(ss)>=1,previous_variant=previous,versus_previous_min=min(ps),versus_previous_median=st.median(ps),versus_previous_max=max(ps)))
    fig,axs=plt.subplots(2,2,figsize=(13,8.5))
    for i,ds in enumerate(['LAION','SIFT']):
        for j,b in enumerate(BATCHES):
            ax=axs[i,j]
            refs=[v for v in runs[ds]['full'] if v['batch_size']==b and v['variant']=='reference' and not v['cached']]
            ymax=0
            for label,color,marker,ls,rr in [('Original','#777777','x','--',refs),('Ours',COLORS['Ours'],'o','-',selected[ds][b])]:
                pts=frontier(rr);ax.plot([v['recall_at_10'] for v in pts],[v['qps'] for v in pts],label=label,color=color,marker=marker,linestyle=ls,markersize=4,markerfacecolor='white')
                ymax=max(ymax,max(v['qps'] for v in pts if .85<=v['recall_at_10']<=1))
            ax.set(xlim=(.85,1),ylim=(0,ymax*1.12),xlabel='recall@10',ylabel='QPS',title=f'{ds} 1M, batch={b}')
            ax.yaxis.set_major_formatter(FuncFormatter(lambda x,pos:f'{x/1000:g}k'));ax.grid(alpha=.2);ax.legend()
    fig.suptitle('Query tile optimization: paired original / selected configuration')
    fig.tight_layout();fig.savefig(out/'QPS_RECALL_BEFORE_AFTER.png',dpi=180);plt.close(fig)
    allrows={}
    for ds in DATASETS:
        allrows[ds]={}
        for method in METHODS:
            if method=='Ours' and ds in selected:
                allrows[ds][method]=sum([selected[ds][b] for b in BATCHES],[]);continue
            path=source_path(ds,method);allrows[ds][method]=rows_for(json.loads(path.read_text()),method)
            sources[f'{ds}/{method}']={'path':str(path.relative_to(ROOT)),'sha256':sha256(path)}
    fig,axs=plt.subplots(3,2,figsize=(13.2,11))
    for i,ds in enumerate(DATASETS):
        for j,b in enumerate(BATCHES):
            ax=axs[i,j];visible=[]
            for method in METHODS:
                pts=frontier([v for v in allrows[ds][method] if v['batch_size']==b]);visible += [v['qps'] for v in pts if .85<=v['recall_at_10']<=1]
                ax.plot([v['recall_at_10'] for v in pts],[v['qps'] for v in pts],label=method,color=COLORS[method],linestyle=LINESTYLES[method],marker=MARKERS[method],markersize=4.5,markerfacecolor='white',linewidth=1.3)
            ax.set(xlim=(.85,1),ylim=(min(visible)*.72,max(visible)*1.55),yscale='log',xlabel='recall@10',ylabel='QPS',title=f'{ds} 1M, batch={b}');ax.grid(which='both',alpha=.2)
    handles=[Line2D([0],[0],label=m,color=COLORS[m],linestyle=LINESTYLES[m],marker=MARKERS[m],markerfacecolor='white') for m in METHODS]
    fig.legend(handles=handles,loc='upper center',ncol=5,bbox_to_anchor=(.5,.98),frameon=False)
    fig.suptitle('GPU ANNS similarity-join comparison',y=.999)
    fig.text(.5,.93,'LAION/SIFT Ours: round 2; T2I and other methods: historical measurements',ha='center',fontsize=10)
    fig.tight_layout(rect=(0,0,1,.92));fig.savefig(out/'QPS_RECALL_5METHODS.png',dpi=220);plt.close(fig)
    lines=['# 第二轮query tile与静态元数据缓存结果','', 'LAION/SIFT在同一V100分进程串行运行，每个数据集固定索引；原版同卡配对。预热2次＋3×3计时，预处理和完整pipeline相加，新增任务准备计入查询。T2I及其他baseline保留历史数据。','', '| 数据集 | batch | 固定配置 | 静态缓存 | 预算数 | QPS倍率范围 | 中位数 | 全点≥原版 |','|---|---:|---|---|---:|---:|---:|---|']
    for s in summary:lines.append(f"| {s['dataset']} | {s['batch']} | {s['variant']} | {s['cached']} | {s['points']} | {s['speedup_min']:.3f}–{s['speedup_max']:.3f}× | {s['speedup_median']:.3f}× | {s['all_points_nonregressing']} |")
    lines+=['', 'SIFT batch=1000最初选出的tile16＋缓存，在完整网格top_c=512/768/1024下降约2%/6%/9%，原始结果保留在SIFT.json。随后在同一索引、同一GPU补跑tile64＋缓存的全部25个预算。最终图使用整条补测曲线及其配对原版，不逐点拼接配置。',
            f'补救配置全预算不回退：{fallback_ok}。若为False，SIFT小batch保留原版。',
            'LAION小batch相对上轮的最低倍率约0.993（top_c=2000），个别高预算点约持平；相对最初原版全部提升。默认reference保持不变，优化后端显式启用。',
            '', '相对上一轮LAION固定配置（SIFT以原版为基线）：', '', '| 数据集 | batch | 上轮配置 | 新版/上轮范围 | 中位数 |', '|---|---:|---|---:|---:|']
    for v in summary:
        lines.append(f"| {v['dataset']} | {v['batch']} | {v['previous_variant']} | {v['versus_previous_min']:.3f}–{v['versus_previous_max']:.3f}× | {v['versus_previous_median']:.3f}× |")
    targets=[]
    lines+=['','## Recall门槛实测对照','','每项取Recall≥门槛的最快实测点，不插值。CAGRA为历史测量；实际Recall与Ours可能不同。','','| 数据集 | batch | 门槛 | 原版QPS | 新版QPS | 历史CAGRA QPS | 新版Recall | CAGRA Recall |','|---|---:|---:|---:|---:|---:|---:|---:|']
    for ds,r in runs.items():
        for b in BATCHES:
            for target in [.90,.95,.98]:
                record={'dataset':ds,'batch':b,'target':target}
                for method,rr in [('original',[v for v in r['full'] if v['variant']=='reference' and not v['cached']]),('optimized',selected[ds][b]),('cagra',allrows[ds]['CAGRA'])]:
                    best=max([v for v in rr if v['batch_size']==b and v['recall_at_10']>=target],key=lambda v:v['qps'])
                    record[method+'_qps']=best['qps'];record[method+'_recall']=best['recall_at_10']
                targets.append(record)
                lines.append(f"| {ds} | {b} | {target:.2f} | {record['original_qps']/1000:.1f}k | {record['optimized_qps']/1000:.1f}k | {record['cagra_qps']/1000:.1f}k | {record['optimized_recall']:.5f} | {record['cagra_recall']:.5f} |")
    with (out/'RECALL_TARGETS.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(targets[0]),lineterminator='\n');writer.writeheader();writer.writerows(targets)
    lines+=['','选择基于三个诊断预算的几何均值，再固定配置重放全部历史预算；没有逐预算拼接最快实现。若全点无回退栏为False，不能宣布通过无回退验收，应查阅保留的配对/复测组。所有预算的返回ID、分数与Recall一致。','', '## 静态缓存准备成本','']
    for ds,r in runs.items():
        c=r['static_context_preparation'];lines.append(f"- {ds}: {c['seconds']*1000:.3f}ms，新增{c['allocated_bytes']/1048576:.3f}MiB。此成本属于build/load；原始索引准备为一次，不代表三次构建成绩。")
    c=fallback['context_preparation'];lines.append(f"- SIFT小batch补测context准备：{c['seconds']*1000:.3f}ms，{c['allocated_bytes']/1048576:.3f}MiB。")
    lines+=['','## 扫描内部诊断','', '以下为插桩block周期之和占比，含同步等待且受插桩影响，不是原kernel墙钟耗时比例；不参与正式QPS。SIFT小batch诊断对应被淘汰的tile16，不能作为最终tile64的精确成本拆分。','', '| 数据集 | batch | 后端 | top_c | 装载/等待 | WMMA/等待 | 评分及局部top10/等待 | 输出/等待 |','|---|---:|---|---:|---:|---:|---:|---:|']
    for ds,r in runs.items():
        for v in r['diagnostics']:lines.append(f"| {ds} | {v['batch_size']} | {v['variant']} | {v['top_c']} | "+' | '.join(f'{f:.1%}' for f in v['fractions'])+' |')
    lines+=['','完整源码与索引哈希、消融、失败及复测组保留在两份JSON，QUEUE.json记录严格串行的开始/结束时间。图一仅Original/Ours两条曲线；图二五方法。原历史图不覆盖。','']
    (out/'REPORT.md').write_text('\n'.join(lines))
    (out/'SUMMARY.json').write_text(json.dumps(summary,indent=2)+'\n');(out/'PLOT_SOURCES.json').write_text(json.dumps(sources,indent=2)+'\n')
    print('Generated',out)


if __name__=='__main__':main()
