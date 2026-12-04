"""Create PNGs/tables from completed recorded measurements only."""
import csv
import json
import statistics as st
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from baseline.rabitq_comparison.common import dump,digest
from .suite import RUN

LABEL={'fp16':'E-means+FP16 (no quantization)','pq':'E-means+PQ','avq':'E-means+AVQ',
       'avq_predecoded':'E-means+AVQ (predecoded FP16)'}
COLORS={'fp16':'#0072B2','pq':'#777777','avq':'#D55E00','avq_predecoded':'#009E73'}
MARKERS={'fp16':'o','pq':'s','avq':'^','avq_predecoded':'D'}


def main():
    builds=[json.loads((RUN/f'build_{i}.json').read_text()) for i in range(3)]
    queries=json.loads((RUN/'query.json').read_text())
    assert all(b['status']=='complete' for b in [*builds,queries])
    assert queries['partition_hashes']==builds[0]['partition_hashes']
    rows=queries['full'];assert len(rows)==200
    oracle=json.loads((RUN/'FULL_INDEX_ORACLE.json').read_text())
    assert oracle['status']=='passed'
    for batch in (1000,10000):
        for m in LABEL:
            subset=[r for r in rows if r['batch']==batch and r['method']==m]
            assert len(subset)==25 and len({r['top_c'] for r in subset})==25
            assert all(r['avq_decode_ids_scores_exact'] for r in subset)
    fields=['method','batch','top_c','recall','qps','mean_s','candidate_coverage','scanned_mean','scanned_p95']
    with (RUN/'ALL_POINTS.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore',lineterminator='\n');w.writeheader();w.writerows(rows)
    plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False})
    def qpfigure(methods,filename,title,xlim=None):
        fig,axes=plt.subplots(1,2,figsize=(13.2,4.5))
        for ax,batch in zip(axes,(1000,10000)):
            for m in methods:
                pts=sorted([r for r in rows if r['method']==m and r['batch']==batch],key=lambda r:r['top_c'])
                ax.plot([r['recall'] for r in pts],[r['qps'] for r in pts],label=LABEL[m],
                    color=COLORS[m],marker=MARKERS[m],markersize=4,markerfacecolor='white',linewidth=1.6)
            lower=min(r['recall'] for r in rows if r['batch']==batch and r['method'] in methods)
            bounds=xlim if xlim else (max(0,np.floor(lower*20)/20),1.0)
            ax.set(xlabel='recall@10',ylabel='QPS',yscale='log',xlim=bounds,title=f'SIFT 1M, batch={batch}')
            ax.grid(True,which='both',alpha=.18)
            if xlim:
                missing=[m for m in methods if max(r['recall'] for r in rows if r['batch']==batch and r['method']==m)<xlim[0]]
                if missing:ax.text(.98,.04,'Below range: '+', '.join(LABEL[m] for m in missing),transform=ax.transAxes,ha='right',fontsize=9)
        handles,labels=axes[0].get_legend_handles_labels()
        fig.suptitle(title,y=.99)
        fig.legend(handles,labels,loc='upper center',bbox_to_anchor=(.5,.93),ncol=len(methods),fontsize=10,frameon=False)
        fig.tight_layout(rect=(0,0,1,.84));fig.savefig(RUN/filename,dpi=180);plt.close(fig)
    qpfigure(('fp16','pq','avq'),'QPS_RECALL.png','Same E-means partition and scan geometry; no exact refinement')
    qpfigure(('fp16','pq','avq'),'QPS_RECALL_TARGET_RANGE.png','Target range; points below 0.85 remain in the full-range figure',(.85,1.0))
    qpfigure(('avq','avq_predecoded'),'DECODE_COST.png','Same AVQ reconstruction: on-chip decode vs predecoded FP16')
    fig,axes=plt.subplots(1,2,figsize=(13.2,4.5))
    for ax,batch in zip(axes,(1000,10000)):
        pts=sorted([r for r in rows if r['method']=='fp16' and r['batch']==batch],key=lambda r:r['top_c'])
        ax.plot([r['top_c'] for r in pts],[r['candidate_coverage'] for r in pts],'k--',label='Exact-GT candidate coverage')
        for m in ('fp16','pq','avq'):
            pts=sorted([r for r in rows if r['method']==m and r['batch']==batch],key=lambda r:r['top_c'])
            ax.plot([r['top_c'] for r in pts],[r['recall'] for r in pts],color=COLORS[m],label=LABEL[m],marker=MARKERS[m],markersize=3)
        ax.set(xlabel='Searched clusters (top_c)',ylabel='recall@10 / candidate coverage',xscale='log',title=f'SIFT, batch={batch}')
        ax.grid(alpha=.2);ax.legend(fontsize=9)
    fig.tight_layout();fig.savefig(RUN/'QUALITY_VS_BUDGET.png',dpi=180);plt.close(fig)
    summary={}
    for m in LABEL:
        times=[b['methods'][m]['total_seconds'] for b in builds]
        summary[m]=dict(build_mean_s=st.mean(times),build_std_s=st.stdev(times),build_median_s=st.median(times),
            build_times_s=times,storage_bytes=sum(queries['storage'][m].values()),
            build_peak_active_bytes=max(b['methods'][m]['peak_active_bytes'] for b in builds),
            encoding_mean_s=st.mean([b['methods'][m].get('encoding',{}).get('seconds',0) for b in builds]),
            layout_mean_s=st.mean([b['methods'][m]['layout']['seconds'] for b in builds]))
    fig,axes=plt.subplots(1,2,figsize=(11.5,4.2));ms=list(LABEL)
    for ax,key,title,ylabel in [(axes[0],'build_mean_s','Prepared-index cost (3 repeats)','Seconds'),
                                (axes[1],'storage_bytes','Stored index tensors','MiB')]:
        vals=[summary[m][key]/(2**20 if key=='storage_bytes' else 1) for m in ms]
        bars=ax.bar(range(len(ms)),vals,color=[COLORS[m] for m in ms])
        if key=='build_mean_s':ax.errorbar(range(len(ms)),vals,yerr=[summary[m]['build_std_s'] for m in ms],fmt='none',color='black',capsize=3)
        ax.bar_label(bars,labels=[f'{v:.2f}' for v in vals],padding=5,fontsize=10)
        ax.set_xticks(range(len(ms)),['FP16','PQ','AVQ','AVQ\npredecoded']);ax.set(title=title,ylabel=ylabel,ylim=(0,max(vals)*1.22));ax.grid(axis='y',alpha=.15)
    fig.tight_layout();fig.savefig(RUN/'BUILD_STORAGE.png',dpi=180);plt.close(fig)
    # Matched-recall selection uses measured points only, with no extrapolation.
    selected=[]
    for batch in (1000,10000):
        for target in (.85,.90,.95,.98):
            for m in ('fp16','pq','avq'):
                eligible=[r for r in rows if r['method']==m and r['batch']==batch and r['recall']>=target]
                best=max(eligible,key=lambda r:r['qps']) if eligible else None
                selected.append(dict(batch=batch,target=target,method=m,
                    measured=None if best is None else {k:best[k] for k in ('top_c','recall','qps')}))
    dump(RUN/'SUMMARY.json',dict(build=summary,stages={stage:st.mean([b['stages'][stage]['seconds'] for b in builds]) for stage in builds[0]['stages']},
        matched_recall=selected,quality=queries['encoding_audit']))
    lines=['# SIFT E-means＋残差PQ/AVQ：首轮结果','',
        '本轮在单张V100上完成3次新构建、两个batch各25档搜索预算。主实验共享E-means分区；PQ和AVQ共享同一码本，查询计算与任务组织一致。AVQ只调整码字编号。',
        '', '结果：AVQ相对同码本PQ的最大预算Recall提高约13个百分点，当前索引存储相对FP16减少73.39%；片上解码版本的查询速度仍低于FP16，最高Recall约0.878。完整目的、控制变量、结果解释和后续建议见[INTERPRETATION.md](INTERPRETATION.md)。',
        '', '## 1. 构建和空间','',
        '| 方法 | 准备时间均值±标准差（秒） | 编码（秒） | 当前索引存储（MiB） | 构建活跃峰值（GiB） |',
        '|---|---:|---:|---:|---:|']
    for m,v in summary.items():lines.append(f"| {LABEL[m]} | {v['build_mean_s']:.3f} ± {v['build_std_s']:.3f} | {v['encoding_mean_s']:.3f} | {v['storage_bytes']/2**20:.2f} | {v['build_peak_active_bytes']/2**30:.3f} |")
    lines+=['','准备总时间为实测共同阶段＋各方法独有阶段之和，阶段末同步；相同分区/码本在同一重复内计时一次再复用。FP16只包含粗分区和布局；PQ/AVQ还包含残差准备、码本训练、编码。完整细则见[PROTOCOL.md](../../../../baseline/emeans_avq/PROTOCOL.md)。',
        '索引存储按实际持有张量去重清点；FP16及预解码控制仍保留0.488MiB未参与扫描的FP16中心元数据，因此这里不是压缩后的理论最小字节数。峰值包括构建输入/校验临时量，Torch活跃峰值与预留量分别记录。',
        '','## 2. 相同召回率要求下的最快实测点','',
        '| batch | Recall下限 | 方法 | top_c | 实测Recall | QPS |','|---:|---:|---|---:|---:|---:|']
    for row in selected:
        v=row['measured'];prefix=f"| {row['batch']} | {row['target']:.2f} | {LABEL[row['method']]} |"
        lines.append(prefix+(f" {v['top_c']} | {v['recall']:.5f} | {v['qps']:,.0f} |" if v else ' — | 未达到 | — |'))
    lines+=['','## 3. 同候选集合的质量与解码代价','',
        '| batch | top_c | FP16 Recall | PQ Recall | AVQ Recall | AVQ/PQ QPS | 预解码/片上解码 QPS |',
        '|---:|---:|---:|---:|---:|---:|---:|']
    for batch in (1000,10000):
        for topc in (20,40,80,1024):
            sub={r['method']:r for r in rows if r['batch']==batch and r['top_c']==topc}
            if len(sub)!=4:continue
            lines.append(f"| {batch} | {topc} | {sub['fp16']['recall']:.5f} | {sub['pq']['recall']:.5f} | {sub['avq']['recall']:.5f} | {sub['avq']['qps']/sub['pq']['qps']:.3f} | {sub['avq_predecoded']['qps']/sub['avq']['qps']:.3f} |")
    lines+=['','AVQ片上解码与预解码在全部50个配置上的ID和分数完全一致。预解码保存完整FP16向量，失去压缩存储收益；其速度用于定位解码开销。FP16与压缩路线均使用FP16矩阵操作数、FP32累加。',
        '', '质量审计：固定10K样本上比较各向异性目标、平行误差、重构MSE，见SUMMARY.json；与最终Recall分开解释。',
        '', '## 4. 文件与边界','',
        '- `build_0/1/2.json`：新构建逐阶段时间、活跃/预留内存、分区指纹和E-means实际配置。',
        '- `query.json`：200个点的全部计时、Recall、共同候选覆盖率和扫描量。`ALL_POINTS.csv`为扁平表。',
        '- `QPS_RECALL.png`：三条完整主曲线（包含低于0.85的实测点）；`QPS_RECALL_TARGET_RANGE.png`：0.85以上局部图。`DECODE_COST.png`：同一AVQ重构的解码代价；`QUALITY_VS_BUDGET.png`：相同簇数下的质量；`BUILD_STORAGE.png`：构建/存储。',
        '- GPU资源采样和原始日志留在本目录；源码指纹见SOURCE_LOCK.json，正式运行源码和完整分区/码本/编码在.cache/emeans_avq/20261204_sift_v1/。正式后维护记录见POSTRUN_MAINTENANCE.json。',
        '- CPU_CORRECTNESS.json/GPU_CORRECTNESS.json核验编码与小规模查询；FULL_INDEX_ORACLE.json额外检查百万索引上3条真实query的候选内打分，三种表示的top10集合均与独立计算一致，最大分数差1.73e-6。',
        '- 原ScaNN+FP16/RaBitQ：`V100/rabitq_comparison/20261124_query_fp16_ablation_v1/`，仅作背景参考，分区与查询backend不同。',
        '- 当前仅验证SIFT、固定预算、无精排。T2I/LAION未运行，本轮不自动推广为其他数据集或官方ScaNN的性能。','']
    (RUN/'REPORT.md').write_text('\n'.join(lines))
    dump(RUN/'FINAL_AUDIT.json',dict(status='passed',builds=3,query_points=len(rows),per_method_per_batch=25,
        avq_predecode_all_equal=True,input_hashes_checked=True,
        full_index_oracle_passed=True,
        result_hashes={str(p):digest(p) for p in [*[RUN/f'build_{i}.json' for i in range(3)],RUN/'query.json']}))


if __name__=='__main__':main()
