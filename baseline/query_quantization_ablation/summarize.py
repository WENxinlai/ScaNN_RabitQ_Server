"""Summarize actual points only. No interpolation or quality-based point fabrication."""
import csv
import json
import statistics as st
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from baseline.rabitq_comparison.common import dump,digest
from .suite import RUN,sources


def main():
    datasets={d:json.loads((RUN/(d+'.json')).read_text()) for d in ('SIFT','T2I')}
    assert all(r['status']=='complete' and len(r['full'])==100 for r in datasets.values())
    fig,axes=plt.subplots(2,2,figsize=(12,8),layout='constrained')
    palette={'fp16':('#D55E00','s','ScaNN + FP16'),'quantized':('#0072B2','o','Ours')}
    equal=[];scans=[];allpoints=[];space=[]
    report=['# FP16 与 8-bit RaBitQ 查询消融结果','',
        '固定相同2000簇缓存，1M base、独立query、cosine GT、k10；双方均使用优化cluster-centric CUDA路径。',
        '完整QPS包含GPU内转换、预处理、选簇、动态任务准备、扫描与最终top10。两次预热、3×3平均，异常或量化较慢时反序复核，全部组保留。',
        '本轮从raw query一次连续计时；不与历史“预处理均值＋pipeline均值”直接当作性能回归。',
        '','## 相同召回要求下的最快实测配置','',
        '| 数据集 | batch | Recall要求 | FP16 Recall / top_c / QPS | Ours Recall / top_c / QPS | Ours/FP16 QPS |',
        '|---|---:|---:|---|---|---:|']
    for i,(ds,r) in enumerate(datasets.items()):
        for j,batch in enumerate((1000,10000)):
            rows=[x for x in r['full'] if x['batch']==batch];allpoints.extend(dict(dataset=ds,**x) for x in rows)
            ax=axes[i,j]
            for method,(color,marker,label) in palette.items():
                points=sorted([x for x in rows if x['method']==method],key=lambda x:x['recall'])
                ax.plot([x['recall'] for x in points],[x['qps'] for x in points],color=color,marker=marker,
                        markerfacecolor='white',markersize=4,linewidth=1.4,label=label)
                components=r['storage'][str(batch)][method]
                space.append(dict(dataset=ds,batch=batch,method=method,total_bytes=sum(components.values()),components=components))
            ax.set(xlim=(.85,1),yscale='log',xlabel='recall@10',ylabel='QPS',title=f'{ds} 1M, batch={batch}')
            ax.grid(True,which='both',alpha=.18);ax.legend()
            for target in (.90,.95,.98):
                selected={m:max((x for x in rows if x['method']==m and x['recall']>=target),key=lambda x:x['qps'],default=None) for m in palette}
                ratio=selected['quantized']['qps']/selected['fp16']['qps'] if all(selected.values()) else None
                equal.append(dict(dataset=ds,batch=batch,target=target,selected=selected,speedup=ratio))
                fmt=lambda x:f"{x['recall']:.5f} / {x['top_c']} / {x['qps']:,.0f}" if x else '未达到'
                report.append(f"| {ds} | {batch} | {target} | {fmt(selected['fp16'])} | {fmt(selected['quantized'])} | {f'{ratio:.3f}×' if ratio else '—'} |")
            for diag in (d for d in r['diagnostics'] if d['batch']==batch):
                scans.append(dict(dataset=ds,batch=batch,top_c=diag['top_c'],
                    fp16_ms=diag['scan']['fp16']['mean_s']*1000,quantized_ms=diag['scan']['quantized']['mean_s']*1000,
                    speedup=diag['scan']['fp16']['mean_s']/diag['scan']['quantized']['mean_s'],
                    vectors_per_query=diag['scanned_vectors_per_query_mean']))
    fig.savefig(RUN/'QPS_RECALL_FP16_VS_RABITQ.png',dpi=180);plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(12,8),layout='constrained')
    for i,(ds,r) in enumerate(datasets.items()):
        for j,batch in enumerate((1000,10000)):
            c=48 if ds=='T2I' else (40 if batch==1000 else 32)
            diag=next(x for x in r['diagnostics'] if x['batch']==batch and x['top_c']==c)
            heights=np.array([np.mean(diag['stages'][m]['groups_s'],axis=0)*1000 for m in palette])
            ax=axes[i,j];bottom=np.zeros(2)
            for k,name in enumerate(diag['stages']['fp16']['names']):
                ax.bar(['FP16','Ours'],heights[:,k],bottom=bottom,label=name);bottom+=heights[:,k]
            ax.set(title=f'{ds}, batch={batch}, top_c={c}',ylabel='CUDA event interval (ms)')
            ax.grid(axis='y',alpha=.2)
    handles,labels=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='outside upper center',ncol=4,fontsize=8)
    fig.savefig(RUN/'STAGE_DIAGNOSTICS.png',dpi=180);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(11,4),layout='constrained')
    labels=[f"{s['dataset']}\nb{s['batch']}\nc{s['top_c']}" for s in scans]
    axes[0].bar(np.arange(len(scans)),[s['speedup'] for s in scans],color='#0072B2')
    axes[0].axhline(1,color='black',linestyle='--');axes[0].set_xticks(np.arange(len(scans)),labels,fontsize=7)
    axes[0].set(ylabel='FP16 / Ours scan time',title='Identical candidates; >1 favors Ours')
    for k,method in enumerate(palette):
        values=[next(s['total_bytes'] for s in space if s['dataset']==d and s['batch']==1000 and s['method']==method)/2**20 for d in datasets]
        axes[1].bar(np.arange(2)+(k-.5)*.35,values,width=.35,color=palette[method][0],label=palette[method][2])
    axes[1].set_xticks(range(2),list(datasets));axes[1].set(ylabel='MiB (actual index data)',title='Resident index storage');axes[1].legend()
    fig.savefig(RUN/'SCAN_AND_STORAGE.png',dpi=180);plt.close(fig)
    report+=['','## 同候选扫描诊断','','| 数据集 | batch | top_c | FP16扫描ms | 量化扫描ms | FP16/量化耗时 | 每query扫描向量 |','|---|---:|---:|---:|---:|---:|---:|']
    for s in scans:report.append(f"| {s['dataset']} | {s['batch']} | {s['top_c']} | {s['fp16_ms']:.3f} | {s['quantized_ms']:.3f} | {s['speedup']:.3f}× | {s['vectors_per_query']:.0f} |")
    report+=['','扫描wrapper包含输出分配、初始化与tile展开。固定量化路由的同一候选集合；主QPS仍使用各自完整原生路由。CUDA event及clock64插桩独立于正式时间，block周期总和不能当墙钟阶段比例。',
             '','## 查询就绪索引实际数据字节','','| 数据集 | batch | FP16 MiB | Ours MiB | Ours/FP16 |','|---|---:|---:|---:|---:|']
    for ds in datasets:
        for batch in (1000,10000):
            s={r['method']:r['total_bytes'] for r in space if r['dataset']==ds and r['batch']==batch}
            report.append(f"| {ds} | {batch} | {s['fp16']/2**20:.2f} | {s['quantized']/2**20:.2f} | {s['quantized']/s['fp16']:.3f} |")
    report+=['','FP16与量化均按当前kernel补齐维度：SIFT128、T2I256（自然维度200）。因此T2I原始FP16每向量400B，本对照物理FP16为512B，量化码256B另加4B因子。表含当前运行必须保留的ID、分配、中心及已启用静态context；不含query/临时空间、分配池及CUDA上下文。',
        '两个表示在同一进程同时保留。查询临时峰值记录为调用前后的PyTorch allocated增量；进程reserved包含两条路径与准备历史，不能当单方法查询峰值。',
        '','## 正确性、计时限制与下一步','',
        '小规模FP16对FP16输入的FP32点积参考通过，允许同分；量化重放与原生产路径逐档ID/分数一致。所有正式点均无非法/重复ID，GT与输入内容SHA一致。FP16/量化的原生选簇舍入差异逐档记录在routing_difference。',
        '本实验同时改变候选表示、查询旋转与评分校正，能回答当前完整方案是否受益；不能将所有差距仅归因于内存带宽。实际DRAM流量没有在本轮测量。内存逻辑读取量与Tensor Core计算量、FP16预取寄存器需求均应共同考虑。',
        '完整25档原始点、所有初测/复测组、GT与索引SHA、阶段event/周期、准备成本保存在SIFT.json/T2I.json。报告不要求量化胜出，未达到的召回不外推。']
    (RUN/'REPORT.md').write_text('\n'.join(report)+'\n')
    dump(RUN/'SUMMARY.json',dict(equal_recall=equal,fixed_candidates=scans,storage=space))
    with (RUN/'POINTS.csv').open('w',newline='') as f:
        fields=['dataset','batch','method','top_c','recall','qps','mean_s'];w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader();w.writerows(allpoints)
    # Independent recomputation of every plotted mean and source integrity.
    assert sources()==json.loads((RUN/'LOCK.json').read_text())['sources']
    for row in allpoints:
        assert abs(st.mean(row['groups_s'])-row['mean_s'])<1e-12
        assert abs(row['batch']/row['mean_s']-row['qps'])<1e-6
        assert row['production_quantized_equal'] and row['invalid_ids']==row['duplicate_ids']==0
    for ds in datasets:
        e=json.loads((RUN/(ds+'_EXECUTION.json')).read_text());assert e['exit_code']==0 and not e['contamination']
    dump(RUN/'FINAL_AUDIT.json',dict(status='passed',points=len(allpoints),input_files={str(RUN/(d+'.json')):digest(RUN/(d+'.json')) for d in datasets},png_sha256=digest(RUN/'QPS_RECALL_FP16_VS_RABITQ.png')))


if __name__=='__main__':main()
