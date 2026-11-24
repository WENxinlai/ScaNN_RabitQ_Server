"""Recompute tables and figures from saved observations; no inferred curve points."""
import csv
import json
import statistics as st
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from baseline.rabitq_comparison.common import dump,digest
from .compile import RUN
METHODS=['fp16','tcr','cuvs_slow','cuvs_fast']  # CPU-only reporting: never import CUDA runners.

LABELS={'fp16':'ScaNN+FP16 (no quantization)','tcr':'ScaNN+TCR-RaBitQ',
        'cuvs_slow':'ScaNN+cuVS-RaBitQ (per-vector t)','cuvs_fast':'ScaNN+cuVS-RaBitQ (shared t)'}
COLORS={'fp16':'#e69f00','tcr':'#0072b2','cuvs_slow':'#009e73','cuvs_fast':'#cc79a7'}
MARKERS=dict(zip(METHODS,['o','s','^','D']))

def main():
    datasets={ds:json.loads((RUN/f'{ds}.json').read_text()) for ds in ('SIFT','T2I')}
    assert all(x['status']=='complete' and len(x['full'])==200 and len(x['diagnostics'])==6 and len(x['preparations'])==3 for x in datasets.values())
    rows=[];targets=[];prep=[]
    for ds,x in datasets.items():
        for p in x['preparations']:
            assert all(a['status']=='passed' for a in p['audits'].values())
        for row in x['full']:
            assert row['invalid_ids']==row['duplicate_ids']==0
            assert abs(row['mean_s']-st.mean(row['groups_s']))<1e-12
            assert abs(row['qps']-row['batch']/row['mean_s'])<1e-6
            if row['method']!='fp16':assert row['production_equal']
            rows.append(dict(dataset=ds,**{k:row[k] for k in ('method','batch','top_c','recall','mean_s','qps')}))
        for batch in (1000,10000):
            for target in (.9,.95,.98):
                for m in METHODS:
                    valid=[r for r in x['full'] if r['method']==m and r['batch']==batch and r['recall']>=target]
                    best=max(valid,key=lambda r:r['qps']) if valid else None
                    targets.append(dict(dataset=ds,batch=batch,target=target,method=m,
                           best=None if best is None else {k:best[k] for k in ('top_c','recall','qps','mean_s')}))
        for m in METHODS:
            values=[p['methods'][m]['ready_s'] for p in x['preparations']]
            prep.append(dict(dataset=ds,method=m,ready_s=values,mean_s=st.mean(values),sd_s=st.stdev(values),median_s=st.median(values)))
    with (RUN/'RESULTS.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    dump(RUN/'SUMMARY.json',dict(targets=targets,preparation=prep,raw_points=len(rows)))
    fig,axes=plt.subplots(2,2,figsize=(13,8.5))
    for ri,ds in enumerate(datasets):
        for ci,batch in enumerate((1000,10000)):
            ax=axes[ri,ci]
            for m in METHODS:
                pts=sorted([r for r in datasets[ds]['full'] if r['method']==m and r['batch']==batch],key=lambda r:r['recall'])
                ax.plot([p['recall'] for p in pts],[p['qps'] for p in pts],color=COLORS[m],marker=MARKERS[m],
                        markersize=4,markerfacecolor='white',linewidth=1.4,label=LABELS[m])
            ax.set(xlim=(.85,1),yscale='log',xlabel='recall@10',ylabel='QPS',title=f'{ds} 1M, batch={batch}')
            ax.set_xticks([.85,.90,.95,1]);ax.grid(True,which='major',alpha=.25);ax.grid(True,which='minor',alpha=.08)
    handles,labels=axes[0,0].get_legend_handles_labels();fig.legend(handles,labels,loc='upper center',ncol=2,frameon=False)
    fig.subplots_adjust(top=.88,hspace=.32,wspace=.25);fig.savefig(RUN/'QPS_RECALL_ENCODER_TRANSFER.png',dpi=180);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(13,4.8))
    for ax,ds in zip(axes,datasets):
        points=[p for p in prep if p['dataset']==ds]
        bars=ax.bar(np.arange(4),[p['mean_s'] for p in points],yerr=[p['sd_s'] for p in points],color=[COLORS[m] for m in METHODS],capsize=3)
        ax.bar_label(bars,fmt='%.3f s',padding=5)
        ax.set_xticks(np.arange(4),['FP16','TCR\nfused CUDA','cuVS\nper-vector t','cuVS\nshared t'])
        ax.set(title=f'{ds} 1M',ylabel='Preparation time (s)');ax.set_ylim(0,max(p['mean_s']+p['sd_s'] for p in points)*1.25)
    fig.suptitle('Representation + adapter + ordering + static context (3 fresh preparations)');fig.tight_layout();fig.savefig(RUN/'PREPARATION.png',dpi=180);plt.close(fig)
    lines=['# 编码器接入当前查询kernel：结果', '',
      '四组都固定我们的2000簇分区。cuVS两组仅使用原生量化，解包、因子转换后接我们的内积评分kernel。全部使用首次准备的索引，公共t的后两次输出未用于择优查询。', '',
      '## Recall≥0.95最快实测点', '', '| 数据集 | batch | 方法 | top_c | 实际Recall | QPS |', '|---|---:|---|---:|---:|---:|']
    for t in targets:
        if t['target']==.95:
            b=t['best'];lines.append(f"| {t['dataset']} | {t['batch']} | {LABELS[t['method']]} | {b['top_c'] if b else '未达标'} | {format(b['recall'],'.5f') if b else '—'} | {format(b['qps'],',.0f') if b else '—'} |")
    lines+=['','## 准备成本（均值±样本标准差）','','| 数据集 | 方法 | 秒 |','|---|---|---:|']
    for p in prep:lines.append(f"| {p['dataset']} | {LABELS[p['method']]} | {p['mean_s']:.6f} ± {p['sd_s']:.6f} |")
    lines+=['','## 计时与解释','',
      '- 查询为GPU常驻FP32输入至GPU top10，包含转换/旋转、选簇、动态工作区、任务组织、扫描和合并；不含IO/共同归一化/传输/GT/JIT/构建。2次预热＋3×3平均，反序复核的全部组保留，不删除长尾点。',
      '- 准备包含原生旋转和编码、GPU解包、因子转换、重排及静态context；共享排序/context费用对每方法各计一次。均不含聚类。',
      '- 相同候选诊断在各JSON的diagnostics中；正式曲线各自原生路由，成员差异另存routing_vs_tcr。所有25档原始点均保存，图仅裁剪显示范围，无外推。',
      '- cuVS两组保留各自旋转/候选搜索策略，结果不能只归因于tensor化或t搜索。这里没有使用cuVS的LUT16筛选；内积参数适配也不能等同原生cuVS的L2搜索。',
      '- 常驻字节见JSON storage，为各方法独立所需张量大小；四表示同进程共存的显存占用不能充当单方法峰值。',
      '- 小规模正确性及全规模逐预算production_equal、因子审计、原始数据/GT哈希核验保存；随机样本对误差仅为辅助指标。']
    (RUN/'REPORT.md').write_text('\n'.join(lines)+'\n')
    dump(RUN/'RESULT_AUDIT.json',dict(status='passed',raw_points=len(rows),data_sha256={ds:digest(RUN/f'{ds}.json') for ds in datasets},
        figures={p.name:digest(p) for p in RUN.glob('*.png')},all_measurements_recomputed=True))
if __name__=='__main__':main()
