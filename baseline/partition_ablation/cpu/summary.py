import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .run import RUN,CACHE,METHODS
from baseline.partition_ablation.common import dump

def main():
    records={m:json.loads((RUN/f'{m}.json').read_text()) for m in METHODS}
    assert all(r['status']=='complete' for r in records.values())
    labels=['ScaNN CPU: ordinary','ScaNN CPU: spherical','ScaNN CPU: AVQ']
    for key,name,xlabel in [('top_c','COVERAGE_CLUSTERS','Searched clusters'),('scanned_mean','COVERAGE_SCAN','Mean scanned vectors per query')]:
        fig,axs=plt.subplots(1,2,figsize=(12,4.5))
        for ax,b in zip(axs,[1000,10000]):
            for m,label in zip(METHODS,labels):
                rs=[r for r in records[m]['rows'] if r['batch']==b]
                ax.plot([r[key] for r in rs],[r['candidate_coverage'] for r in rs],'-o',ms=3,label=label)
            ax.set(xlabel=xlabel,ylabel='Candidate coverage@10',title=f'T2I 1M, queries={b}');ax.legend();ax.grid(alpha=.25)
        fig.tight_layout();fig.savefig(RUN/f'{name}.png',dpi=180);plt.close(fig)
    lines=['# 官方 ScaNN CPU 分区质量首轮','',
        '固定T2I1M/K2000/seed100；原生初始化，单次训练；FP32候选评分，无量化。普通/球面/官方AVQ；balanced在安装版中不支持，未产生正式结果。',
        '准备时间包括官方分区训练、分配与FP32搜索器构造；不代表纯聚类时间。不测CPU QPS。',
        '', '| 方法 | 准备时间(s) | 最大簇 |','|---|---:|---:|']
    for m,v in records.items():lines.append(f"| {m} | {v['build']['preparation_s']:.3f} | {v['build']['cluster_max']} |")
    lines+=['','| 方法 | query数 | top_c | 候选覆盖率 | Recall@10 | 平均扫描数 |','|---|---:|---:|---:|---:|---:|']
    for m,v in records.items():
        for r in v['rows']:
            lines.append(f"| {m} | {r['batch']} | {r['top_c']} | {r['candidate_coverage']:.6f} | {r['recall']:.6f} | {r['scanned_mean']:.1f} |")
    a=np.load(CACHE/'ordinary/partition.npz');b=np.load(CACHE/'avq/partition.npz')
    diff=float(np.mean(a['labels']!=b['labels']))
    lines+=['',f'普通/AVQ最终标签ID差异率：{diff:.6f}。最终标签相同支持共用分区观察，但不能单凭此证明初始化完全一致。',
        '官方AVQ流程与本项目交替各向异性训练分列解释。CPU FP32路由与GPU首轮FP16路由存在精度差异，不作逐点严格等价断言。']
    (RUN/'REPORT.md').write_text('\n'.join(lines)+'\n')
    dump(RUN/'ALL_POINTS.json',[dict(method=m,**r) for m,v in records.items() for r in v['rows']])
if __name__=='__main__':main()
