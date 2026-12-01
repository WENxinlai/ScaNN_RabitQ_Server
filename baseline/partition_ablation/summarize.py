"""Summarize measured raw points; never interpolate missing recall coverage."""
import csv
import json
import statistics as st
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .common import RUN,dump


def main():
    methods=['ordinary','spherical','anisotropic','balanced']
    labels=['KMeans (controlled)','Spherical KMeans (controlled)','Ours','cuVS balanced/hierarchical']
    builds=[];queries={}
    for m in methods:
        bs=[json.loads((RUN/f'{m}_build_{r}.json').read_text()) for r in range(3)]
        assert all(b['status']=='complete' for b in bs)
        times=[b['partition_s'] for b in bs]
        builds.append(dict(method=m,mean_s=st.mean(times),sd_s=st.stdev(times),median_s=st.median(times),
            counts_cv=bs[0]['cluster_summary']['cv'],counts_max=bs[0]['cluster_summary']['max'],
            distinct_partition_hashes=len({b['labels_sha256'] for b in bs})))
        queries[m]=json.loads((RUN/f'{m}_query.json').read_text());assert queries[m]['status']=='complete'
    with (RUN/'PARTITION_TIME.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(builds[0]));w.writeheader();w.writerows(builds)
    allrows=[dict(method=m,**v) for m in methods for v in queries[m]['full']]
    dump(RUN/'ALL_QUERY_POINTS.json',allrows)
    for metric,ylabel,filename in [('qps','QPS','QPS_RECALL.png'),('scanned_mean','Mean scanned vectors per query','COVERAGE_SCAN.png')]:
        fig,axes=plt.subplots(1,2,figsize=(12,4.5))
        for ax,batch in zip(axes,(1000,10000)):
            for m,label in zip(methods,labels):
                rows=sorted([r for r in queries[m]['full'] if r['batch']==batch and r['route']=='ip'],key=lambda r:r['top_c'])
                x='recall' if metric=='qps' else 'candidate_coverage'
                ax.plot([r[x] for r in rows],[r[metric] for r in rows],marker='o',ms=3,label=label)
            ax.set(title=f'T2I 1M, batch={batch}',xlabel='recall@10' if metric=='qps' else 'Candidate coverage@10',ylabel=ylabel)
            if metric=='qps':ax.set_yscale('log');ax.set_xlim(.85,1)
            ax.grid(alpha=.25);ax.legend(fontsize=8)
        fig.tight_layout();fig.savefig(RUN/filename,dpi=180);plt.close(fig)
    lines=['# T2I 分区消融首轮结果','',
        '四种分区均接同一 FP16 无量化查询内核；主图统一内积选簇。普通/球面为受控实现，balanced 为 cuVS 原生分层实现。',
        '分区耗时包含最终重新分配和倒排组织，不包含量化；三个 fresh build 同一初始条件，查询使用第0次索引。',
        '', '| 方法 | 分区均值(s) | SD(s) | 簇大小CV | 最大簇 |', '|---|---:|---:|---:|---:|']
    for b in builds:lines.append(f"| {b['method']} | {b['mean_s']:.4f} | {b['sd_s']:.4f} | {b['counts_cv']:.4f} | {b['counts_max']} |")
    lines+=['','## 达到召回门槛的最快实测点','',
        '| batch | route | Recall目标 | 方法 | 实测Recall | QPS | top_c | 扫描向量/查询 |',
        '|---|---|---:|---|---:|---:|---:|---:|']
    for batch in (1000,10000):
        for route in ('ip','l2'):
            for target in (.9,.95,.98):
                for m in methods:
                    rows=[r for r in queries[m]['full'] if r['batch']==batch and r['route']==route]
                    if not rows:continue
                    rows=[r for r in rows if r['recall']>=target]
                    if not rows:lines.append(f'| {batch} | {route} | {target} | {m} | 未达标 | — | — | — |');continue
                    r=max(rows,key=lambda r:r['qps'])
                    lines.append(f"| {batch} | {route} | {target} | {m} | {r['recall']:.5f} | {r['qps']:.0f} | {r['top_c']} | {r['scanned_mean']:.0f} |")
    lines+=['','## 解释边界','',
        '比较候选覆盖率与扫描量检验分区质量；QPS同时受簇大小分布和FP16内核影响。',
        '当前计时衡量这些实际实现；不能把受控PyTorch均值更新时间视作cuVS/Faiss最快时间。',
        'balanced初始化与三种受控方法不同；三次构建用于速度波动观察，非三个独立随机种子。',
        '同Recall门槛为各方法达标的最快实测点，实际Recall可能不同。全部点和L2选簇对照保存在原始JSON。',
        'ANNS Recall不直接等于阈值去重召回；阈值去重质量及多随机初始化仍待单独实验。']
    (RUN/'REPORT.md').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':main()
