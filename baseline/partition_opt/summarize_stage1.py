"""Audit and summarize completed solver experiments, preserving all trials."""
import csv
import json
from collections import defaultdict
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .bench_solvers import OUT,dump


def csv_write(path,rows):
    if not rows:return
    with open(path,'w') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in rows for k in row)),lineterminator='\n')
        w.writeheader();w.writerows(rows)


def main():
    allrows=[];raw=[];groups=defaultdict(list);hashes=defaultdict(set)
    for path in sorted(OUT.glob('A[25]/*/*/RESULT.json')):
        z=json.loads(path.read_text());group,case,method=z['group'],z['case'],z['method']
        if z['status'] not in ('complete','oom'):continue
        hashes[(group,case)].add(tuple(z['manifest'][k] for k in ('input_sha256','labels_sha256','initial_centers_sha256')))
        row=dict(group=group,case=case,method=method,status=z['status'],N=z['n'],K=z['k'],D=z['d'],source=str(path.relative_to(OUT)))
        for trial in z['trials']:raw.append(dict(group=group,case=case,method=method,**trial))
        if z['status']=='complete':
            assert len(z['trials'])==3 and z['quality']['empty_cluster_preserved']
            row.update(update_ms=z['mean_update_s']*1000,std_ms=z['std_update_s']*1000,
                active_peak_MiB=max(t['active_peak_bytes'] for t in z['trials'])/2**20,
                incremental_peak_MiB=max(t['incremental_peak_bytes'] for t in z['trials'])/2**20,**z['quality'])
        allrows.append(row);groups[(group,case)].append(row)
    assert all(len(h)==1 for h in hashes.values()), 'Input fingerprints differ across methods'
    for key,rows in groups.items():
        reference=next((r for r in rows if r['method']=='chol_grouped' and r['status']=='complete'),None)
        cache=next((r for r in rows if r['method']=='chol_cached' and r['status']=='complete'),None)
        if reference:
            for r in rows:
                if r['status']!='complete':continue
                r['speedup_vs_grouped']=reference['update_ms']/r['update_ms']
                r['loss_increase_relative']=(r['anisotropic_loss']-reference['anisotropic_loss'])/abs(reference['anisotropic_loss'])
                r['memory_saved_vs_grouped_GiB']=(reference['incremental_peak_MiB']-r['incremental_peak_MiB'])/1024
                if cache:
                    r['speedup_vs_cached']=cache['update_ms']/r['update_ms']
                    r['memory_saved_vs_cached_GiB']=(cache['incremental_peak_MiB']-r['incremental_peak_MiB'])/1024
    csv_write(OUT/'SOLVER_SUMMARY.csv',allrows);csv_write(OUT/'ALL_TRIALS.csv',raw)
    colors={'chol_grouped':'#555555','chol_cached':'#999999','cg1':'#56B4E9','cg2':'#009E73','cg3':'#0072B2','cg5':'#CC79A7','rank1':'#D55E00'}
    fig,axs=plt.subplots(2,3,figsize=(16,8))
    for col,ds in enumerate(['SIFT','LAION','GIST']):
        rows=sorted([r for r in groups.get(('A2',ds),[]) if r['status']=='complete'],key=lambda r:list(colors).index(r['method']))
        for ax,metric,label in [(axs[0,col],'update_ms','Update time (ms)'),(axs[1,col],'incremental_peak_MiB','Additional peak (MiB)')]:
            ax.bar(range(len(rows)),[r[metric] for r in rows],color=[colors[r['method']] for r in rows])
            ax.set_xticks(range(len(rows)),[r['method'] for r in rows],rotation=35,ha='right');ax.set_ylabel(label);ax.set_title(ds);ax.grid(axis='y',alpha=.2)
    fig.tight_layout();fig.savefig(OUT/'A2_SOLVERS.png',dpi=160);plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(12,4))
    for method in ['chol_grouped','chol_cached','cg3']:
        rr=sorted([r for r in allrows if r['group']=='A5' and r['method']==method and r['status']=='complete'],key=lambda r:r['D'])
        for ax,metric,label in [(axs[0],'update_ms','Update time (ms)'),(axs[1],'incremental_peak_MiB','Additional peak (MiB)')]:
            ax.plot([r['D'] for r in rr],[r[metric] for r in rr],'-o',label=method,color=colors[method]);ax.set_xlabel('Dimension D');ax.set_ylabel(label);ax.grid(alpha=.25);ax.legend()
    fig.tight_layout();fig.savefig(OUT/'A5_SCALING.png',dpi=160);plt.close(fig)
    lines=['# A2/A5：分区中心求解器验证','',
      '统一方程、固定分配、单卡V100；预热1次，正式3次，包含权重、分组、统计、工作区和同步。',
      '更新耗时不等于完整分区时间。显存为PyTorch活跃分配，不含内存池预留或外部CUDA库未跟踪分配。',
      'CG中心误差与损失均相对分组Cholesky；负的极小损失差可由浮点误差产生。',
      'LAION采用990448 image base；A2只更新中心，不使用query。GIST/LAION缓存是普通KMeans分区，SIFT是各向异性缓存。','']
    for key in sorted(groups):
        lines += [f'## {key[0]} / {key[1]}','',
          '|方法|更新 ms（三次均值）|标准差 ms|增量峰值 MiB|活跃峰值 MiB|中心相对误差|原各向异性损失|方程相对残差|',
          '|---|---:|---:|---:|---:|---:|---:|---:|']
        for r in sorted(groups[key],key=lambda r:list(colors).index(r['method'])):
            if r['status']=='oom':lines.append(f"|{r['method']}|OOM|—|—|—|—|—|—|");continue
            lines.append(f"|{r['method']}|{r['update_ms']:.3f}|{r['std_ms']:.3f}|{r['incremental_peak_MiB']:.2f}|{r['active_peak_MiB']:.2f}|{r['rel_center_err']:.3e}|{r['anisotropic_loss']:.6f}|{r['relative_system_residual']:.3e}|")
        lines+=['']
    lines += ['## 验收边界与下一步','',
      '- A2/A5验证求解速度、显存、中心误差；尚未验证三数据集的完整分区Recall或建库时间门槛。',
      '- 按组Cholesky不常驻K×D×D；显存减少目标要分别对照按组版与全簇缓存版。',
      '- CG持久状态为O(N+KD)，另有固定行分块×D的临时张量；普通PyTorch gather/index_add仍会产生访存及原子归约开销。',
      '- A5输入为固定200K/2000簇的合成分布，扩展结论需要结合真实A2结果。',
      '- 完整分区、frac/warm/refine与基线对照在下一阶段开展；质量门槛采用原文档第3.2节。','',
      '原始结果：`A2/<dataset>/<method>/RESULT.json`、`A5/<D>/<method>/RESULT.json`。',
      '汇总：`SOLVER_SUMMARY.csv`、`ALL_TRIALS.csv`；执行口径：`baseline/partition_opt/PROTOCOL.md`。']
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n')
    dump(OUT/'AUDIT.json',dict(input_fingerprints_match=True,completed_or_oom=len(allrows),expected=36,
         raw_trials=len(raw),all_complete=len(allrows)==36 and all(r['status']=='complete' for r in allrows)))


if __name__=='__main__':main()
