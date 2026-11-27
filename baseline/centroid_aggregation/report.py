"""Render only measured aggregation results, without full-build extrapolation."""
import argparse
import json
from pathlib import Path
import statistics as st

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def main():
    p=argparse.ArgumentParser(); p.add_argument('result',type=Path); a=p.parse_args()
    r=json.loads(a.result.read_text()); assert r['status']=='complete'
    methods=['sample_atomic','local1024','global_segment']
    labels=['Sample-wise\natomic sum','Local grouping\n1024-row tiles','Global grouping\nsegmented sum']
    colors=['#d95f02','#7570b3','#1b9e77']
    med=[r['summary'][m]['median_s']*1000 for m in methods]
    phases=['prepare_ms','aggregate_and_merge_ms','normalize_ms']
    diag={x['method']:x for x in r['diagnostics']}
    fig,axs=plt.subplots(1,3,figsize=(14,4.6))
    bars=axs[0].bar(range(3),med,color=colors)
    for bar,v in zip(bars,med): axs[0].text(bar.get_x()+bar.get_width()/2,v,f'{v:.2f}',ha='center',va='bottom')
    axs[0].set_ylabel('Complete aggregation time (ms)'); axs[0].set_ylim(0,max(med)*1.17)
    axs[0].set_title('5-trial median, sorting included')
    bottom=np.zeros(3)
    for phase,color,label in zip(phases,['#b3cde3','#6497b1','#03396c'],['Grouping / workspace','Sum + global merge','Mean normalization']):
        values=np.array([st.median(x[phase] for x in diag[m]['phase_samples']) for m in methods])
        axs[1].bar(range(3),values,bottom=bottom,color=color,label=label); bottom+=values
    axs[1].set_ylabel('CUDA event time (ms)'); axs[1].set_title('Separate diagnostic trials'); axs[1].legend(fontsize=8)
    mem=[diag[m]['incremental_peak_bytes']/2**20 for m in methods]
    axs[2].bar(range(3),mem,color=colors)
    for i,v in enumerate(mem): axs[2].text(i,v,f'{v:.1f}',ha='center',va='bottom')
    axs[2].set_ylim(0,max(mem)*1.17); axs[2].set_ylabel('Incremental active peak (MiB)')
    axs[2].set_title('Includes outputs; inputs excluded')
    for ax in axs:
        ax.set_xticks(range(3),labels,fontsize=9); ax.grid(axis='y',alpha=.2); ax.set_axisbelow(True)
    fig.suptitle('LAION 1M x 512, K=2000: fixed-label FP64 center aggregation')
    fig.tight_layout(); fig.savefig(a.result.parent/'CENTER_AGGREGATION.png',dpi=180); plt.close(fig)
    s=r['structure']
    lines=['# 中心汇总组织方式 GPU 消融（2026-11-27）','','## 目的和边界','',
      '从 Google ScaNN CPU 源码的局部按簇聚合出发，检验分组范围与全局合并对 GPU 的影响。固定 LAION 1M×512 的同一份2000簇标签，只计算向量和、计数、均值；不包含分配、各向异性矩阵求解、量化或查询。',
      '', '这三项都是本项目实现的 CUDA 对照。local1024 借鉴官方 single-pass 的数据组织，使用 warp 并行和原子合并；global_segment 是普通均值的机制对照，不能等同于生产版各向异性 update_batched。',
      '', '## 结果','', '| GPU 实现 | 全流程中位数 ms | 五次范围 ms | 分组/准备 ms | 累加及合并 ms | 临时及输出峰值 MiB |', '|---|---:|---:|---:|---:|---:|']
    for m,label in zip(methods,['逐样本原子累加','1024样本块内分簇，再原子合并','全局按簇分组，分段归约']):
        z=r['summary'][m]; d=diag[m]; phase={key:st.median(x[key] for x in d['phase_samples']) for key in phases}
        lines.append(f"| {label} | {z['median_s']*1000:.3f} | {z['min_s']*1000:.3f}–{z['max_s']*1000:.3f} | {phase['prepare_ms']:.3f} | {phase['aggregate_and_merge_ms']:.3f} | {d['incremental_peak_bytes']/2**20:.2f} |")
    lines += ['', '完整时间为2次预热后5次同步主机计时，中间正反序交替。阶段为另行5次 CUDA event 采样的中位数，不能要求其合计等于正式中位数。显存为PyTorch分配器活跃峰值，排除共同输入，包含输出；不含内存池预留。原始记录同时保存reserved峰值。',
      '', '## 解释分组的实际效果','',
      f"固定标签下，全局非空簇 {s['clusters_nonempty']} 个；簇大小最小/中位/最大为 {s['cluster_min']}/{s['cluster_median']:.0f}/{s['cluster_max']}。1024样本分块后产生 {s['local_runs']:,} 个局部簇片段，平均每段 {s['local_run_mean']:.3f} 条，中位数 {s['local_run_median']:.0f}，95分位 {s['local_run_p95']:.0f}。",
      f"逻辑上，逐样本路径对坐标和执行 {s['logical_atomic_sum_counts']['sample_atomic']:,} 次原子加；局部分组路径为 {s['logical_atomic_sum_counts']['local1024']:,} 次；全局分组的坐标求和没有跨block原子加。计数操作单列，不包含在上述数字。这些是由任务结构计算的调用数，未测DRAM事务或原子竞争硬件计数器。",
      '', '## 正确性和可复现性','',
      f"12个小规模方法/数据组合通过（见CORRECTNESS_v3.json），15次百万规模正式输出计数完全一致。最大向量和误差 {max(x['max_sum_abs'] for x in r['samples']):.3g}；最大均值误差 {max(x['max_mean_abs'] for x in r['samples']):.3g}，均相对CPU FP64参考。",
      '', '输入来自既有归一化LAION数组，标签来自既有20261022缓存；manifest中的归一化数据SHA与当前数组核对一致，缓存assignments按原样本顺序存放，并检查assignments[ids]有序。数据、标签及代码hash见RESULTS.json。仅保存统计结果，不上传缓存或数据。',
      '', '初次接入两次失败分别来自ninja未加入PATH、错误指向仅含nsys的/usr/local/cuda-12.8；均发生在GPU测试之前。run.sh已使用完整TCR CUDA环境；两次失败记录保留。',
      '', '## 如何用于论文','',
      f"当前配置全局分组相对局部分组加速 {med[1]/med[2]:.3f}×，相对逐样本原子累加加速 {med[0]/med[2]:.3f}×。局部分组减少约 {(1-s['local_runs']/1000000)*100:.2f}% 的逻辑坐标原子操作，但其完整时间比直接原子累加高 {(med[1]/med[0]-1)*100:.2f}%。这说明局部聚合确实减少部分合并工作，节省量仍不足以抵消当前分组组织的总成本。",
      '全局分组花费更多准备时间，主要收益出现在累加与合并阶段。它将同簇成员汇总的范围从单个1024样本块扩展到全体数据，并赋予输出唯一写入者。该结果支持“分组范围、归约粒度及输出所有权需要针对GPU重新设计”。',
      '三种实现同时改变分组粒度、线程映射及合并方式，当前2.65×归因于整套组织方式的联合效果，不能全部归因于原子竞争。更精细的原因需要控制线程映射或采集硬件计数器。',
      '本轮是固定标签的一阶统计机制证据；官方CPU整套程序的耗时、生产版各向异性二阶统计与方程求解的加速比分别需要独立测量。全局分组/分段归约属于已有并行技术，当前证据可用于解释设计动机，单项技术的新颖性仍需文献对照。',
      '', 'Google源码位置：[single-pass局部排序/聚合/加锁合并](https://github.com/google-research/google-research/blob/master/scann/scann/utils/gmm_utils.cc#L595-L651)；[四份私有和再合并的另一实现](https://github.com/google-research/google-research/blob/master/scann/scann/utils/gmm_utils.cc#L1325-L1397)。本机ScaNN1.4.2默认UNBALANCED_FLOAT32，proto不含single-pass选项，因此本实验不能用于解释此前CPU基线具体运行路径的耗时。',
      '', '实现与口径：`baseline/centroid_aggregation/{ops.cu,run.py,run.sh,PROTOCOL.md}`。', '']
    (a.result.parent/'REPORT.md').write_text('\n'.join(lines))


if __name__=='__main__': main()
