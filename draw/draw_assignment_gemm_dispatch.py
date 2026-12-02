"""Report complete partition measurements and independently observed drift."""
import hashlib
import json
from pathlib import Path
import statistics
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path('/home/lwx')
RUN=ROOT/'V100/index_build_optimization/20261202_assignment_gemm_dispatch'
MODES=('cublas','fused','tail','hybrid','ordinary')
NAMES={'cublas':'cuBLAS reference','fused':'Fused GEMM/loss','tail':'Fused + cuBLAS tail',
       'hybrid':'Shape-dispatched fusion','ordinary':'KMeans (controlled)'}
ZH={'cublas':'当前cuBLAS＋二维损失写入','fused':'全融合（包含尾块）','tail':'融合＋尾块cuBLAS',
    'hybrid':'按变化中心数切换＋尾块cuBLAS','ordinary':'普通KMeans（受控实现）'}
COLORS=('#0072B2','#D55E00','#E69F00','#009E73','#777777')


def main():
    assert json.loads((RUN/'QUEUE_AUDIT.json').read_text())['status']=='passed'
    lock=json.loads((RUN/'SOURCE_LOCK.json').read_text())
    assert all(hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==h for p,h in lock.items())
    summary={};all_hashes={}
    for m in MODES:
        rows=[json.loads((RUN/f'{m}_{i}.json').read_text()) for i in range(3)]
        assert all(r['status']=='complete' for r in rows)
        t=[r['partition_s'] for r in rows]
        summary[m]=dict(times_s=t,mean_s=statistics.mean(t),std_s=statistics.stdev(t),median_s=statistics.median(t),
                        iterations=[r['implementation']['iterations'] for r in rows],
                        objective_fp64=[r['objective_fp64'] for r in rows],
                        active_peak_bytes=max(r['active_peak'] for r in rows),
                        reserved_peak_bytes=max(r['reserved_peak'] for r in rows),
                        all_exact_previous=all(r['exact_previous'] for r in rows) if m!='ordinary' else None,
                        distinct_final_partitions=len({(r['centers_sha256'],r['labels_sha256']) for r in rows}))
        all_hashes[m]=[{k:v for k,v in r.items() if k.endswith('_sha256')} for r in rows]
    audits={}
    for m in MODES[1:4]:
        a=json.loads((RUN/f'{m}_audit.json').read_text());rows=a['rows']
        audits[m]=dict(first_label_difference=next((r['iteration'] for r in rows if r['assignment_different_labels']),None),
                       max_different_labels=max(r['assignment_different_labels'] for r in rows),
                       max_loss_abs=max(r['loss']['max_abs'] for r in rows),
                       max_center_abs=max(r['centers']['max_abs'] for r in rows),
                       max_statistics_abs={k:max(r['statistics'][k]['max_abs'] for r in rows) for k in ('gram','vector','weight')},
                       all_centers_bitwise_equal=all(r['centers']['bitwise_equal'] for r in rows),
                       final_labels_different=a['final_labels_different'],final_centers=a['final_centers'],
                       reference_objective=a['reference_objective_fp64'],candidate_objective=a['candidate_objective_fp64'],
                       routes={route:sum(r['route']==route for r in rows) for route in {r['route'] for r in rows}})
    quality=json.loads((RUN/'QUALITY.json').read_text())
    result=dict(formal=summary,audits=audits,quality=quality,hashes=all_hashes)
    (RUN/'SUMMARY.json').write_text(json.dumps(result,indent=2)+'\n')
    fig,ax=plt.subplots(figsize=(11,5))
    for j,m in enumerate(MODES):
        r=summary[m]
        ax.bar(j,r['mean_s'],color=COLORS[j],yerr=r['std_s'],capsize=4)
        ax.scatter([j]*3,r['times_s'],color='black',s=18,zorder=3)
        ax.text(j,max(r['times_s'])+.18,f'{r["mean_s"]:.3f}s',ha='center',fontsize=10)
    ax.set_xticks(range(5),['cuBLAS\nreference','Fused\nGEMM/loss','Fused +\ncuBLAS tail','Shape-based\nswitch + tail','Ordinary\nKMeans'])
    ax.set_ylabel('Complete partition time (s)')
    ax.set_title('T2I 1M × 200, K=2000 — mean ± SD, 3 fresh runs')
    ax.set_axisbelow(True);ax.grid(axis='y',alpha=.2);ax.margins(y=.15)
    fig.tight_layout();fig.savefig(RUN/'PARTITION_TIME.png',dpi=180);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    for m,color in zip(MODES[1:4],COLORS[1:4]):
        a=json.loads((RUN/f'{m}_audit.json').read_text())['rows']
        axes[0].plot([r['iteration'] for r in a],[r['assignment_different_labels'] for r in a],label=NAMES[m],color=color)
        axes[1].plot([r['iteration'] for r in a],[r['loss']['max_abs'] for r in a],label=NAMES[m],color=color)
    axes[0].set_ylabel('Different assignment labels (count)')
    if all(a['max_different_labels']==0 for a in audits.values()):
        axes[0].set_ylim(-.05,1)
        axes[0].set_yticks([0,1])
        axes[0].text(.5,.4,'All three variants: 0 different labels\nat every iteration',
                     transform=axes[0].transAxes,ha='center')
    axes[1].set_ylabel('Maximum absolute best-loss difference')
    axes[1].set_yscale('symlog',linthresh=1e-8)
    for ax in axes:
        ax.set_xlabel('Iteration');ax.grid(alpha=.2);ax.legend(fontsize=8)
    fig.suptitle('Independent complete trajectories versus cuBLAS reference')
    fig.tight_layout();fig.savefig(RUN/'TRAJECTORY_DIFFERENCES.png',dpi=180);plt.close(fig)
    lines=['# 完整分区：FP32融合、尾块回退与形状路由消融','',
           '状态：正式队列完成。T2I归一化FP32 1M×200/K2000，单张V100，独立进程串行，每配置3次fresh分区。',
           '沿用seed100实际初始中心、T=.1、100轮上限、tol1e-5、cached分配、增量刷新、融合中心更新＋求解256。',
           '计时包含预计算、工作区、所有迭代、最终分配、倒排整理和同步；排除IO、共同归一化、H2D、JIT、输出保存与质量核验，无量化/查询。', '',
           '## 完整耗时', '',
           '| 方法 | 三次(s) | 均值±样本标准差(s) | 中位数(s) | 相对cuBLAS耗时变化 | 活跃峰值(GiB) |',
           '|---|---|---|---:|---:|---:|']
    ref=summary['cublas']['mean_s']
    for m,r in summary.items():
        lines.append(f'| {ZH[m]} | '+ '/'.join(f'{v:.4f}' for v in r['times_s']) +
                     f' | {r["mean_s"]:.4f}±{r["std_s"]:.4f} | {r["median_s"]:.4f} | {(r["mean_s"]/ref-1)*100:+.2f}% | {r["active_peak_bytes"]/2**30:.3f} |')
    lines+=['','普通KMeans为现有受控GPU实现，使用相同初始中心/轮数上限，但优化目标不同；不代表Faiss或cuVS最快原生实现。', '',
            '## 微小误差是否影响完整迭代', '',
            '独立审计让每个版本用自己的标签更新中心；误差没有被参考轨迹覆盖。中心、损失和统计量在正式计时之外检查。', '',
            '| 版本 | 单轮最多不同标签 | 最大最小损失差 | 最大中心元素差 | 最终不同标签 | 最终FP64 AVQ目标 |',
            '|---|---:|---:|---:|---:|---:|']
    for m,a in audits.items():
        lines.append(f'| {ZH[m]} | {a["max_different_labels"]} | {a["max_loss_abs"]:.8g} | {a["max_center_abs"]:.8g} | {a["final_labels_different"]} | {a["candidate_objective"]:.10f} |')
    lines+=['', '各版本统计误差、每轮记录、原生变化中心数、路由次数和精确SHA见SUMMARY.json与*_audit.json。FP64目标使用共同FP32权重，原向量、中心、范数和损失计算提升至FP64。', '',
            '## 分区质量与边界', '',
            f'质量状态：`{quality["status"]}`。若最终分区完全相同，固定查询路由下的候选集合相同；不额外重复覆盖率计算。',
            '若不同，QUALITY.json给出共同FP32内积路由、两个query batch、原25档top_c上的覆盖率和扫描量。该指标与候选内评分精度、真实查询QPS分开，不能当作新QPS结果。',
            '所有路径保留完整N×K损失缓存。本轮峰值为完整分区实际活跃分配，包含GPU输入；内存池预留见SUMMARY.json。', '',
            '## 产物', '',
            '- PARTITION_TIME.png：完整分区时间。',
            '- TRAJECTORY_DIFFERENCES.png：100轮标签和最小损失差异。',
            '- *_0/1/2.json：15次正式分区；*_audit.json：3条独立完整轨迹审计。',
            '- SOURCE_LOCK.json / QUEUE_AUDIT.json：源码与运行审计；每个任务有GPU进程采样日志。',
            '- baseline/assignment_gemm_dispatch/PROTOCOL.md：确认口径。',
            '- .cache/center_update_profile/20261202_assignment_gemm_dispatch/：完整分区输出与源码快照，排除上传。']
    (RUN/'REPORT.md').write_text('\n'.join(lines)+'\n')
    (RUN/'FINAL_AUDIT.json').write_text(json.dumps(dict(status='passed',formal_runs=15,trajectory_audits=3,
         source_hashes=True,quality_status=quality['status'],all_outputs_valid=True),indent=2)+'\n')


if __name__=='__main__':main()
