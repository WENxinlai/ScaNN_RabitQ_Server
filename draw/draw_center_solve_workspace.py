"""Summarize the approved solve-batch/workspace T2I experiment (PNG only)."""
import json
import hashlib
from pathlib import Path
import statistics

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path('/home/lwx')
RUN=ROOT/'V100/index_build_optimization/20261201_center_solve_workspace'
MODES=('baseline','b64','b256','ball','b64_reuse','b256_reuse','ball_reuse')
LABELS=('Original','Fused 64','Fused 256','Fused all','Reuse 64','Reuse 256','Reuse all')


def main():
    progress=json.loads((RUN/'PROGRESS.json').read_text())
    assert progress['status']=='complete' and len(progress['completed'])==28
    locked=json.loads((RUN/'SOURCE_LOCK.json').read_text())
    assert all(hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==h for p,h in locked.items())
    monitor_audit={}
    uuids=set()
    for name in progress['completed']:
        states=[json.loads(line) for line in (RUN/f'{name}.gpu.jsonl').read_text().splitlines()]
        assert states and all(len(s['processes'])<=1 for s in states)
        pids={p['pid'] for s in states for p in s['processes']}
        assert len(pids)==1
        uuids.update(s['uuid'] for s in states)
        monitor_audit[name]=dict(samples=len(states),pids=sorted(pids))
    assert len(uuids)==1
    summary={};diagnostics={}
    reference=json.loads((RUN/'baseline_0.json').read_text())
    keys=('centers_sha256','labels_sha256','order_sha256','counts_sha256','shifts_sha256')
    for mode in MODES:
        rows=[json.loads((RUN/f'{mode}_{r}.json').read_text()) for r in range(3)]
        diag=json.loads((RUN/f'{mode}_diagnostic.json').read_text())
        assert all(row['status']=='complete' and row['exact_reference'] for row in [*rows,diag])
        assert all(all(row[k]==reference[k] for k in keys) for row in [*rows,diag])
        assert all(row['input']==reference['input'] for row in [*rows,diag])
        ts=[r['partition_s'] for r in rows]
        summary[mode]=dict(times_s=ts,mean_s=statistics.mean(ts),sd_s=statistics.stdev(ts),
            median_s=statistics.median(ts),active_peak_gib=max(r['active_peak'] for r in rows)/2**30,
            reserved_peak_gib=max(r['reserved_peak'] for r in rows)/2**30,
            iterations=[r['implementation']['iterations'] for r in rows])
        diagnostics[mode]=[{k:v for k,v in sample.items() if k!='names'} for sample in diag['samples']]
    baseline=summary['baseline']['mean_s']
    for val in summary.values():
        val['speedup']=baseline/val['mean_s'];val['time_reduction_percent']=100*(1-val['mean_s']/baseline)
        val['speedup_vs_fused64']=summary['b64']['mean_s']/val['mean_s']
        val['reduction_vs_fused64_percent']=100*(1-val['mean_s']/summary['b64']['mean_s'])
    result=dict(status='complete',formal=summary,diagnostics=diagnostics,exact_all_outputs=True,
                note='Formal partition and independent sampled update kernels are distinct timing scopes.')
    (RUN/'SUMMARY.json').write_text(json.dumps(result,indent=2)+'\n')
    (RUN/'FINAL_AUDIT.json').write_text(json.dumps(dict(status='passed',source_hashes_match=True,
        exact_outputs_and_trajectory=True,same_input=True,gpu_uuids=sorted(uuids),monitor=monitor_audit),indent=2)+'\n')
    colors=['#777777','#56B4E9','#0072B2','#332288','#F0E442','#E69F00','#D55E00']
    fig,ax=plt.subplots(figsize=(12,4.8))
    means=[summary[m]['mean_s'] for m in MODES]
    ax.bar(range(len(MODES)),means,yerr=[summary[m]['sd_s'] for m in MODES],capsize=4,color=colors,alpha=.85)
    for i,m in enumerate(MODES):
        ax.scatter([i-.07,i,i+.07],summary[m]['times_s'],color='black',s=18,zorder=3)
        ax.text(i,means[i]+summary[m]['sd_s']+.15,f'{means[i]:.3f} s\n{summary[m]["speedup"]:.3f}×',ha='center',fontsize=10)
    ax.set_xticks(range(len(MODES)),LABELS);ax.set_ylabel('Complete partition time (s)')
    ax.set_title('T2I 1M, K=2000: solve batch and workspace reuse')
    ax.set_ylim(0,max(means)*1.25);ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
    fig.tight_layout();fig.savefig(RUN/'PARTITION_TIME.png',dpi=180);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(13,4.5))
    for j,key in enumerate(('kernel_ms','kernels')):
        for offset,(m,label,color) in enumerate(zip(MODES,LABELS,colors)):
            xs=[i+(offset-3)*.115 for i in range(3)]
            axes[j].bar(xs,[r[key] for r in diagnostics[m]],width=.11,color=color,label=label)
        axes[j].set_xticks(range(3),['Iteration 21\nFull refresh','Iteration 50\nDelta','Iteration 100\nDelta'])
        axes[j].set_ylabel('Profiled update kernel time (ms)' if key=='kernel_ms' else 'Update CUDA kernel launches')
        axes[j].grid(axis='y',alpha=.2);axes[j].set_axisbelow(True)
    axes[0].legend(fontsize=8);fig.suptitle('Independent diagnostics; excluded from formal timing')
    fig.tight_layout();fig.savefig(RUN/'UPDATE_DIAGNOSTICS.png',dpi=180);plt.close(fig)
    lines=['# T2I 中心求解批次与工作区复用结果','','## 目的与测量范围','',
        '验证合并求解批次与复用方程/输出工作区能否进一步降低分区成本。T2I归一化FP32 1M×200、K2000，',
        '同一初始中心、T=.1、100轮上限、tol1e-5、cached分配及增量刷新不变；统计批次固定64。',
        'V100 GPU5独立进程串行，7配置各3次fresh分区，交替正反序。含预计算、动态工作区、',
        '所有迭代、最终重新分配、倒排整理及同步；排除IO/归一化/H2D/JIT/审计，无RaBitQ和查询。','',
        '## 正式完整分区耗时','',
        '|配置|三次时间 s|均值±样本标准差 s|相对原版加速|相对原版耗时下降|相对Fused64耗时下降|活跃峰值 GiB|',
        '|---|---|---:|---:|---:|---:|---:|']
    for m,label in zip(MODES,LABELS):
        s=summary[m]; times=' / '.join(f'{t:.3f}' for t in s['times_s'])
        lines.append(f'|{label}|{times}|{s["mean_s"]:.3f} ± {s["sd_s"]:.3f}|{s["speedup"]:.3f}×|{s["time_reduction_percent"]:.2f}%|{s["reduction_vs_fused64_percent"]:.2f}%|{s["active_peak_gib"]:.3f}|')
    lines += ['','活跃峰值含GPU输入与完整N×K损失缓存；不代表中心更新临时空间。预留峰值另见SUMMARY.json。',
        '原版及Fused 64均在本轮重测；所有加速比使用本轮数据，全部活跃配置保留原<64尾批。','',
        '## 独立中心更新诊断','',
        '|轮次|配置|迁移样本|求解簇|实际kernel总ms|启动数|', '|---:|---|---:|---:|---:|---:|']
    for index in range(3):
        for m,label in zip(MODES,LABELS):
            r=diagnostics[m][index]
            lines.append(f'|{r["iteration"]}|{label}|{r["changed_points"]}|{r["solved_clusters"]}|{r["kernel_ms"]:.3f}|{r["kernels"]}|')
    lines += ['','仅累加CUPTI cat=kernel时间，每个kernel一次，不计GPU annotation、CPU等待和memcpy/memset。',
        '这是中心更新代表轮的独立诊断，不是完整分区时间分解；不可把诊断百分比当作总耗时收益。','',
        '## 正确性与可追溯性','',
        '- 21次正式分区和7条诊断轨迹的最终中心、标签、倒排顺序、计数、每轮位移hash均与本轮原版一致。',
        '- 未改变bmm、Cholesky/solve、正则和回退、分区目标、搜索预算或生产默认。',
        '- 小规模128/200/512维18组检查见CORRECTNESS.json，覆盖跨批次尾部、状态保留及回退；本轮补足百万轨迹验证。',
        '- 原始结果：各配置_重复.json；独立诊断：各配置_diagnostic.json；GPU负载：对应.gpu.jsonl。',
        '- 输入指纹/源码指纹/环境：结果input、SOURCE_LOCK.json、ENVIRONMENT.json。大型trace及源码快照保留在.cache/center_update_profile/20261201_solve_workspace/。',
        '- 本轮没有新查询QPS/Recall测量；一致的中心/标签支持下游输入未改变，查询耗时收益仍需独立评估。','']
    (RUN/'REPORT.md').write_text('\n'.join(lines))
    print(json.dumps(summary,indent=2))


if __name__=='__main__': main()
