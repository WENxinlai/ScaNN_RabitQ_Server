"""Validate and summarize the two-mode T2I fusion ablation; PNG only."""
import argparse
import json
from pathlib import Path
import statistics as st
import hashlib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--results',type=Path,required=True)
    a=p.parse_args(); folder=a.results
    r=json.loads((folder/'T2I.json').read_text())
    assert r['status']=='completed' and r['same_index_as_p0']
    correct=json.loads((folder/'CORRECTNESS.json').read_text())
    assert correct['status']=='passed' and correct['count']==24
    root=Path('/home/lwx')
    for file,sha in correct['source_sha256'].items():
        assert hashlib.sha256((root/file).read_bytes()).hexdigest()==sha,file
    rows=r['measurements']; assert len(rows)==4
    for row in rows:
        assert row['ids_scores_equal'] and row['local_top10_equal']
        assert row['invalid_ids']==row['duplicate_ids']==0
    lines=['# T2I 融合局部 top-10 消融', '',
        'T2I 1M、独立query前1000/10000、固定P0索引、cosine GT、k=10、top_c=48。',
        '相同v6 q32矩阵评分、查询共享和histogram路由。融合为当前生产扫描；非融合先写候选分数，再由每任务一个warp独立选top-10。', '',
        '## 正确性与计时', '',
        '24项合成测试通过。正式数据的候选簇、局部及最终ID/分数一致，Recall一致。',
        '正式值为连续完整查询墙钟，预热2次＋3×3，正反序组全部保留；包含全部动态分配、准备、评分、局部/全局top-10。',
        '排除IO、共同归一化、传输、GT、JIT、build；静态容量准备单列。该连续计时不替换历史split-sum QPS曲线。', '',
        '| batch | 实现 | Recall@10 | 完整时间(ms) | QPS(k) | 组最大/最小 |',
        '|---|---|---:|---:|---:|---:|']
    for v in rows:
        lines.append(f"| {v['batch_size']} | {v['mode']} | {v['recall_at_10']:.5f} | {v['seconds']*1000:.3f} | {v['qps']/1000:.1f} | {v['spread']:.3f} |")
    lines+=['', '## 直接比较', '', '| batch | 融合相对非融合加速 | 非融合实际分数(MiB) | 非融合分配容量(MiB) | 两者共同局部输出(MiB) |', '|---|---:|---:|---:|---:|']
    conclusions=[]
    for batch in [1000,10000]:
        fused=next(v for v in rows if v['batch_size']==batch and v['mode']=='fused')
        split=next(v for v in rows if v['batch_size']==batch and v['mode']=='materialized')
        assert fused['recall_at_10']==split['recall_at_10']
        assert fused['workload']['raw_workload']['uncompressed_sha256']==split['workload']['raw_workload']['uncompressed_sha256']
        speedup=split['seconds']/fused['seconds']; m=split['memory']
        lines.append(f"| {batch} | {speedup:.3f}× | {m['candidate_score_payload_bytes']/2**20:.2f} | {m['candidate_score_capacity_bytes']/2**20:.2f} | {m['common_local_output_bytes']/2**20:.2f} |")
        conclusions.append(dict(batch=batch,fusion_speedup=speedup))
    lines+=['', '## 独立CUDA诊断', '',
        'CUPTI为独立一次调用采样，不能与正式墙钟相加；前缀、分配、初始化、tile准备及最终合并仍计入完整查询。', '',
        '| batch | 实现 | WMMA评分/融合扫描(ms) | 独立选择(ms) | 扫描封装event均值(ms) | 额外活跃峰值(MiB) |',
        '|---|---|---:|---:|---:|---:|']
    for v in rows:
        kernels=v['trace']['kernels']
        scan=sum(k['total_us'] for name,k in kernels.items() if 'kernel_query_tiles<' in name)/1000
        select=sum(k['total_us'] for name,k in kernels.items() if 'select_ragged_top10' in name)/1000
        event=st.mean(x['scan_wrapper'] for x in v['event_stage_ms'])
        lines.append(f"| {v['batch_size']} | {v['mode']} | {scan:.3f} | {select:.3f} | {event:.3f} | {v['memory']['extra_peak_allocated']/2**20:.2f} |")
    cap=r['static_capacity_preparation']
    lines+=['', '## 解释边界', '',
        f"- 静态分数容量计算耗时{cap['seconds']*1000:.3f}ms；按最大48个簇长度之和得到每query上界{cap['per_query_scores']}。该容量与query无关，每次查询仍重新分配缓冲、计算实际紧凑偏移，避免免费缓存查询结果或隐藏D2H同步。",
        '- 非融合只写所选簇的有效分数；连续候选由相邻线程写入，每个query–cluster任务用一个warp进行独立选择，并行归并局部top-10，按原候选顺序处理同分。',
        '- 对照差异包含中间分数读写、选择kernel、动态前缀/分配以及融合导致的寄存器和调度差异；不能将总差值完全归因于显存带宽。',
        '- 分数实际空间与预分配容量分别报告；空间统计是本对照的增量活跃分配，保留程序持有的索引与原始数据，不构成完整三方法显存对比。逻辑写入/读取字节未当作实测DRAM字节。',
        '- 若组最大/最小超过1.08，保留波动标记，不把细小均值差当稳定优势。',
        '- 本阶段为机制消融，生产扫描与默认配置不变；没有重测CAGRA或新增QPS–Recall曲线。多query共享及完整显存对照继续按计划推进。', '']
    (folder/'REPORT.md').write_text('\n'.join(lines))
    fig,axes=plt.subplots(1,2,figsize=(10,4),layout='constrained')
    for ax,batch in zip(axes,[1000,10000]):
        pair=[next(v for v in rows if v['batch_size']==batch and v['mode']==mode) for mode in ['fused','materialized']]
        means=[v['seconds']*1000 for v in pair]
        bars=ax.bar(['Fused top-10','Materialized scores'],means,color=['#0072B2','#D55E00'])
        ax.bar_label(bars,fmt='%.3f ms',padding=4)
        for x,v in enumerate(pair): ax.plot([x]*len(v['groups_s']),[s*1000 for s in v['groups_s']],'k.',markersize=4)
        ax.set_ylim(0,max(means)*1.25);ax.set_title(f'T2I 1M, batch={batch}, top_c=48');ax.set_ylabel('Full query time (ms)');ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
    fig.savefig(folder/'FUSION_ABLATION.png',dpi=180);plt.close(fig)
    (folder/'VALIDATION.json').write_text(json.dumps(dict(status='passed',count=4,conclusions=conclusions),indent=2)+'\n')
    print('\n'.join(lines))


if __name__=='__main__': main()
