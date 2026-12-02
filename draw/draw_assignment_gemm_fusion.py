"""Summarize approved fixed-input GEMM/loss ablation; no extrapolated build times."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path('/home/lwx')
RUN = ROOT / 'V100/index_build_optimization/20261202_assignment_gemm_fusion'
MODES = ('cublas', 'separate', 'fused')
NAMES = {'cublas': 'cuBLAS + loss store',
         'separate': 'Custom FP32 GEMM + loss store',
         'fused': 'Custom FP32 GEMM with fused loss store'}
COLORS = ('#0072B2', '#E69F00', '#009E73')


def main():
    rows = [json.loads((RUN / f'iteration_{i}.json').read_text()) for i in (1, 21, 50, 100)]
    audit = json.loads((RUN / 'QUEUE_AUDIT.json').read_text())
    trajectory = json.loads((RUN / 'TRAJECTORY.json').read_text())
    assert audit['status'] == 'passed' and trajectory['exact_previous']
    summary = []
    for row in rows:
        stats = {}
        for mode in MODES:
            trials = row['trials'][mode]
            assert len(trials) == 10
            values = np.array([t['seconds'] * 1000 for t in trials])
            stats[mode] = dict(median_ms=float(np.median(values)),
                               q25_ms=float(np.percentile(values, 25)),
                               q75_ms=float(np.percentile(values, 75)),
                               forward_median_ms=float(np.median([t['seconds'] * 1000 for t in trials if t['direction'] == 'forward'])),
                               reverse_median_ms=float(np.median([t['seconds'] * 1000 for t in trials if t['direction'] == 'reverse'])))
        components = {}
        for mode in MODES:
            trace = json.loads(Path(row['diagnostics'][mode]['trace']['trace']).read_text())
            comp = dict(gemm_ms=0., loss_store_ms=0., argmin_ms=0., other_ms=0.)
            for event in trace['traceEvents']:
                if event.get('cat') != 'kernel':
                    continue
                name = event['name'].lower()
                if 'gemm_loss' in name or 'sgemm' in name:
                    key = 'gemm_ms'
                elif 'store_2d' in name:
                    key = 'loss_store_ms'
                elif 'reduce_kernel' in name and ('argmin' in name or 'minops' in name):
                    key = 'argmin_ms'
                else:
                    key = 'other_ms'
                comp[key] += event['dur'] / 1000
            components[mode] = comp
        summary.append(dict(iteration=row['iteration'], changed_centers=row['changed_centers'],
                            timings=stats, kernel_components=components,
                            fused_vs_cublas_speedup=stats['cublas']['median_ms'] / stats['fused']['median_ms'],
                            fusion_only_speedup=stats['separate']['median_ms'] / stats['fused']['median_ms'],
                            quality=row['quality'], fp64=row['fp64'],
                            memory={m: row['diagnostics'][m]['memory'] for m in MODES}))
    gate = all(r['quality'][m]['bitwise_different_elements'] == 0
               and r['quality'][m]['different_labels'] == 0
               and r['quality'][m]['loss_vector']['bitwise_different_elements'] == 0
               for r in rows for m in MODES)
    result = dict(status='complete', bitwise_adoption_gate=gate, trajectory_exact=True, rows=summary)
    (RUN / 'SUMMARY.json').write_text(json.dumps(result, indent=2) + '\n')
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    positions = np.arange(4)
    for j, mode in enumerate(MODES):
        med = np.array([r['timings'][mode]['median_ms'] for r in summary])
        lo = med - np.array([r['timings'][mode]['q25_ms'] for r in summary])
        hi = np.array([r['timings'][mode]['q75_ms'] for r in summary]) - med
        bars = axes[0].bar(positions + (j - 1) * .25, med, .25, color=COLORS[j], label=NAMES[mode],
                           yerr=np.array([lo, hi]), capsize=2)
        axes[0].bar_label(bars, fmt='%.1f', fontsize=8, padding=3)
    axes[0].set_ylabel('Complete assignment time (ms)')
    axes[0].set_title('Fixed inputs; median and IQR of 10 trials')
    for j, (key, label, color) in enumerate([
        ('fusion_only_speedup', 'Separate custom / fused custom', COLORS[1]),
        ('fused_vs_cublas_speedup', 'cuBLAS reference / fused custom', COLORS[2])]):
        bars = axes[1].bar(positions + (j - .5) * .35, [r[key] for r in summary], .35, color=color, label=label)
        axes[1].bar_label(bars, fmt='%.2f', fontsize=9, padding=3)
    axes[1].axhline(1., color='black', linestyle='--', linewidth=1)
    axes[1].set_ylabel('Speedup (>1 favors fused custom)')
    axes[1].set_title('Fusion benefit and vendor-GEMM replacement cost')
    for ax in axes:
        ax.set_xticks(positions, [f'Iteration {r["iteration"]}\nchanged={r["changed_centers"]}' for r in summary])
        ax.grid(axis='y', alpha=.2)
        ax.set_axisbelow(True)
        ax.margins(y=.2)
        ax.legend(fontsize=8)
    fig.suptitle('T2I 1M × 200, K=2000 — FP32 assignment ablation')
    fig.tight_layout()
    fig.savefig(RUN / 'ASSIGNMENT_GEMM_FUSION.png', dpi=180)
    plt.close(fig)
    lines = ['# 固定输入 FP32 内积与损失融合消融', '',
             'T2I 1M×200，K=2000，单张 V100；四个快照来自同一条原版100轮轨迹。',
             '输入恢复在计时外，每条路径预热2次、正反序各5次；包含动态分配、变化中心准备、内积、损失缓存更新、完整argmin与同步。无量化和查询。', '',
             '| 参考迭代 | 变化中心数 | cuBLAS＋独立损失(ms) | 自定义内积＋独立损失(ms) | 自定义融合(ms) | 融合相对cuBLAS加速比 |',
             '|---|---:|---:|---:|---:|---:|']
    for r in summary:
        lines.append('| %d | %d | %.3f | %.3f | %.3f | %.3f× |' % (
            r['iteration'], r['changed_centers'], *(r['timings'][m]['median_ms'] for m in MODES), r['fused_vs_cublas_speedup']))
    lines += ['', '## 数值核验', '',
              '| 迭代 | 自定义与cuBLAS不同的缓存元素数 | 不同分配标签数 | 最大损失绝对差 | 损失RMSE | 自定义分开/融合逐位相同 |',
              '|---|---:|---:|---:|---:|---|']
    for r in summary:
        q = r['quality']['fused']
        lines.append(f'| {r["iteration"]} | {q["bitwise_different_elements"]} | {q["different_labels"]} | {q["max_abs_error"]:.6g} | {q["rmse"]:.6g} | {q["exact_separate"]} |')
    lines += ['', f'逐位一致接纳门槛：**{gate}**。参考轨迹最终中心、标签、倒排顺序、计数与中心位移SHA与上一轮一致。',
              '候选分配没有反馈到聚类更新。本轮测量固定输入算子，不能据此报告完整分区时间或查询收益。', '',
              '## 独立采样与显存', '',
              'SUMMARY.json给出实际kernel耗时分类；融合路径的gemm_ms包含内积和损失尾部。CUPTI诊断与正式计时分开，不能当作正式时间的精确加和拆解。',
              '每条路径保留8,000,000,000字节工作损失缓存。诊断额外保留旧缓存和参考新缓存共16,000,000,000字节，报告active_peak包含该额外开销；dynamic_peak_above_before单独反映本次调用新增活跃分配。',
              'FP64检查采用固定1024样本×全部变化中心；实际4096行cuBLAS块用于获取参考内积。FP64损失使用相同FP32范数/权重提升到FP64，检查范围见各iteration JSON。', '',
              '## 产物与复现', '',
              '- 协议、实现：`baseline/assignment_gemm_fusion/`。',
              '- 全部试次、数值和内存：`iteration_1/21/50/100.json`。',
              '- 审计：`SMOKE.json`、`TRAJECTORY.json`、`SOURCE_LOCK.json`、`QUEUE_AUDIT.json`、`worker.gpu.jsonl`。',
              '- 大型trace和锁定源码：`.cache/center_update_profile/20261202_assignment_gemm_fusion/`，不上传。',
              '- 图：`ASSIGNMENT_GEMM_FUSION.png`。原生产默认保持不变。']
    formal_dir = RUN / 'full_partition'
    if (formal_dir / 'QUEUE_AUDIT.json').exists():
        assert json.loads((formal_dir / 'QUEUE_AUDIT.json').read_text())['status'] == 'passed'
        full = {}
        lines += ['', '## 条件门槛通过后的完整分区验证', '',
                  '四快照逐位一致后，按已批准条件继续各3次fresh分区；两个自定义路径先完成各100轮逐轮标签/损失/统计量/中心核验。',
                  '包含全部预计算、工作区、100轮迭代、最终重新分配与倒排整理和同步；排除IO、共同归一化、H2D、JIT和质量检查，无RaBitQ和查询。', '',
                  '| 路径 | 三次耗时(s) | 均值±样本标准差(s) | 中位数(s) | 活跃峰值(GiB) |',
                  '|---|---|---|---:|---:|']
        fig2, ax = plt.subplots(figsize=(9, 5))
        for j, mode in enumerate(MODES):
            files = [json.loads((formal_dir / f'{mode}_{r}.json').read_text()) for r in range(3)]
            assert all(r['status'] == 'complete' and r['exact_previous'] for r in files)
            t = [r['partition_s'] for r in files]
            full[mode] = dict(seconds=t, mean=float(np.mean(t)), std=float(np.std(t, ddof=1)),
                              median=float(np.median(t)), active_peak=max(r['active_peak'] for r in files),
                              reserved_peak=max(r['reserved_peak'] for r in files))
            v = full[mode]
            lines.append(f'| {NAMES[mode]} | '+ '/'.join(f'{a:.6f}' for a in t) +
                         f' | {v["mean"]:.6f}±{v["std"]:.6f} | {v["median"]:.6f} | {v["active_peak"]/2**30:.3f} |')
            ax.bar(j, v['mean'], color=COLORS[j], yerr=v['std'], capsize=4)
            ax.scatter([j]*3, t, color='black', s=20)
            ax.text(j, max(t)+.25, f'{v["mean"]:.3f}s', ha='center')
        ax.set_xticks(range(3), ['cuBLAS +\nloss store', 'Custom GEMM +\nloss store', 'Custom GEMM +\nfused loss store'])
        ax.set_ylabel('Complete partition time (s)')
        ax.set_title('T2I 1M × 200, K=2000 — 100 iterations, 3 fresh runs')
        ax.grid(axis='y', alpha=.2)
        ax.set_axisbelow(True)
        ax.margins(y=.15)
        fig2.tight_layout()
        fig2.savefig(RUN / 'FULL_PARTITION.png', dpi=180)
        plt.close(fig2)
        result['full_partition'] = full
        (RUN / 'SUMMARY.json').write_text(json.dumps(result, indent=2) + '\n')
        lines += ['', '完整分区结果未借用固定输入算子的额外诊断缓存；对应峰值为生产式完整分区的活跃分配。',
                  '全部正式输出的中心、标签、倒排顺序、簇计数与逐轮位移SHA匹配既有参考；本轮没有测量QPS。']
    (RUN / 'REPORT.md').write_text('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
