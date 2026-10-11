"""Prefetch transfer report: measured curves only, per-panel source provenance."""
import csv
import json
import statistics as st

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter
from draw_five_method_publication import (
    ROOT, DATASETS, BATCHES, METHODS, COLORS, MARKERS, LINESTYLES,
    source_path, rows_for, frontier, sha256,
)

OUT = ROOT/'V100/query_optimization/20261011_prefetch_transfer'


def read(path):
    return json.loads(path.read_text())


def selected(run, batch, role='final_variant'):
    variant = 'reference' if role == 'reference' else run['selections'][str(batch)][role]
    return [v for v in run['full'] if v['batch_size'] == batch and v['variant'] == variant]


def main():
    runs = {ds: read(OUT/f'{ds}.json') for ds in ['LAION', 'SIFT']}
    assert all(r['status'] == 'complete' and r['same_index_as_p0'] for r in runs.values())
    archived_path = ROOT/'V100/query_optimization/20261011_prefetch/LAION.json'
    archived = read(archived_path)
    sources, data, summaries, targets = {}, {}, {}, []
    for ds in DATASETS:
        for batch in BATCHES:
            for method in METHODS:
                if method == 'Ours' and ds in runs:
                    prior_round = ds == 'LAION' and batch == 10000
                    run = archived if prior_round else runs[ds]
                    path = archived_path if prior_round else OUT/f'{ds}.json'
                    values = selected(run, batch)
                    provenance = dict(variant=run['selections'][str(batch)]['final_variant'],
                                      cached=run['selections'][str(batch)]['cached'],
                                      measured_this_round=not prior_round)
                elif method == 'Ours' and ds == 'T2I':
                    path = ROOT/'V100/query_optimization/20261011_t2i/T2I.json'
                    run = read(path)
                    values = selected(run, batch)
                    provenance = dict(variant=run['selections'][str(batch)]['final_variant'], cached=False, measured_this_round=False)
                else:
                    path = source_path(ds, method)
                    values = [v for v in rows_for(read(path), method) if v['batch_size'] == batch]
                    provenance = dict(measured_this_round=False)
                data[ds, batch, method] = values
                sources[f'{ds}/{batch}/{method}'] = dict(path=str(path.relative_to(ROOT)),
                                                       sha256=sha256(path), **provenance)

    lines = ['# 第十轮：LAION小batch与SIFT寄存器预取验证', '',
             '2026-10-11用户确认先测试LAION 1M/batch1000、SIFT 1M/batch1000及10000；本轮不重测T2I。'
             '同一张V100、独立进程串行、各自同一索引、独立query/cosine精确GT/k10。', '',
             '预热2次＋3组×3次；沿用manual预处理均值＋pipeline均值，包含任务准备、扫描和最终GPU top-k。'
             '静态context准备单列归build/load；不计IO/H2D/D2H/GT/JIT/build。', '',
             '## 完整预算接纳结果', '',
             '| 场景 | 消融胜出候选 | 候选/当前版最小–最大倍率 | 中位倍率 | 回退点数 | 最终配置 |',
             '|---|---|---:|---:|---:|---|']
    for ds, r in runs.items():
        for batch_str, selection in r['selections'].items():
            batch = int(batch_str)
            previous = {v['top_c']: v for v in selected(r, batch, 'previous')}
            reference = {v['top_c']: v for v in selected(r, batch, 'reference')}
            candidates = selected(r, batch, 'tile_winner')
            final = selected(r, batch)
            ratios = [v['qps']/previous[v['top_c']]['qps'] for v in candidates]
            regressions = [v['top_c'] for v in candidates if v['qps'] < previous[v['top_c']]['qps']]
            summary = dict(selection=selection, budget_count=len(previous), candidate_min=min(ratios),
                           candidate_max=max(ratios), candidate_median=st.median(ratios),
                           regressions=regressions,
                           final_vs_reference_median=st.median(v['qps']/reference[v['top_c']]['qps'] for v in final),
                           max_recall=max(v['recall_at_10'] for v in final))
            summaries[f'{ds}/{batch}'] = summary
            lines.append(f"| {ds}/{batch} | {selection['tile_winner']} | {min(ratios):.4f}–{max(ratios):.4f}× | "
                         f"{st.median(ratios):.4f}× | {len(regressions)} | {selection['final_variant']} |")
            for target in [.9, .95, .98]:
                row = dict(dataset=ds, batch=batch, target=target)
                for name, values in [('reference', reference.values()), ('previous', previous.values()),
                                     ('final', final), ('cagra', data[ds, batch, 'CAGRA'])]:
                    best = max((v for v in values if v['recall_at_10'] >= target), key=lambda v: v['qps'])
                    row[name+'_qps'], row[name+'_recall'] = best['qps'], best['recall_at_10']
                targets.append(row)
    lines += ['', '完整预算倍率包括Recall显示区间以外的点。候选必须每个预算均不低于当前版才接纳；'
              '若未接纳，该场景整条曲线继续使用当前版。不得把保留配置的既有收益归因于新布局。', '',
              '## 消融结果', '',
              '| 场景 | 候选 | 诊断预算最小倍率 | 几何均值 |', '|---|---|---:|---:|']
    for ds, r in runs.items():
        for batch, selection in r['selections'].items():
            for variant, score in selection['ablation_vs_previous'].items():
                lines.append(f"| {ds}/{batch} | {variant} | {score['min']:.4f}× | {score['geomean']:.4f}× |")
    lines += ['', '## Recall门槛对照', '',
              '取达到门槛的最快实测点；CAGRA为历史数据，双方实际Recall不同，不能据此声称严格等Recall同场胜出。', '',
              '| 场景 | 门槛 | 原版QPS | 当前版QPS | 最终QPS | 历史CAGRA QPS | 最终Recall | CAGRA Recall |',
              '|---|---:|---:|---:|---:|---:|---:|---:|']
    for v in targets:
        lines.append(f"| {v['dataset']}/{v['batch']} | {v['target']:.2f} | {v['reference_qps']/1000:.1f}k | "
                     f"{v['previous_qps']/1000:.1f}k | {v['final_qps']/1000:.1f}k | {v['cagra_qps']/1000:.1f}k | "
                     f"{v['final_recall']:.5f} | {v['cagra_recall']:.5f} |")
    lines += ['', '## 正确性、来源与适用范围', '',
              '- D512 v7与新增D128 v8通过47项正确性/memcheck、20项focus racecheck/synccheck，'
              '新增6项实际context组合正确性/memcheck。百万规模所有被测候选对照原版ID/分数/Recall；完整审计见VALIDATION.json。',
              '- 三个场景均保持已有context；缓存只含索引静态元数据，不含query答案或路由结果。'
              '构建/加载准备时间如下，不算免费加速；本轮未进行三次fresh build。']
    for ds, r in runs.items():
        prep = r['static_context_preparation']
        lines.append(f"- {ds}：context {prep['allocated_bytes']/2**20:.3f}MiB，准备{prep['seconds']*1000:.3f}ms；"
                     f"消融{len(r['ablation'])}条，全预算{len(r['full'])}条，反序复核{len(r.get('rechecks', []))}组。")
    lines += ['- 原版及历史CUDA保留，默认reference不变。v7为D512/Q32，新增v8为D128/Q32或Q64；显式选择后端。',
              '- 原版/最终图的LAION大batch沿用第九轮；五方法图T2I采用第八轮接纳配置，baseline仍为历史数据。'
              '逐panel来源SHA见PLOT_SOURCES.json，旧图保留。', '',
              '## 优化思路与后续', '',
              '将下一组16个候选的量化码提前读入寄存器，与当前候选组的矩阵计算和top-10维护交叠。'
              'D128版本每线程预取4个uint32；Q32/Q64分别使用12/20KiB共享内存。'
              '保持距离累加和同分排序规则，实际寄存器/栈资源见CUDA_RESOURCE_USAGE.txt。', '',
              '只接纳整组历史预算无回退的配置。若预取收益有限，后续可结合新的计数器诊断候选复用、'
              '稀疏任务组织与top-k维护；本轮不改变搜索预算或额外启动新的性能网格。']
    analysis = OUT/'ANALYSIS.md'
    if analysis.exists():
        lines += ['', analysis.read_text().rstrip()]

    fig, axes = plt.subplots(2, 2, figsize=(13, 8.3))
    for i, ds in enumerate(['LAION', 'SIFT']):
        for j, batch in enumerate(BATCHES):
            old = ds == 'LAION' and batch == 10000
            r = archived if old else runs[ds]
            ax = axes[i, j]
            visible = []
            for label, values, color, marker, style in [
                ('Original', selected(r, batch, 'reference'), '#777777', 'x', '--'),
                ('Ours', selected(r, batch), COLORS['Ours'], 'o', '-'),
            ]:
                pts = frontier(values)
                visible += [v['qps'] for v in pts if .85 <= v['recall_at_10'] <= 1]
                ax.plot([v['recall_at_10'] for v in pts], [v['qps'] for v in pts],
                        label=label, color=color, marker=marker, linestyle=style,
                        markersize=4, markerfacecolor='white')
            suffix = ' (round 9)' if old else ''
            ax.set(xlim=(.85, 1), ylim=(0, max(visible)*1.12), xlabel='recall@10', ylabel='QPS',
                   title=f'{ds} 1M, batch={batch}{suffix}')
            ax.yaxis.set_major_formatter(FuncFormatter(lambda x, pos: f'{x/1000:g}k'))
            ax.grid(alpha=.2)
            ax.legend()
    fig.tight_layout()
    fig.savefig(OUT/'QPS_RECALL_BEFORE_AFTER.png', dpi=200)
    plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    for ax, (ds, batch) in zip(axes, [('LAION',1000), ('SIFT',1000), ('SIFT',10000)]):
        run = runs[ds]
        for role, label, color, marker in [('previous','Previous','#777777','x'), ('tile_winner','Candidate','#0072B2','o')]:
            pts = frontier(selected(run, batch, role))
            ax.plot([v['recall_at_10'] for v in pts], [v['qps'] for v in pts], label=label,
                    color=color, marker=marker, markersize=4, markerfacecolor='white')
        ax.set(xlim=(.85,1), ylim=(0,None), xlabel='recall@10', ylabel='QPS', title=f'{ds} 1M, batch={batch}')
        ax.yaxis.set_major_formatter(FuncFormatter(lambda x,pos:f'{x/1000:g}k'))
        ax.grid(alpha=.2); ax.legend()
    fig.tight_layout(); fig.savefig(OUT/'QPS_RECALL_PREVIOUS_CANDIDATE.png',dpi=200); plt.close(fig)
    fig, axes = plt.subplots(3, 2, figsize=(13.2, 11))
    for i, ds in enumerate(DATASETS):
        for j, batch in enumerate(BATCHES):
            ax, visible = axes[i, j], []
            for method in METHODS:
                pts = frontier(data[ds, batch, method])
                visible += [v['qps'] for v in pts if .85 <= v['recall_at_10'] <= 1]
                ax.plot([v['recall_at_10'] for v in pts], [v['qps'] for v in pts], label=method,
                        color=COLORS[method], marker=MARKERS[method], linestyle=LINESTYLES[method],
                        markersize=4.5, markerfacecolor='white', linewidth=1.3)
            ax.set(xlim=(.85, 1), ylim=(min(visible)*.72, max(visible)*1.55), yscale='log',
                   xlabel='recall@10', ylabel='QPS', title=f'{ds} 1M, batch={batch}')
            ax.grid(which='both', alpha=.2)
    handles = [Line2D([0], [0], label=m, color=COLORS[m], linestyle=LINESTYLES[m],
                      marker=MARKERS[m], markerfacecolor='white') for m in METHODS]
    fig.legend(handles=handles, loc='upper center', ncol=5, bbox_to_anchor=(.5, .98), frameon=False)
    fig.suptitle('GPU ANNS similarity-join comparison', y=.999)
    fig.text(.5, .93, 'Ours: LAION small / SIFT round 10; LAION large round 9; T2I round 8; baselines archived',
             ha='center', fontsize=9.5)
    fig.tight_layout(rect=(0, 0, 1, .92))
    fig.savefig(OUT/'QPS_RECALL_5METHODS.png', dpi=220)
    plt.close(fig)
    for name, value in [('SUMMARY', summaries), ('PLOT_SOURCES', sources)]:
        (OUT/f'{name}.json').write_text(json.dumps(value, indent=2)+'\n')
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n')
    with (OUT/'RECALL_TARGETS.csv').open('w') as f:
        writer = csv.DictWriter(f, fieldnames=list(targets[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(targets)
    print(json.dumps(summaries, indent=2))


if __name__ == '__main__':
    main()
