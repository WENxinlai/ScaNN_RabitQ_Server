"""Layout transfer report: measured curves only, per-panel source provenance."""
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

OUT = ROOT/'V100/query_optimization/20261011_transfer'


def read(path):
    return json.loads(path.read_text())


def selected(run, batch, role='final_variant'):
    variant = 'reference' if role == 'reference' else run['selections'][str(batch)][role]
    return [v for v in run['full'] if v['batch_size'] == batch and v['variant'] == variant]


def main():
    runs = {ds: read(OUT/f'{ds}.json') for ds in ['LAION', 'SIFT']}
    assert all(r['status'] == 'complete' and r['same_index_as_p0'] for r in runs.values())
    archived_path = ROOT/'V100/query_optimization/20261011_layout/LAION.json'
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
                else:
                    path = source_path(ds, method)
                    values = [v for v in rows_for(read(path), method) if v['batch_size'] == batch]
                    provenance = dict(measured_this_round=False)
                data[ds, batch, method] = values
                sources[f'{ds}/{batch}/{method}'] = dict(path=str(path.relative_to(ROOT)),
                                                       sha256=sha256(path), **provenance)

    lines = ['# 第七轮：LAION小batch与SIFT共享布局迁移验证', '',
             '2026-10-11用户确认先测试LAION 1M/batch1000、SIFT 1M/batch1000及10000；T2I暂缓。'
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
              '结论：SIFT两个batch通过接纳，LAION小batch保留v3。SIFT沿用同一v6实现，根据batch采用不同query tile；'
              '尚未将这些实验配置设为默认自动分派。LAION小batch候选虽然中位加速6.55%，'
              '但top_c=8–64中的14档回退，最差9.35%；其中5档Recall处于0.85–0.886，不能仅裁掉显示区间以外点来宣称无回退。', '',
              '## 消融结果', '',
              '| 场景 | 候选 | 三预算最小倍率 | 几何均值 |', '|---|---|---:|---:|']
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
              '- 本轮复用已验证且SHA一致的v6 CUDA；小规模context集成检查与memcheck补充覆盖128/512维。'
              '百万规模所有被测候选对照原版ID/分数/Recall，无新增搜索预算；完整审计见VALIDATION.json。',
              '- 三个场景均保持已有context；缓存只含索引静态元数据，不含query答案或路由结果。'
              '构建/加载准备时间如下，不算免费加速；本轮未进行三次fresh build。']
    for ds, r in runs.items():
        prep = r['static_context_preparation']
        lines.append(f"- {ds}：context {prep['allocated_bytes']/2**20:.3f}MiB，准备{prep['seconds']*1000:.3f}ms；"
                     f"消融{len(r['ablation'])}条，全预算{len(r['full'])}条，反序复核{len(r.get('rechecks', []))}组。")
    lines += ['- 原版及各轮CUDA完整保留、默认reference不变。本轮仅验证现有布局迁移，未实现新D128布局或稀疏任务算法。',
              '- 原版/最终图的LAION大batch沿用第六轮；五方法图的T2I和全部baseline沿用历史。'
              '每个panel/method的文件SHA与最终配置见PLOT_SOURCES.json；历史图不覆盖，仅PNG。', '',
              '## 下一步', '',
              'SIFT两个batch已接纳v6；LAION小batch继续保留v3。'
              'LAION小batch候选块复用、SIFT稀疏任务组织仍是待验证方向。T2I按用户最新选择暂缓，未宣称已测。']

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
            suffix = ' (round 6)' if old else ''
            ax.set(xlim=(.85, 1), ylim=(0, max(visible)*1.12), xlabel='recall@10', ylabel='QPS',
                   title=f'{ds} 1M, batch={batch}{suffix}')
            ax.yaxis.set_major_formatter(FuncFormatter(lambda x, pos: f'{x/1000:g}k'))
            ax.grid(alpha=.2)
            ax.legend()
    fig.tight_layout()
    fig.savefig(OUT/'QPS_RECALL_BEFORE_AFTER.png', dpi=200)
    plt.close(fig)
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
    fig.text(.5, .93, 'Ours: LAION small batch / SIFT round 7; LAION large batch round 6; T2I / baselines archived',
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
