"""T2I query validation and updated three-dataset curves; no invented points."""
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
from draw_query_round7 import read, selected

OUT = ROOT/'V100/query_optimization/20261011_t2i'


def main():
    run = read(OUT/'T2I.json')
    assert run['status'] == 'complete' and run['same_index_as_p0']
    sources, data, ours_runs = {}, {}, {}
    for ds in DATASETS:
        for batch in BATCHES:
            for method in METHODS:
                if method == 'Ours':
                    if ds == 'T2I':
                        path = OUT/'T2I.json'
                    elif ds == 'LAION' and batch == 10000:
                        path = ROOT/'V100/query_optimization/20261011_layout/LAION.json'
                    else:
                        path = ROOT/f'V100/query_optimization/20261011_transfer/{ds}.json'
                    r = read(path)
                    values = selected(r, batch)
                    ours_runs[ds, batch] = r
                    meta = dict(variant=r['selections'][str(batch)]['final_variant'],
                                cached=r['selections'][str(batch)]['cached'])
                else:
                    path = source_path(ds, method)
                    values = [v for v in rows_for(read(path), method) if v['batch_size'] == batch]
                    meta = {}
                data[ds, batch, method] = values
                sources[f'{ds}/{batch}/{method}'] = dict(path=str(path.relative_to(ROOT)), sha256=sha256(path),
                                                       measured_this_round=ds == 'T2I' and method == 'Ours', **meta)

    summaries, targets = {}, []
    lines = ['# 第八轮：T2I最新版查询验证', '',
             'T2I 1M×200、量化补齐256维；独立query前1000/10000、cosine精确GT/k10，单V100、同一索引。'
             '原版、v5 q64与四个v6候选均不使用context。其他数据集及baseline本轮未重测。', '',
             '预热2次＋3×3；预处理cast/pad/rotation均值＋完整pipeline均值，含任务准备、扫描与最终GPU top-k；'
             '排除IO、归一化、H2D/D2H、GT、JIT和build。没有新增静态缓存，不报告三次fresh build结果。', '',
             '## 完整预算结果', '',
             '| Batch | 胜出候选 | 候选/原版最小–最大倍率 | 中位倍率 | 回退点数 | 接纳 | 最终配置 |',
             '|---|---|---:|---:|---:|---|---|']
    for batch in BATCHES:
        s = run['selections'][str(batch)]
        refs = {v['top_c']: v for v in selected(run, batch, 'reference')}
        v5 = {v['top_c']: v for v in run['full'] if v['batch_size'] == batch and v['variant'] == 'scan_v5_q64_warp'}
        candidate = selected(run, batch, 'tile_winner')
        final = selected(run, batch)
        ratios = [v['qps']/refs[v['top_c']]['qps'] for v in candidate]
        regressions = [v['top_c'] for v in candidate if v['qps'] < refs[v['top_c']]['qps']]
        summaries[str(batch)] = dict(selection=s, budget_count=len(refs), candidate_min=min(ratios),
                                    candidate_max=max(ratios), candidate_median=st.median(ratios),
                                    regressions=regressions,
                                    final_vs_v5_median=st.median(v['qps']/v5[v['top_c']]['qps'] for v in final),
                                    max_recall=max(v['recall_at_10'] for v in final))
        lines.append(f"| {batch} | {s['tile_winner']} | {min(ratios):.4f}–{max(ratios):.4f}× | "
                     f"{st.median(ratios):.4f}× | {len(regressions)} | {s['accepted']} | {s['final_variant']} |")
        for target in [.9, .95, .98]:
            row = dict(batch=batch, target=target)
            for name, values in [('reference', refs.values()), ('v5', v5.values()),
                                 ('final', final), ('cagra', data['T2I', batch, 'CAGRA'])]:
                best = max((v for v in values if v['recall_at_10'] >= target), key=lambda v: v['qps'])
                row[name+'_qps'], row[name+'_recall'] = best['qps'], best['recall_at_10']
            targets.append(row)
    lines += ['', '倍率包含显示区间外的全部历史预算。T2I当前接纳基线为原版，v5只是首次迁移的对照；'
              '相对原版收益包含此前各轮累积优化，不能全部归因于v6布局。'
              '每batch固定一个配置绘制整条曲线，全预算无回退才接纳。', '',
              '两个batch均接纳scan_v6_q32_alias（无context）。全预算相对原版中位2.207×/2.721×；'
              '相对本轮v5 q64对照的中位倍率为1.668×/1.685×。Recall上限仍为.98900/.98796，未提升至.99。', '',
              '## 消融', '', '| Batch | 候选 | 三预算最小倍率 | 几何均值 |', '|---|---|---:|---:|']
    for batch, s in run['selections'].items():
        for variant, score in s['ablation_vs_previous'].items():
            lines.append(f"| {batch} | {variant} | {score['min']:.4f}× | {score['geomean']:.4f}× |")
    lines += ['', '## Recall门槛对照', '',
              '达到门槛的最快实测点，双方实际Recall可能不同，CAGRA为历史数据，不能等同严格等Recall同场胜出。', '',
              '| Batch | 门槛 | 原版QPS | v5对照QPS | 最终QPS | 历史CAGRA QPS | 最终Recall | CAGRA Recall |',
              '|---|---:|---:|---:|---:|---:|---:|---:|']
    for v in targets:
        lines.append(f"| {v['batch']} | {v['target']:.2f} | {v['reference_qps']/1000:.1f}k | {v['v5_qps']/1000:.1f}k | "
                     f"{v['final_qps']/1000:.1f}k | {v['cagra_qps']/1000:.1f}k | "
                     f"{v['final_recall']:.5f} | {v['cagra_recall']:.5f} |")
    lines += ['', '## 验证与产物', '',
              f"- 消融{len(run['ablation'])}条，全预算{len(run['full'])}条，反序复核{len(run.get('rechecks', []))}组；"
              '全部原始计时保留并合并，GPU监测留档。七张量索引指纹与P0一致，输出ID/分数/Recall逐点一致。',
              '- CUDA实现未修改，复用源码SHA一致的366项正确性/memcheck与75项racecheck/synccheck证据（含D256）；'
              '最终计时、选择规则、GT/输入/索引/源码与绘图来源审计见VALIDATION.json。',
              '- 原版/最终两线图含三个数据集，T2I本轮实测，LAION/SIFT沿用已接纳第六/七轮，标题标明。'
              '五方法汇总沿用所有baseline历史结果，PLOT_SOURCES.json逐panel记录文件与SHA。',
              '- 原版及所有实验后端保留，默认reference不变，接纳配置显式启用；不扩展搜索预算或修改量化精度。']

    fig, axes = plt.subplots(3, 2, figsize=(13.2, 11))
    for i, ds in enumerate(DATASETS):
        for j, batch in enumerate(BATCHES):
            r, ax = ours_runs[ds, batch], axes[i, j]
            visible = []
            for label, values, color, marker, style in [
                ('Original', selected(r, batch, 'reference'), '#777777', 'x', '--'),
                ('Ours', selected(r, batch), COLORS['Ours'], 'o', '-'),
            ]:
                pts = frontier(values)
                visible += [v['qps'] for v in pts if .85 <= v['recall_at_10'] <= 1]
                # Include the left endpoint of the segment crossing x=.85 so
                # the existing measured line is not clipped by the y limit.
                left = [v for v in pts if v['recall_at_10'] < .85]
                if left:
                    visible.append(left[-1]['qps'])
                ax.plot([v['recall_at_10'] for v in pts], [v['qps'] for v in pts], label=label,
                        color=color, marker=marker, linestyle=style, markersize=4, markerfacecolor='white')
            suffix = '' if ds == 'T2I' else ' (archived)'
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
    fig.text(.5, .93, 'Ours: T2I round 8, LAION / SIFT accepted rounds 6–7; baselines archived', ha='center', fontsize=10)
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
