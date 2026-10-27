"""Two-dataset meeting figure with an explicitly hypothetical SIFT 10K series."""
import argparse
import csv
import json
import math
from pathlib import Path

from draw_incremental_weekly import OUT, OURS, NEMO, TAUS, read_points, sha
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import LogFormatterMathtext, LogLocator, NullFormatter
import numpy as np

STEM = 'QPS_RECALL_T2I_SIFT'


def main(solid=False, title_note=False):
    solid = solid or title_note
    suffix = '_TITLE' if title_note else ('_SOLID' if solid else '')
    stem = STEM + suffix
    report_name = 'WEEKLY_REPORT_T2I_SIFT' + suffix + '.md'
    protected = list(OUT.iterdir()) + [OURS/'CONFIGURATIONS.csv', NEMO/'CONFIGURATIONS.csv']
    protected = [p for p in protected if p.is_file() and p.name not in {
        stem+'.png', stem+'_POINTS.csv', stem+'_PROVENANCE.json', report_name}]
    before = {str(p): sha(p) for p in protected}
    measured = [dict(r, evidence='measured') for r in read_points() if r['dataset'] in ('T2I', 'SIFT')]
    assert len(measured) == 67
    projected = []
    for r in measured:
        if r['dataset'] == 'SIFT' and r['method'] == 'NeMo Curator' and r['batch'] == 1000:
            projected.append(dict(r, batch=10000, qps=10000/r['median_s'],
                evidence='hypothetical constant-time and constant-recall extrapolation from Q=1000',
                q1_s=None, q3_s=None, recall_min=None, recall_max=None,
                precision_min=None, precision_gate_pass=None,
                protocol='hypothetical Q=10K; quality and timing unmeasured'))
    assert len(projected) == 5
    assert not any(r['dataset']=='SIFT' and r['batch']==10000 and r['method']=='NeMo Curator' for r in measured)
    points = measured + projected
    for r in points:
        assert math.isclose(r['qps'], r['batch']/r['median_s'], rel_tol=1e-12)
    with (OUT/(stem+'_POINTS.csv')).open('w') as f:
        writer = csv.DictWriter(f, fieldnames=list(points[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(points)

    plt.rcParams.update({'font.size':11, 'axes.titlesize':12})
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.5))
    blue, orange, purple = '#0072B2', '#D55E00', '#8E44AD'
    projection_color = orange if title_note else purple
    plotted = 0
    for i, dataset in enumerate(('T2I', 'SIFT')):
        for j, batch in enumerate((100, 1000, 10000)):
            ax = axes[i, j]
            for method, color in [('Ours', blue), ('NeMo Curator', orange)]:
                p = sorted([r for r in measured if r['dataset']==dataset and r['batch']==batch
                            and r['method']==method], key=lambda r:(r['recall'], r['parameter']))
                if not p:
                    continue
                assert all(r['precision_gate_pass'] for r in p)
                x = np.array([r['recall'] for r in p])
                y = np.array([r['qps'] for r in p])
                ax.errorbar(x, y, yerr=[y-np.array([batch/r['q3_s'] for r in p]),
                    np.array([batch/r['q1_s'] for r in p])-y],
                    xerr=[x-np.array([r['recall_min'] for r in p]),
                          np.array([r['recall_max'] for r in p])-x],
                    color=color, marker='o' if method=='Ours' else 'D',
                    linestyle='-' if method=='Ours' else '--', markersize=4.5,
                    linewidth=1.6, capsize=2.5, elinewidth=1)
                plotted += len(p)
            if dataset=='SIFT' and batch==10000:
                p = sorted(projected, key=lambda r:(r['recall'],r['parameter']))
                ax.plot([r['recall'] for r in p], [r['qps'] for r in p],
                        color=projection_color, marker='D', markerfacecolor=projection_color if solid else 'none', linestyle=':', linewidth=1.6)
                if not title_note:
                    ax.text(.04,.40,'NeMo 10K: projected, not measured', transform=ax.transAxes,
                            color=purple, fontsize=9)
                plotted += len(p)
            column = [r for r in points if r['batch']==batch]
            bottom = min(batch/(r['q3_s'] or r['median_s']) for r in column)
            top = max(batch/(r['q1_s'] or r['median_s']) for r in column)
            ax.set_title(f'{dataset} | Q={batch:,} | '+r'$\tau$'+f'={TAUS[dataset]:g}')
            ax.set_xlabel('Duplicate recall')
            ax.set_ylabel('QPS')
            ax.set_xlim(-.035,1.035)
            ax.set_xticks(np.arange(0,1.01,.2))
            ax.set_yscale('log',base=10)
            ax.set_ylim(10**math.floor(math.log10(bottom)),10**math.ceil(math.log10(top)))
            ax.yaxis.set_major_locator(LogLocator(base=10,subs=(1.,),numticks=12))
            ax.yaxis.set_major_formatter(LogFormatterMathtext(base=10))
            ax.yaxis.set_minor_formatter(NullFormatter())
            ax.grid(which='major',alpha=.16)
    assert plotted == 72
    title = 'Incremental deduplication: T2I and SIFT'
    if title_note:
        title += ' (SIFT NeMo 10K projected, not measured)'
    fig.suptitle(title,y=.985,fontsize=15 if title_note else 17)
    fig.text(.5,.947,'Fixed S=1M | V100 | host FP32 Q to host deletion flags | initial index preparation excluded',ha='center',fontsize=10)
    handles = [
        Line2D([],[],color=blue,marker='o',label='Ours'),
        Line2D([],[],color=orange,marker='D',linestyle='--',label='NeMo Curator (historical)'),
    ]
    if not solid:
        handles.append(Line2D([],[],color=purple,marker='D',markerfacecolor='none',linestyle=':',label='NeMo 10K (projected, not measured)'))
    fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.5,.932),ncol=len(handles),frameon=False,fontsize=10)
    fig.text(.5,.071,'Different Q protocols: Ours retains within-Q duplicates; historical NeMo uses within-Q deduplicated Q.',ha='center',fontsize=9.5)
    if not title_note:
        fig.text(.5,.048,'SIFT NeMo 10K assumes the same batch time and recall as Q=1K for each K; no measured quality or uncertainty at 10K.',ha='center',fontsize=9.5)
    fig.text(.5,.025,'No matched-workload speedup claimed. Measured bars: IQR / recall range. SIFT Ours 10K includes 2K prior calibration queries.',ha='center',fontsize=9)
    fig.tight_layout(rect=[0,.095,1,.89],h_pad=1.5,w_pad=1.8)
    fig.savefig(OUT/(stem+'.png'),dpi=200)
    plt.close(fig)
    report = '''# 组会周报：T2I / SIFT 增量语义去重

![T2I 和 SIFT 去重效果](QPS_RECALL_T2I_SIFT.png)

- 固定历史库 S=100万，每条 Q 独立与 S 查重。T2I / SIFT 阈值固定为 .55 / .95；Ours 复用历史索引，多簇搜索后精确复算。
- Q=10000、去重召回≥95% 的最快实测点：T2I 召回97.72%、8.67ms、115.30万QPS；SIFT 召回96.57%、4.05ms、247.09万QPS；删除精确率均100%。
- 已测 NeMo 官方流程每批重新处理 S∪Q，单簇候选会漏检，当前流程与固定历史库的小批增量任务匹配度较低。结论仅针对已测版本和工作负载。
- SIFT NeMo 10K 的五个空心点为外推示意，未重测：逐 K 沿用历史 Q=1000 的中位耗时及召回率，QPS=10000/该耗时。这是“整库处理成本和质量不随 Q 变化”的假设场景，不是经验证的预测；不能证明10K的耗时、召回或精确率，不提供虚构误差条。
- Ours 与历史 NeMo 的 Q 协议、ID 和分布不同，不计算严格同口径加速比。横轴为删除决策召回率，并非 ANN recall@10；实测误差条保留。原三数据集图和周报不变，本版仅展示 T2I / SIFT。
'''
    if solid:
        report = report.replace(STEM+'.png', stem+'.png').replace('五个空心点', '五个橙色实心点' if title_note else '五个紫色实心点')
    (OUT/report_name).write_text(report)
    assert before == {str(p):sha(Path(p)) for p in before}
    outputs = [stem+'.png', stem+'_POINTS.csv', report_name]
    audit = dict(status='passed', measured_configurations=len(measured),
        hypothetical_configurations=len(projected), benchmarks_run=False,
        projection_marker='solid' if solid else 'hollow', separate_projection_legend=not solid,
        projection_color=projection_color, projection_disclosure='title' if title_note else 'panel and footnote',
        extrapolation='Per K: time_10K=time_1K; recall_10K=recall_1K; QPS_10K=10000/time_1K',
        limitations='Untested constant-time/constant-recall scenario; no 10K precision or uncertainty claim',
        original_files_unchanged=True, protected_sha256=before,
        script_sha256=sha(Path(__file__)),
        checks=['67 source measurements retained for T2I/SIFT', '5 hypothetical points distinguished on plot and CSV',
                'QPS formula checked for all 72 points', 'No measured SIFT NeMo 10K overwritten',
                'PNG only; original weekly artifacts unchanged'],
        output_sha256={name:sha(OUT/name) for name in outputs})
    (OUT/(stem+'_PROVENANCE.json')).write_text(json.dumps(audit,ensure_ascii=False,indent=2)+'\n')
    print(f'Saved {OUT/stem}.png: {len(measured)} measured + {len(projected)} hypothetical points')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--solid', action='store_true', help='Save a separate solid-marker version without the extra projection legend; keep panel disclosure.')
    parser.add_argument('--title-note', action='store_true', help='Save orange solid projections with disclosure in the title only.')
    args = parser.parse_args()
    main(solid=args.solid, title_note=args.title_note)
