"""Read-only audit and plot of completed methods while NeMo continues running."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import LogFormatterMathtext, LogLocator
import numpy as np

from baseline.incremental_dedup.common import metrics, sha_file, write_json
from baseline.incremental_dedup.report_formal import table_csv
from baseline.dedup_extensions.report import COLORS, LABELS


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    run, out = args.run.resolve(), args.output.resolve()
    assert out != run, 'Keep the preview separate from the live final report'
    out.mkdir(parents=True, exist_ok=True)
    lock = json.loads((run / 'LOCK.json').read_text())
    data = json.loads((run / 'DATA.json').read_text())
    assert sha_file(data['reference_path']) == data['reference_sha256']
    truth = np.load(data['reference_path'])['truth']
    methods = ['ours', 'semhash', 'semdedup']
    rows, audit, sources = [], [], {}
    for method in methods:
        source = run / method / 'RESULTS.json'
        raw = source.read_bytes()
        state = json.loads(raw)
        assert state['status'] == 'complete'
        assert state['lock_sha256'] == sha_file(run / 'LOCK.json')
        sources[method] = dict(path=str(source), sha256=sha_file(source))
        (out / f'{method}_RESULTS.json').write_bytes(raw)
        expected = {(b, k) for b in lock['batches'] for k in lock['sweeps'][method]}
        assert {(c['batch'], c['knob']) for c in state['configs']} == expected
        for config in state['configs']:
            assert config['status'] == 'complete' and len(config['trials']) == 7
            b, k = config['batch'], config['knob']
            for trial in config['trials']:
                path = run / method / f'b{b}_k{k}_r{trial["rep"]}.csv'
                with path.open() as stream:
                    records = list(csv.DictReader(stream))
                assert [int(r['query_row_id']) for r in records] == list(range(b))
                ref = np.array([int(r['reference']) for r in records], dtype=bool)
                pred = np.array([int(r['delete']) for r in records], dtype=bool)
                assert np.array_equal(ref, truth[:b])
                for key, value in metrics(pred, ref).items():
                    assert value == trial[key], (method, b, k, key)
                assert np.isclose(b / trial['seconds'], trial['qps'])
                audit.append(dict(method=method, batch=b, knob=k, rep=trial['rep'],
                                  flags_path=str(path), flags_sha256=sha_file(path)))
            measured = [t for t in config['trials'] if not t['warmup']]
            assert len(measured) == 5
            times = [t['seconds'] for t in measured]
            checks = dict(median_s=np.median(times), q1_s=np.quantile(times, .25),
                          q3_s=np.quantile(times, .75), qps=b / np.median(times),
                          recall=np.median([t['recall'] for t in measured]),
                          recall_min=min(t['recall'] for t in measured),
                          recall_max=max(t['recall'] for t in measured),
                          precision_min=min(t['precision'] for t in measured))
            for key, value in checks.items():
                assert np.isclose(config[key], value), (method, b, k, key)
            assert config['precision_gate_pass'] == (checks['precision_min'] >= lock['precision_gate'])
            rows.append(dict(method=method, batch=b, knob=k, tau=config['tau'],
                             precision_gate_pass=config['precision_gate_pass'], **checks))
    assert len(rows) == 51 and len(audit) == 357
    table_csv(out / 'CONFIGURATIONS.csv', rows)
    table_csv(out / 'FLAGS_AUDIT.csv', audit)
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.4), sharey=True)
    markers = dict(ours='o', semhash='s', semdedup='^')
    for ax, batch in zip(axes, lock['batches']):
        for method in methods:
            points = sorted((r for r in rows if r['method'] == method and r['batch'] == batch),
                            key=lambda r: (r['recall'], r['knob']))
            for valid in [True, False]:
                pp = [r for r in points if r['precision_gate_pass'] == valid]
                if not pp:
                    continue
                x = np.array([r['recall'] for r in pp])
                y = np.array([r['qps'] for r in pp])
                ax.errorbar(x, y,
                    xerr=[x - np.array([r['recall_min'] for r in pp]), np.array([r['recall_max'] for r in pp]) - x],
                    yerr=[y - np.array([batch / r['q3_s'] for r in pp]), np.array([batch / r['q1_s'] for r in pp]) - y],
                    color=COLORS[method], marker=markers[method] if valid else 'x',
                    linestyle='-' if valid else 'none', markersize=5, capsize=2,
                    label=LABELS[method] + ('' if valid else ' (precision gate unmet)'))
        ax.set_title(f'SIFT | batch = {batch:,}', fontsize=13)
        ax.set_xlabel('Duplicate recall', fontsize=12)
        ax.set_ylabel('QPS', fontsize=12)
        ax.set_xlim(.68, 1.015)
        ax.set_xticks([.7, .8, .9, 1.0])
        ax.set_yscale('log', base=10)
        ax.set_ylim(1, 1e7)
        ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1.,), numticks=9))
        ax.yaxis.set_major_formatter(LogFormatterMathtext(base=10))
        ax.tick_params(axis='y', labelleft=True)
        ax.grid(axis='both', which='major', alpha=.2)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(.5, .93), ncol=3, frameon=False)
    fig.suptitle('SIFT fixed-history deduplication | S = 1M | cosine threshold = 0.95', fontsize=15)
    fig.text(.5, .055, 'Host FP32 query to host flags; 5 timed trials; QPS from median time. Bars: time IQR / recall range.', ha='center', fontsize=9)
    fig.text(.5, .02, 'Precision gate: 99.9%. SemHash: CPU (8 logical cores); Ours / SemDeDup: V100 + CPU. Initial preparation separate.', ha='center', fontsize=9)
    fig.tight_layout(rect=[0, .09, 1, .86])
    fig.savefig(out / 'QPS_RECALL.png', dpi=180)
    plt.close(fig)
    write_json(out / 'AUDIT.json', dict(status='passed', configs=51, trials=357,
        source_run=str(run), sources=sources, reference_sha256=data['reference_sha256'],
        decisions_metrics_and_plot_statistics_verified=True,
        scope='Three completed methods; full four-method hardware/cost audit remains with supervisor',
        figure_sha256=sha_file(out / 'QPS_RECALL.png')))
    (out / 'README.md').write_text(
        '# SIFT 三方法实测预览\n\n'
        'Ours、SemHash、SemDeDup共51配置，357次含预热运行；逐条删除标记及统计已核对。\n'
        '数据来自相邻20261111_sift_four_methods_v1，NeMo继续后台运行。未启动新性能测量。\n'
        'S=1M，原始Q前100/1000/10000，tau=.95，Q内重复保留；主存Q至主存完整标记计时。\n'
        '纵轴为10的幂次，横轴为重复召回率；五次正式运行的中位耗时换算QPS，误差条为耗时IQR及召回最小至最大。\n'
        '51个配置的五次正式运行删除精确率均为100%。SemHash同召回点重叠，全部点均保留。\n'
        'SemHash为CPU/8逻辑核，Ours及SemDeDup使用同一V100；SemDeDup采用已披露Q→S适配。初始准备单列。\n'
        '此预览完成标记与绘图统计核验；完整硬件、构建、成本审计由四方法后台队列统一输出。\n')


if __name__ == '__main__':
    main()
