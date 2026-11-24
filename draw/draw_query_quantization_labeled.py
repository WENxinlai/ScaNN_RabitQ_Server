"""Relabel the saved FP16/RaBitQ ablation, without rerunning or modifying results."""
import hashlib
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path('/home/lwx')
RUN = ROOT/'V100/rabitq_comparison/20261124_query_fp16_ablation_v1'
METHODS = {
    'fp16': ('#D55E00', 's', 'ScaNN+FP16 (no quantization)'),
    'quantized': ('#0072B2', 'o', 'ScaNN+RaBitQ'),
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    protected = [p for p in RUN.iterdir() if p.is_file() and not p.name.endswith('_LABELED.png')
                 and p.name != 'LABELED_FIGURE_AUDIT.json']
    before = {p.name: digest(p) for p in protected}
    datasets = {d: json.loads((RUN/(d+'.json')).read_text()) for d in ('SIFT', 'T2I')}
    assert all(r['status'] == 'complete' and len(r['full']) == 100 for r in datasets.values())
    summary = json.loads((RUN/'SUMMARY.json').read_text())
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout='constrained')
    for i, (ds, r) in enumerate(datasets.items()):
        for j, batch in enumerate((1000, 10000)):
            ax = axes[i, j]
            for method, (color, marker, label) in METHODS.items():
                points = sorted([x for x in r['full'] if x['batch'] == batch and x['method'] == method],
                                key=lambda x: x['recall'])
                ax.plot([x['recall'] for x in points], [x['qps'] for x in points],
                        color=color, marker=marker, markerfacecolor='white', markersize=4,
                        linewidth=1.4, label=label)
            ax.set(xlim=(.85, 1), yscale='log', xlabel='recall@10', ylabel='QPS',
                   title=f'{ds} 1M, batch={batch}')
            ax.grid(True, which='both', alpha=.18)
            ax.legend(fontsize=9)
    fig.savefig(RUN/'QPS_RECALL_FP16_VS_RABITQ_LABELED.png', dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout='constrained')
    method_ticks = ['ScaNN+FP16\n(no quantization)', 'ScaNN+RaBitQ']
    for i, (ds, r) in enumerate(datasets.items()):
        for j, batch in enumerate((1000, 10000)):
            c = 48 if ds == 'T2I' else (40 if batch == 1000 else 32)
            diag = next(x for x in r['diagnostics'] if x['batch'] == batch and x['top_c'] == c)
            heights = np.array([np.mean(diag['stages'][m]['groups_s'], axis=0)*1000 for m in METHODS])
            ax = axes[i, j]
            bottom = np.zeros(2)
            for k, name in enumerate(diag['stages']['fp16']['names']):
                ax.bar(method_ticks, heights[:, k], bottom=bottom, label=name)
                bottom += heights[:, k]
            ax.set(title=f'{ds}, batch={batch}, top_c={c}', ylabel='CUDA event interval (ms)')
            ax.grid(axis='y', alpha=.2)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='outside upper center', ncol=4, fontsize=8)
    fig.savefig(RUN/'STAGE_DIAGNOSTICS_LABELED.png', dpi=180)
    plt.close(fig)

    scans = summary['fixed_candidates']
    fig, axes = plt.subplots(1, 2, figsize=(15, 5), width_ratios=(1.65, 1), layout='constrained')
    labels = [f"{s['dataset']}\n{s['batch']}\n{s['top_c']}" for s in scans]
    ratios = [s['fp16_ms']/s['quantized_ms'] for s in scans]
    assert np.allclose(ratios, [s['speedup'] for s in scans], rtol=1e-12)
    bars = axes[0].bar(np.arange(len(scans)), ratios, color=METHODS['fp16'][0])
    axes[0].bar_label(bars, fmt='%.2f', fontsize=8, padding=3)
    axes[0].axhline(1, color='black', linestyle='--', label='1 = equal scan time')
    axes[0].set_xticks(np.arange(len(scans)), labels, fontsize=8)
    axes[0].set(ylim=(0, 1.12), xlabel='Dataset / batch size / top_c',
                ylabel='FP16 scan time / RaBitQ scan time',
                title='Same candidates: below 1 = no quantization is faster')
    axes[0].legend(loc='lower left', fontsize=9)
    for k, method in enumerate(METHODS):
        values = [next(s['total_bytes'] for s in summary['storage']
                       if s['dataset'] == d and s['batch'] == 1000 and s['method'] == method)/2**20
                  for d in datasets]
        axes[1].bar(np.arange(2)+(k-.5)*.35, values, width=.35,
                    color=METHODS[method][0], label=METHODS[method][2])
    axes[1].set_xticks(range(2), list(datasets))
    axes[1].set(ylabel='MiB (actual index data)', title='Resident index storage')
    axes[1].legend(fontsize=9)
    fig.savefig(RUN/'SCAN_AND_STORAGE_LABELED.png', dpi=180)
    plt.close(fig)
    assert before == {p.name: digest(p) for p in protected}, 'Historical artifacts changed'
    audit = dict(status='passed', labels={m: v[2] for m, v in METHODS.items()},
                 source_sha256=digest(Path(__file__)), preserved_sha256=before,
                 new_figures={p.name: digest(p) for p in RUN.glob('*_LABELED.png')},
                 note='Same saved points, stage values and storage; no new performance measurements.')
    (RUN/'LABELED_FIGURE_AUDIT.json').write_text(json.dumps(audit, indent=2, ensure_ascii=False)+'\n')


if __name__ == '__main__':
    main()
