"""Publication-style five-method QPS--Recall figure.

The existing five-method figure is preserved. This variant uses a log-QPS axis,
method-specific markers/linestyles, a shared top legend, and measured Pareto
points only, following common ANN paper plotting conventions.
"""
from pathlib import Path
import hashlib
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import LogLocator, LogFormatterMathtext

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'V100' / 'anns_five_method_summary'
DATASETS = ('SIFT', 'T2I', 'LAION')
BATCHES = (1000, 10000)
METHODS = ('Ours', 'CAGRA', 'GGNN', 'GANNS', 'BANG')
COLORS = {
    'Ours': '#0072B2',
    'CAGRA': '#D55E00',
    'GGNN': '#009E73',
    'GANNS': '#CC79A7',
    'BANG': '#E69F00',
}
MARKERS = {'Ours': 'o', 'CAGRA': 's', 'GGNN': '^', 'GANNS': 'D', 'BANG': 'X'}
LINESTYLES = {'Ours': '-', 'CAGRA': '--', 'GGNN': '-.', 'GANNS': ':', 'BANG': (0, (5, 1))}

def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()

def source_path(dataset, method):
    if method == 'Ours':
        return ROOT / 'V100/index_build_optimization/20260922' / f'{dataset}.json'
    if method == 'GANNS':
        if dataset in ('T2I', 'LAION'):
            return ROOT / 'V100/anns_ganns_expanded' / f'{dataset}.json'
        return ROOT / 'V100/anns_ganns' / f'{dataset}.json'
    if method == 'BANG':
        if dataset == 'SIFT':
            return ROOT / 'V100/anns_bang_complete/SIFT_pq100_Lbuild200_R64/SIFT_COMPLETE.json'
        if dataset == 'T2I':
            return ROOT / 'V100/anns_bang_complete/T2I.json'
        return ROOT / 'V100/anns_bang_high_quality/LAION_pq256_Lbuild200_R64/RESULT.json'
    if dataset == 'LAION':
        return ROOT / 'V100/anns_confirmed/LAION/run_20260914_recovery' / f'{method.lower()}.json'
    return ROOT / 'V100/anns_confirmed' / dataset / f'{method.lower()}_repeat.json'

def rows_for(data, method):
    return data['methods']['cuda_cached_fused']['measurements'] if method == 'Ours' else data['measurements']

def frontier(rows):
    valid = [r for r in rows if r.get('valid', True) and r.get('qps', 0) > 0]
    out, best = [], -1.0
    for row in sorted(valid, key=lambda r: (r['recall_at_10'], r['qps']), reverse=True):
        if row['qps'] > best:
            out.append(row); best = row['qps']
    return list(reversed(out))

def main():
    scan = ROOT / "V100/query_optimization/20261008_scan"
    first = json.loads((scan / "LAION.json").read_text())
    large = json.loads((scan / "LAION_B10000_SPLIT.json").read_text())
    assert first["status"] == large["status"] == "complete"
    assert first["index_fingerprints"] == large["index_fingerprints"]
    optimized = [r for r in first["full"] if r["batch_size"] == 1000 and r["variant"] == "scan_split_d128"] + [r for r in large["measurements"] if r["variant"] == "scan_split"]
    assert len(optimized) == 88 and all(r["ids_equal"] and r["scores_equal"] for r in optimized)
    runs, sources = {}, {}
    for dataset in DATASETS:
        runs[dataset], sources[dataset] = {}, {}
        for method in METHODS:
            path = source_path(dataset, method)
            data = json.loads(path.read_text())
            runs[dataset][method] = rows_for(data, method)
            sources[dataset][method] = {'path': str(path.relative_to(ROOT)), 'sha256': sha256(path)}

    runs['LAION']['Ours'] = optimized
    sources['LAION']['Ours'] = {
        'scope': 'LAION only: new paired measurements; all other curves historical',
        'batch1000': {'path': str((scan/'LAION.json').relative_to(ROOT)), 'sha256': sha256(scan/'LAION.json'), 'variant': 'scan_split_d128'},
        'batch10000': {'path': str((scan/'LAION_B10000_SPLIT.json').relative_to(ROOT)), 'sha256': sha256(scan/'LAION_B10000_SPLIT.json'), 'variant': 'scan_split'},
        'index_fingerprints': first['index_fingerprints'],
    }
    plt.rcParams.update({'font.size': 10, 'axes.titlesize': 12, 'axes.labelsize': 11,
                         'xtick.labelsize': 9, 'ytick.labelsize': 9})
    fig, axes = plt.subplots(3, 2, figsize=(13.2, 11.0), sharex=False, squeeze=False)
    for i, dataset in enumerate(DATASETS):
        for j, batch in enumerate(BATCHES):
            ax = axes[i][j]
            ymax, ymin = 0.0, float('inf')
            for method in METHODS:
                points = frontier([r for r in runs[dataset][method] if r.get('batch_size') == batch])
                xs = [r['recall_at_10'] for r in points]
                ys = [r['qps'] for r in points]
                visible = [r['qps'] for r in points if .85 <= r['recall_at_10'] <= 1.0]
                assert visible, (dataset, method, batch)
                ymin = min(ymin, min(visible)); ymax = max(ymax, max(visible))
                ax.plot(xs, ys, color=COLORS[method], linestyle=LINESTYLES[method],
                        marker=MARKERS[method], markersize=4.8, linewidth=1.35,
                        markerfacecolor='white', markeredgewidth=1.15,
                        markeredgecolor=COLORS[method], label=method, zorder=3)
            ax.set_title(f'{dataset} 1M, batch={batch}')
            ax.set_xlabel('recall@10')
            ax.set_ylabel('QPS')
            ax.set_xlim(0.85, 1.0)
            ax.set_ylim(max(1.0, ymin * 0.72), ymax * 1.55)
            ax.set_yscale('log')
            ax.yaxis.set_major_locator(LogLocator(base=10))
            ax.yaxis.set_minor_locator(LogLocator(base=10, subs=tuple(range(2, 10))))
            ax.yaxis.set_major_formatter(LogFormatterMathtext(base=10))
            ax.grid(which='major', color='#b0b0b0', linewidth=0.65, alpha=0.45)
            ax.grid(which='minor', color='#d0d0d0', linewidth=0.4, alpha=0.25)
            ax.tick_params(which='both', direction='in')
            for spine in ax.spines.values(): spine.set_linewidth(0.8)
    handles = [Line2D([0], [0], color=COLORS[m], linestyle=LINESTYLES[m], marker=MARKERS[m],
                      markersize=6, markerfacecolor='white', markeredgewidth=1.2,
                      markeredgecolor=COLORS[m], linewidth=1.5, label=m) for m in METHODS]
    fig.legend(handles=handles, labels=METHODS, loc='upper center', ncol=5,
               bbox_to_anchor=(0.5, 0.985), frameon=False, columnspacing=1.5,
               handlelength=2.4, handletextpad=0.5)
    fig.suptitle('GPU ANNS similarity-join comparison', y=0.999, fontsize=14)
    fig.text(0.5, 0.935, 'LAION Ours optimized; SIFT/T2I and other methods use historical measurements', ha='center', fontsize=10)
    fig.tight_layout(rect=(0.02, 0.02, 0.98, 0.93), h_pad=1.6, w_pad=1.8)
    out = OUT / 'QPS_RECALL_5METHODS_QUERY_OPTIMIZED.png'
    fig.savefig(out, dpi=240, bbox_inches='tight')
    plt.close(fig)
    (OUT / 'QUERY_OPTIMIZED_SOURCES.json').write_text(json.dumps(sources, indent=2) + '\n')
    print(out)

if __name__ == '__main__': main()
