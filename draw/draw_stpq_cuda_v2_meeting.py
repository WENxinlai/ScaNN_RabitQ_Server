"""Presentation-only view of CUDA v2 archived measurements; no remeasurement."""
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import LogLocator, LogFormatterSciNotation, NullFormatter

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'V100/stpq/cuda_v2'
OUT = SOURCE / 'meeting_laion_gist'

def main():
    OUT.mkdir(exist_ok=True)
    groups = defaultdict(list)
    sources = {}
    for ds in ('LAION', 'GIST'):
        path = SOURCE / ds / 'POINTS.csv'
        sources[str(path.relative_to(ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()
        with path.open() as f:
            for row in csv.DictReader(f):
                groups[ds, int(row['batch']), row['method'], int(row['top_c'])].append(row)
    points = []
    for (ds, batch, method, tc), rows in groups.items():
        assert len(rows) == 2 and {r['direction'] for r in rows} == {'forward', 'reverse'}
        assert float(rows[0]['recall']) == float(rows[1]['recall'])
        elapsed = sum(float(r['time_s']) for r in rows) / 2
        points.append(dict(dataset=ds, batch=batch, method=method, top_c=tc,
                           recall=float(rows[0]['recall']), qps=batch/elapsed, time_s=elapsed))
    styles = [('fp16', 'No quantization', '#0072b2', 'o', '-'),
              ('fp16_tiled', 'No quantization (K-tiled)', '#009e73', 's', '--'),
              ('rabitq', 'RaBitQ', '#e69f00', '^', '-.'),
              ('v2', 'STPQ', '#d55e00', 'v', '-')]
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.9))
    selected, export = [], []
    for ax, (ds, batch) in zip(axes, [('LAION',1000), ('LAION',10000), ('GIST',1000)]):
        for family, label, color, marker, ls in styles:
            candidates = [p for p in points if p['dataset']==ds and p['batch']==batch
                          and (p['method'].split('_')[0] if p['method'].startswith('v2_') else p['method'])==family]
            eligible = [p for p in candidates if p['recall'] >= (.90 if ds=='GIST' else .95)]
            if not eligible:
                continue
            best = min(eligible, key=lambda p:p['time_s'])
            selected.append(dict(best, label=label))
            curve = sorted([p for p in candidates if p['method']==best['method']], key=lambda p:p['top_c'])
            assert len(curve)==7
            export.extend(dict(p, label=label) for p in curve)
            ax.plot([p['recall'] for p in curve], [p['qps'] for p in curve],
                    label=label, color=color, marker=marker, linestyle=ls,
                    linewidth=2, markersize=6, markerfacecolor='white', markeredgewidth=1.4)
        ax.set(xlim=(.85,1), yscale='log', xlabel='recall@10', ylabel='QPS',
               title=f'{ds} {"990,448" if ds=="LAION" else "1M"}, batch={batch}')
        ax.set_xticks([.85,.90,.95,1.0])
        ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1,2,3,4,6,8)))
        ax.yaxis.set_major_formatter(LogFormatterSciNotation(base=10, labelOnlyBase=False, minor_thresholds=(float('inf'),float('inf'))))
        ax.yaxis.set_minor_locator(LogLocator(base=10, subs=(5,7,9)))
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.grid(which='both',alpha=.18)
        ax.legend(fontsize=9, loc='best')
    fig.suptitle('Fixed IVF partitions; GPU-resident query performance',fontsize=15)
    fig.text(.5,.015,'Measured points; fixed configuration per curve; no smoothing',ha='center',fontsize=10)
    fig.tight_layout(rect=(0,.045,1,.93))
    fig.savefig(OUT/'QPS_RECALL_LAION_GIST.png',dpi=200)
    plt.close(fig)
    for name, rows in [('PLOT_POINTS.csv',export),('SELECTED_TARGETS.csv',selected)]:
        with (OUT/name).open('w') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    (OUT/'SOURCES.json').write_text(json.dumps(dict(sources=sources,
        selection='Same as archived analyze_cuda_v2: fastest measured point meeting target; freeze method/LOCAL_K/R for entire curve',
        target_recall={'LAION':.95,'GIST':.90},
        aggregation='QPS = batch / mean(forward time_s, reverse time_s)',
        original_figure_unchanged=True, remeasurement=False),indent=2)+'\n')

if __name__=='__main__': main()
