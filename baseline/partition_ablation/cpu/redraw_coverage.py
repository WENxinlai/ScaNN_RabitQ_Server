"""Replot saved CPU quality points; never train or run queries."""
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[3]
RUN = ROOT / 'V100/partition_ablation/20261201_cpu_t2i_v1'


def main():
    source = RUN / 'ALL_POINTS.json'
    before = hashlib.sha256(source.read_bytes()).hexdigest()
    rows = json.loads(source.read_text())
    styles = [('ordinary', 'KMeans (ScaNN CPU)', 'tab:blue'),
              ('spherical', 'Spherical KMeans (ScaNN CPU)', 'tab:orange'),
              ('avq', 'AVQ partition (ScaNN CPU)', 'tab:green')]
    assert len(rows) == 150
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, batch in zip(axes, (1000, 10000)):
        for method, label, color in styles:
            points = sorted((r for r in rows if r['method'] == method and r['batch'] == batch),
                            key=lambda r: r['top_c'])
            assert len(points) == len({r['top_c'] for r in points}) == 25
            ax.plot([r['candidate_coverage'] for r in points],
                    [r['scanned_mean'] for r in points], '-o',
                    color=color, markersize=3, label=label)
        ax.set(xlabel='Candidate coverage@10', ylabel='Mean scanned vectors per query',
               title=f'T2I 1M, queries={batch}')
        ax.grid(alpha=.25)
        ax.legend()
    fig.tight_layout()
    output = RUN / 'COVERAGE_SCAN_ALIGNED.png'
    fig.savefig(output, dpi=180)
    plt.close(fig)
    assert hashlib.sha256(source.read_bytes()).hexdigest() == before
    lock = json.loads((RUN / 'SOURCE_LOCK.json').read_text())
    for name, expected in lock['files'].items():
        assert hashlib.sha256(Path(name).read_bytes()).hexdigest() == expected, name
    audit = dict(source=str(source.relative_to(ROOT)), source_sha256=before,
                 points=len(rows), output=output.name,
                 output_sha256=hashlib.sha256(output.read_bytes()).hexdigest(),
                 x='candidate_coverage', y='scanned_mean',
                 historical_figure_preserved=True, measurement_sources_unchanged=True,
                 note='Presentation-only axis alignment. CPU routing FP32; GPU v1 routing FP16.')
    (RUN / 'ALIGNED_FIGURE_AUDIT.json').write_text(json.dumps(audit, indent=2)+'\n')
    print(output)


if __name__ == '__main__':
    main()
