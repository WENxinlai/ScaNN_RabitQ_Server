"""Remove SemDeDup from the two approved M=4 figures; keep measured values."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import LogFormatterMathtext, LogLocator
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'V100/semantic_dedup_incremental'
METHODS = {'ours': ('Ours', '#0072B2'),
           'semhash_skip_m4': ('semhash', '#009E73'),
           'nemo_cached': ('NeMo (cached S)', '#D55E00')}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(output):
    output.mkdir(parents=True, exist_ok=False)
    sources, counts = {}, []
    tasks = [('SIFT', .95, '20261113_sift_nemo_cached_v2', 'QPS_RECALL.png'),
             ('LAION', .85, '20261113_laion_nemo_cached_v1', 'QPS_RECALL_tau85.png')]
    for dataset, tau, folder, original_png in tasks:
        source = RESULTS / folder
        for name in ['CONFIGURATIONS.csv', 'FINAL_AUDIT.json', original_png]:
            path = source / name
            sources[str(path)] = sha(path)
        audit = json.loads((source / 'FINAL_AUDIT.json').read_text())
        assert audit['status'] == 'passed'
        with (source / 'CONFIGURATIONS.csv').open() as f:
            original = list(csv.DictReader(f))
        rows = [r for r in original if float(r['tau']) == tau and r['method'] in METHODS]
        assert len(rows) == 78
        with (output / f'{dataset}_CONFIGURATIONS.csv').open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
            writer.writeheader()
            writer.writerows(rows)
        # Exact string equality verifies all retained statistics, including IQR.
        with (output / f'{dataset}_CONFIGURATIONS.csv').open() as f:
            assert list(csv.DictReader(f)) == rows
        fig, axes = plt.subplots(1, 3, figsize=(17, 5.6))
        for ax, batch in zip(axes, [100, 1000, 10000]):
            for method, (label, color) in METHODS.items():
                points = sorted([r for r in rows if r['method'] == method and int(r['batch']) == batch],
                                key=lambda r: int(r['knob']), reverse=method == 'nemo_cached')
                assert len(points) == {'ours': 7, 'semhash_skip_m4': 5, 'nemo_cached': 14}[method]
                assert all(r['precision_gate_pass'] == 'True' and float(r['precision_min']) >= .999 for r in points)
                x = np.array([float(r['recall']) for r in points])
                y = np.array([float(r['qps']) for r in points])
                assert np.allclose(y, [batch / float(r['median_s']) for r in points])
                ax.errorbar(x, y,
                    xerr=[x - [float(r['recall_min']) for r in points],
                          np.array([float(r['recall_max']) for r in points]) - x],
                    yerr=[y - [batch / float(r['q3_s']) for r in points],
                          np.array([batch / float(r['q1_s']) for r in points]) - y],
                    marker='o', markersize=4, capsize=2, color=color, linestyle='-', label=label)
                counts.append(dict(dataset=dataset, tau=tau, batch=batch, method=method, points=len(points)))
            ax.set_title(f'{dataset} | S={"1M" if dataset == "SIFT" else "900K"} | Q={batch:,} | tau={tau:g}')
            ax.set_xlabel('Query-level duplicate recall')
            ax.set_ylabel('QPS')
            ax.set_xlim(0, 1.025)
            ax.set_yscale('log')
            ax.yaxis.set_major_locator(LogLocator(base=10))
            ax.yaxis.set_major_formatter(LogFormatterMathtext())
            ax.grid(alpha=.18)
        handles, labels = axes[0].get_legend_handles_labels()
        assert labels == [v[0] for v in METHODS.values()]
        fig.legend(handles, labels, loc='upper center', ncol=3, frameon=False)
        total = audit['new_configs']
        fig.text(.5, .87, f'NeMo {total} measured configurations / {total} planned; 0 memory skips', ha='center', fontsize=11)
        fig.text(.5, .055, 'SemHash: skip exact, M=4, CPU. NeMo: cached S, official within-cluster comparison, Q-Q decision mask.', ha='center', fontsize=9)
        fig.text(.5, .02, 'Host Q to host flags; initial preparation separate; 5 measured trials; time IQR / recall range. All markers measured, no smoothing.', ha='center', fontsize=9)
        fig.tight_layout(rect=[0, .1, 1, .84])
        fig.savefig(output / f'{dataset}_tau{round(tau * 100)}_QPS_RECALL.png', dpi=180)
        plt.close(fig)
    assert all(sha(Path(p)) == h for p, h in sources.items())
    (output / 'AUDIT.json').write_text(json.dumps(dict(status='passed', source_sha256=sources,
        source_files_unchanged=True, retained_rows_exactly_equal=True, semhash_M=4,
        removed_method='semdedup_reuse', counts=counts, new_benchmarks=0, synthetic_points=0), indent=2) + '\n')
    print(f'Saved two PNGs and verified 156 retained measured configurations: {output}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    main(parser.parse_args().output.resolve())
