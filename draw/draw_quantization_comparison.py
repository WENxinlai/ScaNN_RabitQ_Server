"""Replot archived quantization statistics; never runs a benchmark."""
import argparse
import hashlib
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

METHODS = ('torch', 'fused', 'cuvs_slow', 'cuvs_fast')
COLORS = {'torch': '#7f7f7f', 'fused': '#0072B2',
          'cuvs_slow': '#E69F00', 'cuvs_fast': '#009E73'}
LABELS = {'torch': 'TCR PyTorch', 'fused': 'TCR fused CUDA',
          'cuvs_slow': 'cuVS per-vector', 'cuvs_fast': 'cuVS shared t'}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--dataset', required=True)
    args = parser.parse_args()
    source = args.run / 'SUMMARY.json'
    original = source.read_bytes()
    rows = {row['method']: row for row in json.loads(original)}
    assert set(rows) == set(METHODS)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    specs = [('mean_s', 'Fresh quantization time', 'Seconds'),
             ('ip_rmse_mean', 'Random-pair inner-product error', 'RMSE (lower is better)'),
             ('nvml_peak_MiB', 'Sampled process GPU memory peak', 'MiB (includes context and memory pool)')]
    for ax, (key, title, ylabel) in zip(axes, specs):
        values = [rows[m][key] for m in METHODS]
        if any(v is None for v in values):
            ax.text(.5, .5, 'Insufficient samples', ha='center', transform=ax.transAxes)
        else:
            bars = ax.bar(range(4), values, color=[COLORS[m] for m in METHODS],
                          yerr=[rows[m]['std_s'] for m in METHODS] if key == 'mean_s' else None,
                          capsize=3, edgecolor='black', linewidth=.5)
            ax.bar_label(bars, fmt='%.4g', padding=4)
            ax.margins(y=.22)
        ax.set_xticks(range(4), [LABELS[m] for m in METHODS], rotation=22, ha='right')
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.set_axisbelow(True)
        ax.grid(axis='y', alpha=.2)
    fig.suptitle(f'{args.dataset} 1M, fixed partition, 8-bit; 3 fresh builds')
    fig.tight_layout()
    output = args.run / 'QUANTIZATION_COMPARISON_COLORED.png'
    fig.savefig(output, dpi=180)
    plt.close(fig)
    assert source.read_bytes() == original
    audit = dict(source=str(source), source_sha256=hashlib.sha256(original).hexdigest(),
                 output=str(output), output_sha256=hashlib.sha256(output.read_bytes()).hexdigest(),
                 colors=COLORS, values_unchanged=True, historical_figure_preserved=True)
    (args.run / 'COLORED_FIGURE_AUDIT.json').write_text(json.dumps(audit, indent=2)+'\n')


if __name__ == '__main__':
    main()
