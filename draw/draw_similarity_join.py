"""Summarize completed self-join runs; no mixing with prior OOD query curves."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def label(record):
    algorithm = record['algorithm']
    params = record['build_details']['build_params']
    if algorithm == 'cagra':
        return f"CAGRA ({params['build_algo']}, g={params['graph_degree']})"
    if algorithm == 'nn_descent':
        return f"NN-Descent (g={params['graph_degree']})"
    if algorithm == 'ggnn':
        return f"GGNN (g={params['k_build']})"
    return {'ours':'Ours (AVQ + RaBitQ)', 'ivf_flat':'cuVS IVF-Flat',
            'brute_force':'cuVS brute-force'}[algorithm]


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', type=Path, default=Path('V100/similarity_join'))
    p.add_argument('--batch', type=int, default=10000)
    args = p.parse_args()
    all_rows = []
    lines = ['# kNN self-join measured results', '',
             f'Batch={args.batch}; cosine; directed k=10; self edges excluded. '
             'Time includes materializing the full host neighbor graph. '
             'Recall is measured on 2,048 sampled base queries against exact all-base FP32 search.', '',
             'Each table cell is the fastest measured build+join point meeting the recall target; '
             'actual recalls differ. No interpolation. Build is measured once, join time is the median of 3 repeats.', '',
             'For NN-Descent, join time/rate means graph extraction and finalization only; '
             'graph generation is in build time. It is therefore omitted from the search-throughput panel.', '']
    for folder in sorted(args.root.glob('*_cosine_k10')):
        records = []
        for path in sorted(folder.glob('*.json')):
            record = json.loads(path.read_text())
            if record.get('status') == 'complete':
                record['_path'] = str(path)
                records.append(record)
        if not records:
            continue
        fig, axes = plt.subplots(1, 3, figsize=(18, 5))
        lines.extend([f'## {folder.name}', '',
                      '| Method | Target recall | Actual recall | Build (s) | Join (s) | Total (s) | Join vectors/s |',
                      '|---|---:|---:|---:|---:|---:|---:|'])
        for record in records:
            points = [r for r in record['measurements'] if r['batch_size'] == args.batch]
            points.sort(key=lambda r:r['recall_at_k'])
            if not points:
                continue
            name = label(record)
            colors = {'ours':'#9467bd', 'cagra':'#ff7f0e', 'nn_descent':'#8c564b',
                      'ivf_flat':'#1f77b4', 'brute_force':'#666666', 'ggnn':'#2ca02c'}
            degree = record['build_details']['build_params'].get('graph_degree')
            for ax, field in zip(axes, ['join_qps','end_to_end_vectors_per_s','build_plus_join_s']):
                if record['algorithm'] == 'nn_descent' and field == 'join_qps':
                    continue
                ax.plot([r['recall_at_k'] for r in points], [r[field] for r in points],
                        marker='s' if degree == 64 else 'o', markersize=4, label=name,
                        color=colors[record['algorithm']], linestyle='--' if degree == 64 else '-')
            for target in [.95, .99]:
                candidates = [r for r in points if r['recall_at_k'] >= target]
                if not candidates:
                    lines.append(f'| {name} | {target:.2f} | not reached | — | — | — | — |')
                    continue
                best = min(candidates, key=lambda r:r['build_plus_join_s'])
                all_rows.append(dict(dataset=folder.name, method=name, target_recall=target,
                                     source=record['_path'], **best))
                lines.append(f"| {name} | {target:.2f} | {best['recall_at_k']:.5f} | "
                             f"{best['build_s']:.3f} | {best['join_s']:.3f} | "
                             f"{best['build_plus_join_s']:.3f} | {best['join_qps']:,.0f} |")
        for ax in axes:
            ax.set_xlabel('Sampled Recall@10')
            ax.set_yscale('log')
            ax.grid(True, which='both', alpha=.3)
        axes[0].set_ylabel('Self-join vectors/s (higher is better)')
        axes[0].set_title('Search QPS vs Recall (includes host output)', fontsize=10)
        axes[1].set_ylabel('N / (build + full self-join seconds)')
        axes[1].set_title('End-to-end graph generation throughput', fontsize=10)
        axes[2].set_ylabel('Build + full self-join seconds (lower is better)')
        axes[2].set_title('End-to-end time', fontsize=10)
        axes[0].legend(fontsize=7)
        axes[2].legend(fontsize=7)
        fig.suptitle(f'{folder.name}; batch={args.batch}; single V100')
        fig.tight_layout()
        fig.savefig(folder/f'comparison_batch{args.batch}.png', dpi=160)
        fig.savefig(folder/f'comparison_batch{args.batch}.pdf')
        plt.close(fig)
        lines.append('')
    (args.root/f'summary_batch{args.batch}.json').write_text(json.dumps(all_rows, indent=2)+'\n')
    (args.root/f'SUMMARY_batch{args.batch}.md').write_text('\n'.join(lines).rstrip()+'\n')
    print(f'Wrote {len(all_rows)} selected operating points and comparison plots to {args.root}')


if __name__ == '__main__':
    main()
