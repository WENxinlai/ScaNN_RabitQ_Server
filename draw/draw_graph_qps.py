"""Acceptance figure: independently searchable GPU graph baselines vs ours."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

from draw_similarity_join import label


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', type=Path, default=Path('V100/similarity_join'))
    p.add_argument('--size', type=int, default=1000000)
    args = p.parse_args()
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    provenance = []
    for row, dataset in enumerate(['SIFT','T2I']):
        folder = args.root/f'{dataset}_{args.size}_cosine_k10'
        records = []
        for name in ['ours','cagra','cagra_degree64','ggnn']:
            path = folder/f'{name}.json'
            record = json.loads(path.read_text())
            if record['status'] != 'complete':
                raise ValueError(f'Incomplete record: {path}')
            records.append(record)
            provenance.append(str(path))
        if len({r['sha256_normalized_data'] for r in records}) != 1:
            raise ValueError('Different normalized data in comparison')
        for col, batch in enumerate([1000,10000]):
            ax = axes[row,col]
            for record in records:
                points = sorted((r for r in record['measurements'] if r['batch_size']==batch),
                                key=lambda r:r['recall_at_k'])
                if not points:
                    raise ValueError(f'Missing batch {batch} for {record["algorithm"]}')
                degree = record['build_details']['build_params'].get('graph_degree')
                ax.plot([r['recall_at_k'] for r in points], [r['join_qps'] for r in points],
                        label=label(record), color={'ours':'#9467bd','cagra':'#ff7f0e','ggnn':'#2ca02c'}[record['algorithm']],
                        marker='s' if degree==64 else 'o', markersize=5,
                        linestyle='--' if degree==64 else '-')
            ax.set_title(f'{dataset} base self-join, N={args.size:,}, batch={batch:,}')
            ax.set_xlabel('Sampled Recall@10')
            ax.set_ylabel('QPS (all-base search + host output)')
            ax.yaxis.set_major_formatter(FuncFormatter(lambda value,pos:f'{value/1000:,.0f}k'))
            ax.grid(alpha=.3)
            ax.legend(fontsize=8)
    fig.suptitle('GPU graph-search QPS–Recall comparison — single V100, cosine, k=10', fontsize=14)
    fig.text(.5,.015,'Self IDs excluded; all N queries; median of 3 passes; build excluded. Recall: 2,048 sampled queries, exact all-base FP32 GT.',
             ha='center', fontsize=9)
    fig.tight_layout(rect=(0,.04,1,.96))
    prefix = args.root/f'GRAPH_QPS_RECALL_{args.size}'
    fig.savefig(prefix.with_suffix('.png'), dpi=180)
    fig.savefig(prefix.with_suffix('.pdf'))
    plt.close(fig)
    prefix.with_suffix('.sources.json').write_text(json.dumps(provenance,indent=2)+'\n')
    print(prefix.with_suffix('.png'))


if __name__ == '__main__':
    main()
