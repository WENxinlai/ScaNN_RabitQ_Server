"""Recompute historical Ours/CAGRA target-recall gaps; CPU-only, no benchmark."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'V100/query_optimization_analysis/20261008/HISTORICAL_GAPS.json'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    manifest = json.loads((ROOT / 'V100/anns_five_method_summary/PUBLICATION_SOURCES.json').read_text())
    report = {'kind': 'historical_log_analysis_not_new_measurement',
              'rule': 'fastest valid measured point with recall_at_10 >= target; no interpolation',
              'sources': {}, 'rows': [], 'max_recall': {}}
    for dataset in ['SIFT', 'T2I', 'LAION']:
        records = {}
        gt = {}
        report['sources'][dataset] = {}
        report['max_recall'][dataset] = {}
        for method in ['Ours', 'CAGRA']:
            entry = manifest[dataset][method]
            path = ROOT / entry['path']
            assert sha(path) == entry['sha256'], (dataset, method, 'publication source changed')
            data = json.loads(path.read_text())
            report['sources'][dataset][method] = entry
            gt[method] = data['ground_truth']
            records[method] = (data['methods']['cuda_cached_fused']['measurements']
                               if method == 'Ours' else data['measurements'])
            if method == 'Ours':
                assert data['status'] == 'complete'
                assert data['source_sha256']['integration_copy.py'] == sha(ROOT / 'integration_copy.py')
        for field in ['base_sha256', 'query_sha256']:
            assert gt['Ours'][field] == gt['CAGRA'][field], (dataset, field)
        for batch in [1000, 10000]:
            candidates = {m: [r for r in records[m] if r['batch_size'] == batch and r.get('valid', True)]
                          for m in records}
            report['max_recall'][dataset][str(batch)] = {
                m: max(r['recall_at_10'] for r in rr) for m, rr in candidates.items()}
            for target in [.85, .90, .95, .98, .99]:
                row = {'dataset': dataset, 'batch_size': batch, 'target_recall': target}
                for method, rr in candidates.items():
                    eligible = [r for r in rr if r['recall_at_10'] >= target]
                    best = max(eligible, key=lambda r: r['qps']) if eligible else None
                    row[method] = best  # Preserve exact measured recall, knobs, and timing groups.
                    if best:
                        assert abs(best['qps'] * best['seconds'] / batch - 1) < 1e-8
                row['cagra_over_ours_qps'] = (row['CAGRA']['qps'] / row['Ours']['qps']
                                             if row['CAGRA'] and row['Ours'] else None)
                report['rows'].append(row)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2) + '\n')
    print(f'Validated publication hashes, dataset hashes and QPS arithmetic; wrote {len(report["rows"])} comparisons to {OUT}')


if __name__ == '__main__':
    main()
