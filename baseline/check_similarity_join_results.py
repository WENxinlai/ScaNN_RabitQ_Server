"""Audit the complete acceptance experiment, without rerunning GPU work."""
import json
import math
from pathlib import Path
import statistics

from benchmark_similarity_join import ROOT, write_json


def main():
    root = ROOT/'V100/similarity_join'
    sources, points, valid_edges = [], 0, 0
    for size in [100000,1000000]:
        for dataset in ['SIFT','T2I']:
            folder = root/f'{dataset}_{size}_cosine_k10'
            names = ['ours','cagra','cagra_degree64','nn_descent',
                     'nn_descent_degree64','ivf_flat','ggnn']
            if size == 100000:
                names.append('brute_force')
            records = []
            for name in names:
                path = folder/f'{name}.json'
                r = json.loads(path.read_text())
                assert r['status']=='complete' and r['num_vectors']==size and r['k']==10, path
                assert r['metric']=='cosine' and r['cuda_visible_devices']=='0', path
                assert r['ground_truth']['sample_size']==2048 and r['build_repeats']==1, path
                expected = 14 if name=='ggnn' else 10 if name in ['ours','ivf_flat'] else 2 if name.startswith('nn_descent') or name=='brute_force' else 8
                assert len(r['measurements'])==expected, path
                assert {m['batch_size'] for m in r['measurements']}=={1000,10000}, path
                for m in r['measurements']:
                    assert len(m['join_times_s'])==3 and all(t>0 for t in m['join_times_s']), path
                    assert math.isclose(m['join_s'], statistics.median(m['join_times_s'])), path
                    assert math.isclose(m['build_plus_join_s'],r['build_s']+m['join_s']), path
                    assert math.isclose(m['join_qps'],size/m['join_s']), path
                    assert math.isclose(m['end_to_end_vectors_per_s'],size/m['build_plus_join_s']), path
                    assert m['edges']==size*10 and not any(m[f] for f in ['invalid_ids','self_edges','duplicate_edges']), path
                    assert 0<=m['recall_at_k']<=1 and m['eval_queries']==2048, path
                    points += 1
                    valid_edges += m['edges']
                records.append(r)
                sources.append(str(path.relative_to(ROOT)))
            assert len({r['sha256_normalized_data'] for r in records})==1, folder
            assert all(r['ground_truth']==records[0]['ground_truth'] for r in records), folder
    report = dict(status='passed', result_files=len(sources), operating_points=points,
                  edges_validated_across_final_graphs=valid_edges,
                  note='Audits recorded full-graph validation and sampled recall; does not re-read unsaved graphs.',
                  sources=sources)
    write_json(root/'VALIDATION.json', report)
    print(json.dumps({k:v for k,v in report.items() if k!='sources'},indent=2))


if __name__=='__main__':
    main()
