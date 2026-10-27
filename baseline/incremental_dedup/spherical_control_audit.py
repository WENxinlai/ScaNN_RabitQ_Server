"""Independent persisted-result audit for the paired clustering diagnostic."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from baseline.incremental_dedup.common import ROOT, sha_array, sha_file, write_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', required=True)
    args = parser.parse_args()
    run = Path(args.run)
    result = json.loads((run/'RESULTS.json').read_text())
    assert result['status'] == 'complete'
    env = json.loads((run/'ENVIRONMENT.json').read_text())
    recovery = json.loads((run/'REPORT_RECOVERY.json').read_text()) if (run/'REPORT_RECOVERY.json').exists() else None
    for path, expected in env['source_sha256'].items():
        if recovery and path == recovery['changed_source']:
            assert sha_file(run/'MEASUREMENT_SOURCE.py') == expected
            assert sha_file(path) == recovery['repaired_source_sha256']
        else:
            assert sha_file(path) == expected, path
    data = json.loads(Path(env['data_manifest']).read_text())
    assert sha_file(env['data_manifest']) == env['data_sha256']
    source = Path(data['cache'])
    assert sha_file(source/'reference.npz') == env['reference_sha256']
    gt = np.load(source/'reference.npz')
    ids = np.load(source/'query_ids.npy')
    init = json.loads((run/'INITIALIZATION.json').read_text())
    cache = Path(init['cache'])
    shared = np.load(cache/'initial_shared_unit.npy')
    assert sha_array(shared) == init['shared_initial_sha256']
    assert np.allclose(np.linalg.norm(shared,axis=1), 1, rtol=0, atol=1e-6)
    decisions = {}; labels = {}; records = 0
    for r in result['results']:
        name = r['method']
        assert sha_file(r['labels_path']) == r['labels_sha256']
        lab = np.load(r['labels_path'])
        sl, ql = lab['base'], lab['query']
        assert sl.shape == (1000000,) and ql.shape == (10000,)
        assert np.array_equal(lab['query_ids'],ids)
        assert sl.min() >= 0 and sl.max() < 1000 and ql.min() >= 0 and ql.max() < 1000
        labels[name] = np.r_[sl,ql]
        rows = list(csv.DictReader((run/f'{name}_QUERIES.csv').open()))
        assert len(rows) == 10000
        sc = np.bincount(sl,minlength=1000)
        covered = np.array([int(row['covered']) for row in rows],dtype=bool)
        assert not (covered & ~gt['truth']).any()
        for i,row in enumerate(rows):
            assert int(row['query_row_id']) == ids[i]
            assert int(row['cluster']) == ql[i]
            assert int(row['historical_candidates']) == sc[ql[i]]
            assert bool(int(row['reference_positive'])) == gt['truth'][i]
            assert float(row['full_S_score']) == gt['score'][i]
            assert (float(row['cluster_S_score']) >= .35) == covered[i]
            witness = int(row['cluster_S_witness'])
            if sc[ql[i]]:
                assert 0 <= witness < len(sl) and sl[witness] == ql[i]
            else:
                assert witness == -1 and float(row['cluster_S_score']) == -np.inf
        assert int(covered.sum()) == r['covered']
        assert r['coverage'] == covered.sum()/gt['truth'].sum()
        assert int((sc[ql]>0).sum()) == r['queries_with_history']
        decisions[name] = covered; records += len(rows)
        if name in ['l2_control','spherical']:
            assert r['initial_sha256'] == init['shared_initial_sha256']
            trajectory = list(csv.DictReader((run/f'{name}_ITERATIONS.csv').open()))
            assert len(trajectory) == r['updates'] <= 300
            shift = float(trajectory[-1]['shift_squared'])
            assert shift == r['final_shift_squared']
            assert shift <= 1e-4 or len(trajectory) == 300
            if name == 'spherical':
                assert all(abs(float(t['min_center_norm'])-1)<1e-6 and
                    abs(float(t['max_center_norm'])-1)<1e-6 for t in trajectory)
            assert sha_file(cache/f'{name}_centers.npy') == r['final_centers_sha256']
    historical = ROOT/'V100/semantic_dedup_incremental/20261024_cluster_coverage_v1/LAION/k1000/PARTITIONS.json'
    prior = json.loads(historical.read_text())
    assert result['results'][0]['source_labels_sha256'] == prior['labels_sha256']
    a,b = decisions['l2_control'],decisions['spherical']
    assert result['delta'] == dict(gained=int((b&~a).sum()),lost=int((a&~b).sum()),net=int(b.sum())-int(a.sum()))
    samples = [json.loads(line) for line in (run/'GPU.jsonl').read_text().splitlines()]
    uuid = json.loads((run/'LAUNCH.json').read_text())['gpu_uuid']
    owners = set()
    for s in samples:
        for line in s['processes'].splitlines():
            if line.startswith(uuid):
                owners.add(int(line.split(',')[1].strip()))
    assert owners == {result['pid']}, owners
    write_json(run/'FINAL_AUDIT.json', dict(status='passed', query_records=records,
        measurement_source_hashes_verified=True, report_recovery=bool(recovery), shared_initialization_verified=True,
        historical_partition_hash_verified=True, trajectories_and_coverage_verified=True,
        gpu_samples=len(samples), same_gpu_pids=sorted(owners),
        paired_vs_native_l2_label_agreement=float(np.mean(labels['l2_control']==labels['native_l2_shared_init'])),
        artifact_sha256={p.name:sha_file(p) for p in sorted(run.iterdir()) if p.suffix in {'.csv','.png'}},
        audit_source_sha256=sha_file(__file__)))
    print('Persisted result audit passed:',records,'query records')


if __name__ == '__main__':
    main()
