"""CPU-only final result/grid/provenance checks; never launches benchmarks."""
import hashlib
import json
import math
from pathlib import Path
import numpy as np
from .bench_solvers import ROOT, OUT, dump

OUT = OUT / 'e2e'


def main():
    checks = []
    records = {}
    snapshots = json.loads((OUT / 'SOURCE_LOCK.json').read_text())
    changed = [p for p, h in snapshots.items()
               if hashlib.sha256((ROOT / p).read_bytes()).hexdigest() != h]
    assert not changed, changed
    deps=json.loads((OUT/'DEPENDENCIES.json').read_text())['sha256']
    assert all(hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==h for p,h in deps.items())
    output_hashes=[]
    for ds, n, d, batches, zeros in (
        ('SIFT', 1000000, 128, (1000, 10000), 0),
        ('LAION', 990448, 512, (1000, 10000), 0),
        ('GIST', 1000000, 960, (1000,), 10),
    ):
        selection = json.loads((OUT / ds / 'SELECTION.json').read_text())
        selected = selection['selected']['name']
        names = ['full_scann', 'ordinary', 'spherical', 'emeans', 'balanced']
        names += [f'w{w}_r{r}_f{f:g}_cg3' for f in (.25, .5, 1.)
                  for w, r in ((20, 0), (15, 3), (15, 5), (20, 5))]
        names += [selected.replace('_cg3', '_cg5')]
        assert len(names) == 18 and len(set(names)) == 18
        fingerprints, initial_sets = set(), set()
        for name in names:
            path = OUT / ds / name / 'RESULT.json'
            z = json.loads(path.read_text())
            assert z['status'] == 'complete' and len(z['builds']) == 3
            records[ds, name] = z
            fingerprints.add(tuple(z['manifest'][k] for k in
                                   ('base_sha256', 'query_sha256', 'gt_sha256')))
            assert z['assignment_audit']['sample_size'] == 2048
            assert z['assignment_audit']['max_fp64_excess_loss'] < 1e-5
            assert z['objective']['zero_vector_count'] == zeros
            assert math.isfinite(z['objective']['anisotropic_loss'])
            pairs = [(p['batch'], p['top_c']) for p in z['points']]
            assert set(pairs) == {(b, c) for b in batches for c in (32, 48, 64, 96)}
            assert len(pairs) == len(set(pairs))
            for p in z['points']:
                assert 0 <= p['recall_at10'] <= p['candidate_coverage_at10'] + 2e-7 <= 1.000001
                assert 10 <= p['mean_scanned_vectors'] <= n
                assert 0 <= p['p95_scanned_vectors'] <= n
            for b in z['builds']:
                assert b['final_reassignment']
                t = b['times']
                assert 0 < t['total_partition_time'] < 36000
                assert t['total_partition_time'] >= t['train_time'] + t['final_assign_time']
                # Organize time is read just after peak bookkeeping; allow 2ms.
                assert abs(t['total_partition_time'] - sum(t[k] for k in
                    ('train_time', 'final_assign_time', 'organize_time'))) < .002
                assert 0 < b['input_resident_bytes'] <= b['peak_active_bytes']
                if 'initial_ids' in b:initial_sets.add(tuple(b['initial_ids']))
            cache = np.load(z['partition_cache'])
            centers, labels = cache['centers'], cache['labels']
            assert centers.shape == (2000, d) and np.isfinite(centers).all()
            assert labels.shape == (n,) and labels.min() >= 0 and labels.max() < 2000
            output_hashes.append(dict(dataset=ds,method=name,cache=z['partition_cache'],
                centers_sha256=hashlib.sha256(centers.tobytes()).hexdigest(),
                labels_sha256=hashlib.sha256(labels.tobytes()).hexdigest(),
                note='Actual fresh partition; inherited RESULT.manifest partition hashes describe source data cache only'))
            counts = np.bincount(labels, minlength=2000)
            assert counts.sum() == n and counts.max() == z['clusters']['max_cluster_size']
            assert (counts == 0).sum() == z['clusters']['empty_clusters']
        assert len(fingerprints) == 1 and len(initial_sets) == 1
        ref = {(p['batch'], p['top_c']): p['recall_at10']
               for p in records[ds, 'full_scann']['points']}
        candidates = []
        for name in names:
            if not name.endswith('_cg3'):continue
            z = records[ds, name]
            drop = max(ref[p['batch'], p['top_c']] - p['recall_at10'] for p in z['points'])
            elapsed = np.mean([b['times']['total_partition_time'] for b in z['builds']])
            candidates.append((name, drop, elapsed))
        eligible = [r for r in candidates if r[1] <= .0015]
        expected = min(eligible, key=lambda r:r[2]) if eligible else min(candidates, key=lambda r:(r[1], r[2]))
        assert expected[0] == selected
        checks.append(dict(dataset=ds,configurations=18,formal_builds=54,
                           quality_points=18*len(batches)*4,
                           input_hashes_shared=True,controlled_initial_ids_shared=True,
                           final_assignment_audits_passed=True,cache_shapes_and_counts_passed=True,
                           selection_verified=True,selected=selected,
                           selected_quality_pass=bool(eligible)))
    assert len(records) == 54
    dump(OUT/'OUTPUT_PARTITION_HASHES.json',output_hashes)
    samples=[json.loads(line) for line in (OUT/'GPU_MONITOR.jsonl').read_text().splitlines()]
    max_gpu6_processes=0
    for row in samples:
        device=[line.split(',') for line in row['devices'].splitlines() if line.split(',')[0].strip()=='6']
        if device:
            uuid=device[0][1].strip()
            count=sum(line.split(',')[1].strip()==uuid for line in row['processes'].splitlines() if ',' in line)
            max_gpu6_processes=max(max_gpu6_processes,count)
    dump(OUT / 'FINAL_AUDIT.json', dict(complete=True, configurations=54,
         formal_builds=162, quality_points=sum(c['quality_points'] for c in checks),
         source_lock_unchanged=True, production_files_unchanged=True, checks=checks,
         gpu_monitor_samples=len(samples),max_gpu6_concurrent_processes=max_gpu6_processes,
         monitoring_scope='Periodic samples started during LAION baseline runs; does not cover initial SIFT runs'))
    print('PASS: 54 configurations / 162 builds / 360 quality points; source lock unchanged')


if __name__ == '__main__':main()
