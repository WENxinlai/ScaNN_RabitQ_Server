"""Independent threshold calibration only; never reads test vectors."""
import argparse
import csv
import os
from pathlib import Path
import subprocess
import time
import traceback
import numpy as np
from baseline.incremental_dedup.common import (ROOT, DATA, Monitor, read_vectors, normalize,
    sha_array, sha_file, source_manifest, write_json, reference, pair_scores, greedy_dedup)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', choices=list(DATA), required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    cache = ROOT / '.cache/semantic_dedup_incremental' / a.output.parent.name / a.dataset
    cache.mkdir(parents=True, exist_ok=False)
    r = dict(status='running', phase='independent_calibration', dataset=a.dataset, seed=100,
             source_sha256=source_manifest(), gpu=os.environ.get('CUDA_VISIBLE_DEVICES'),
             git_head=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip())
    write_json(a.output / 'CALIBRATION.json', r)
    try:
        with Monitor(a.output / 'GPU.jsonl'):
            bpath, qpath, ncal, taus = DATA[a.dataset]
            base_raw, query_raw = read_vectors(ROOT / bpath), read_vectors(ROOT / qpath)
            # Permute IDs, then sort within each partition. Original IDs never change.
            order = np.random.Generator(np.random.PCG64(100)).permutation(len(query_raw))
            cal_ids = np.sort(order[:ncal])
            test_ids = np.sort(order[ncal:])
            assert not np.intersect1d(cal_ids, test_ids).size
            np.savetxt(a.output / 'CALIBRATION_IDS.csv', cal_ids, fmt='%d', header='query_row_id', comments='')
            # ID-only manifest, not test vectors or test labels.
            np.save(cache / 'test_pool_ids.npy', test_ids)
            base, query = normalize(base_raw[:1_000_000]), normalize(query_raw[cal_ids])
            np.save(cache / 'base.npy', base); np.save(cache / 'calibration.npy', query)
            np.save(cache / 'calibration_ids.npy', cal_ids)
            r.update(base_shape=list(base.shape), calibration_shape=list(query.shape),
                query_file_shape=list(query_raw.shape), query_storage_dtype=str(query_raw.dtype),
                source_files={str(path): sha_file(ROOT / path) for path in (bpath, qpath)},
                base_sha256=sha_array(base), calibration_sha256=sha_array(query),
                test_pool_id_sha256=sha_array(test_ids), cache=str(cache),
                candidate_thresholds=taus, test_vectors_materialized=False, test_labels_computed=False)
            write_json(a.output / 'CALIBRATION.json', r)
            print(a.dataset, 'prepared calibration', query.shape, flush=True)
            gt = reference(base, query, taus)
            np.savez(cache / 'calibration_reference.npz', **gt)
            with (a.output / 'CALIBRATION_REFERENCE.csv').open('w') as f:
                w = csv.writer(f); w.writerow(['query_row_id', 'max_fp32', 'resolved_score', 'base_row_id', 'fp64_checked'])
                w.writerows(zip(cal_ids, gt['score_fp32'], gt['score'], gt['witness'], gt['fp64_checked']))
            # Independent FP64 check over complete S for 32 fixed calibration rows.
            from baseline.incremental_dedup.common import exact_top1
            sample = np.linspace(0, len(query) - 1, 32, dtype=int)
            check, check_ids = exact_top1(base, query[sample], dtype='float64', query_tile=32)
            assert np.max(np.abs(check - gt['score'][sample])) < 1e-5
            r['fp64_spot_check'] = dict(count=32, max_score_error=float(np.max(np.abs(check - gt['score'][sample]))),
                                       witness_equal=int((check_ids == gt['witness'][sample]).sum()))
            sims = pair_scores(query)
            rows = []
            for tau in taus:
                kept, rejected = greedy_dedup(query, cal_ids, tau, sims)
                positive = int((gt['score'][kept] >= tau).sum())
                rows.append(dict(tau=tau, input_count=len(query), kept_count=len(kept),
                    removed_within_batch=len(rejected), positives=positive,
                    positive_fraction=positive / len(kept), raw_positives=int((gt['score'] >= tau).sum())))
                np.savez(cache / f'calibration_tau_{tau:g}.npz', positions=kept, ids=cal_ids[kept],
                         truth=gt['score'][kept] >= tau)
                with (a.output / f'BATCH_REMOVED_tau_{tau:g}.csv').open('w') as f:
                    w = csv.writer(f); w.writerow(['removed_query_row_id', 'kept_query_witness_id']); w.writerows(rejected)
            r.update(status='complete', thresholds=rows, score_quantiles={str(x): float(np.quantile(gt['score'], x))
                for x in [0, .25, .5, .75, .9, .95, .99, 1]},
                policy='No threshold selected by test quality or speed. Formal run requires user lock.')
            print(a.dataset, rows, flush=True)
    except BaseException:
        r.update(status='failed', traceback=traceback.format_exc())
        raise
    finally:
        write_json(a.output / 'CALIBRATION.json', r)


if __name__ == '__main__':
    main()
