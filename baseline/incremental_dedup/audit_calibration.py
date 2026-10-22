"""Independent CPU FP64 audit of persisted calibration partitions and labels."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from baseline.incremental_dedup.common import sha_array, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    args = parser.parse_args()
    result = dict(status='running', datasets={})
    for name in ['LAION', 'T2I', 'SIFT']:
        folder = args.run / name
        r = json.loads((folder / 'CALIBRATION.json').read_text())
        assert r['status'] == 'complete'
        cache = Path(r['cache'])
        q = np.load(cache / 'calibration.npy')
        ids = np.load(cache / 'calibration_ids.npy')
        test_ids = np.load(cache / 'test_pool_ids.npy')
        assert sha_array(q) == r['calibration_sha256']
        assert sha_array(test_ids) == r['test_pool_id_sha256']
        assert not np.intersect1d(ids, test_ids).size
        assert len(np.unique(np.concatenate([ids, test_ids]))) == r['query_file_shape'][0]
        gt = np.load(cache / 'calibration_reference.npz')
        rows = []
        mapping = {int(v): i for i, v in enumerate(ids)}
        for row in r['thresholds']:
            tau = row['tau']
            kept = np.load(cache / f'calibration_tau_{tau:g}.npz')
            pos, kid = kept['positions'], kept['ids']
            assert np.array_equal(kid, ids[pos])
            assert np.all(np.diff(kid) > 0)
            assert np.array_equal(kept['truth'], gt['score'][pos] >= tau)
            assert int(kept['truth'].sum()) == row['positives']
            x = q[pos].astype('f8')
            maximum = -float('inf')
            for lo in range(0, len(x), 128):
                sim = x[lo:lo + 128] @ x.T
                sim[np.arange(len(sim)), np.arange(lo, lo + len(sim))] = -np.inf
                maximum = max(maximum, float(sim.max()))
            assert maximum < tau, (name, tau, maximum)
            with (folder / f'BATCH_REMOVED_tau_{tau:g}.csv').open() as f:
                removed = list(csv.DictReader(f))
            rid = [int(v['removed_query_row_id']) for v in removed]
            wid = [int(v['kept_query_witness_id']) for v in removed]
            assert len(removed) == row['removed_within_batch']
            assert np.array_equal(np.sort(np.concatenate([kid, rid])), ids)
            assert set(wid).issubset(set(kid))
            if rid:
                assert np.all(np.asarray(wid) < np.asarray(rid))
                scores = np.einsum('ij,ij->i', q[[mapping[i] for i in rid]].astype('f8'),
                                   q[[mapping[i] for i in wid]].astype('f8'))
                assert np.all(scores >= tau), (name, tau, scores.min())
            rows.append(dict(tau=tau, kept=len(kid), positives=row['positives'],
                             maximum_retained_pair_cosine=maximum, rejection_witnesses_verified=len(rid)))
        result['datasets'][name] = rows
    result['status'] = 'passed'
    write_json(args.run / 'CALIBRATION_AUDIT.json', result)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
