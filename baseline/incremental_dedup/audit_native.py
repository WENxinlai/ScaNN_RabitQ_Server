"""Check official Q output coverage, ID mapping and original-vector witnesses."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
import pandas as pd
from baseline.incremental_dedup.common import write_json, metrics


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', type=Path, required=True)
    p.add_argument('--dataset', choices=['LAION', 'T2I', 'SIFT'], required=True)
    a = p.parse_args()
    out = a.run / f'native_{a.dataset}_v1'
    record = json.loads((out / 'NATIVE_CALIBRATION.json').read_text())
    assert record['status'] == 'complete'
    cal = json.loads((a.run / a.dataset / 'CALIBRATION.json').read_text())
    data = Path(cal['cache'])
    base = np.load(data / 'base.npy', mmap_mode='r')
    query = np.load(data / 'calibration.npy')
    selection = np.load(data / f"calibration_tau_{record['calibration_tau']:g}.npz")
    count = record['actual_calibration_q']
    positions = selection['positions'][:count]
    ids = selection['ids'][:count]
    original = query[positions]
    query_ids = ids + len(base)
    pieces = []
    for f in sorted((Path(record['cache']) / 'full/native/pairwise_results').glob('*.parquet')):
        df = pd.read_parquet(f, filters=[('id', '>=', len(base))])
        if len(df):
            df['cluster'] = int(f.stem.split('_')[-1]); pieces.append(df)
    scores = pd.concat(pieces)
    assert len(scores) == count and scores['id'].is_unique
    assert set(scores['id']) == set(query_ids)
    scores = scores.set_index('id').loc[query_ids]
    witness = scores['max_id'].to_numpy()
    native = scores['cosine_sim_score'].to_numpy()
    assert native.dtype == np.float32
    lookup = {int(qid): i for i, qid in enumerate(query_ids)}
    rescored = []
    is_history = []
    for i, wid in enumerate(witness):
        historical = 0 <= wid < len(base)
        x = base[int(wid)] if historical else original[lookup[int(wid)]]
        rescored.append(float(np.dot(original[i].astype('f8'), x.astype('f8'))))
        is_history.append(historical)
    rescored = np.array(rescored)
    # Masked zero scores may point to self; only positive scores carry witnesses.
    valid_score = native > 0
    assert np.max(np.abs(native[valid_score] - rescored[valid_score]), initial=0) < 3e-6
    pred = native.astype('f8') >= record['calibration_tau']
    delivered = pd.read_csv(out / 'CALIBRATION_DECISIONS.csv')
    assert np.array_equal(delivered.query_row_id.to_numpy(), ids)
    assert np.array_equal(delivered['delete'].to_numpy().astype(bool), pred)
    assert metrics(pred, selection['truth'][:count]) == record['quality']
    with (out / 'QUERY_SCORE_AUDIT.csv').open('w') as f:
        w = csv.writer(f, lineterminator='\n')
        w.writerow(['query_row_id', 'cluster', 'native_score', 'native_witness_id', 'witness_is_history',
                    'original_vector_fp64_score', 'delete', 'reference'])
        w.writerows(zip(ids, scores['cluster'], native, witness, is_history, rescored, pred, selection['truth'][:count]))
    write_json(out / 'QUERY_AUDIT.json', dict(status='passed', all_query_ids_present_once=True,
        query_count=count, max_positive_score_error=float(np.max(np.abs(native[valid_score] - rescored[valid_score]), initial=0)),
        native_score_min=float(native.min()), native_score_max=float(native.max()),
        deleted_with_query_witness=int((pred & ~np.array(is_history)).sum()),
        quality=record['quality']))


if __name__ == '__main__':
    main()
