"""Audit persisted final outputs and metrics, without running GPU work."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from benchmark_cross_dataset_dedup import ROOT, normalize, read_fbin, read_fvec


def load_queries(dataset):
    if dataset == 'SIFT':
        return normalize(read_fvec(ROOT / 'SIFT/sift_query.fvecs', 10000))
    if dataset == 'T2I':
        return normalize(read_fbin(ROOT / 'Text2Image/query.public.100K.fbin', 10000))
    return normalize(np.asarray(np.load(ROOT / 'LAION/text_emb_0.npy', mmap_mode='r')[:10000], dtype=np.float32))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('folder', type=Path)
    args = parser.parse_args()
    manifest = {}
    count, raw_rows = 0, 0
    for dataset in ['LAION', 'T2I', 'SIFT']:
        queries = load_queries(dataset)
        for method in ['ours', 'nemo']:
            path = args.folder / f'{dataset}_{method}.json'
            record = json.loads(path.read_text())
            assert record['status'] == 'complete' and len(record['runs']) == 3
            for source, expected in record['source_sha256'].items():
                assert hashlib.sha256(Path(source).read_bytes()).hexdigest() == expected, source
            for run in record['runs']:
                raw_path = Path(run['raw_scores'])
                rows = np.genfromtxt(raw_path, delimiter=',', names=True)
                raw_rows += len(rows)
                assert len(rows) == len(queries)
                assert np.array_equal(rows['query_id'], np.arange(len(queries)))
                # Restore the FP32 comparisons used by the benchmark.
                scores = rows['score'].astype(np.float32)
                gt = rows['oracle_score'].astype(np.float32)
                for item in run['thresholds']:
                    tau = item['threshold']
                    pred, truth = scores >= tau, gt >= tau
                    for key, observed in [('tp', pred & truth), ('fp', pred & ~truth),
                                          ('fn', ~pred & truth), ('tn', ~pred & ~truth)]:
                        assert int(observed.sum()) == item[key]
                    folder = Path(run['outputs']) / f'tau_{tau}'
                    removed = np.load(folder / 'removed_ids.npy')
                    with np.load(folder / 'retained.npz') as retained:
                        assert np.array_equal(np.sort(removed), np.flatnonzero(pred))
                        assert np.array_equal(retained['ids'], np.flatnonzero(~pred))
                        assert np.array_equal(retained['embeddings'], queries[~pred])
                    assert abs(item['e2e_s'] - run['shared_prefix_s'] - item['filter_write_s']) < 1e-8
                    count += 1
                manifest[str(raw_path)] = hashlib.sha256(raw_path.read_bytes()).hexdigest()
            manifest[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    result = dict(status='passed',threshold_outputs_checked=count,raw_score_rows=raw_rows,
                  retained_ids_and_embeddings_exact=True,metrics_recomputed=True,
                  source_hashes_match=True,artifact_sha256=manifest)
    (args.folder / 'OUTPUT_AUDIT.json').write_text(json.dumps(result, indent=2) + '\n')
    print('PASS', count, 'threshold outputs;', raw_rows, 'query score rows')


if __name__ == '__main__':
    main()
