"""Freeze independent test Q using exact, ordered, streaming greedy dedup."""
import argparse
import csv
import json
from pathlib import Path
import time
import traceback
import numpy as np
from baseline.incremental_dedup.common import (ROOT, DATA, BAND, Monitor, precision,
    read_vectors, normalize, sha_array, sha_file, write_json, source_manifest, reference, exact_top1)

PARAMETERS = {
    'LAION': dict(tau=.35, pairwise_batch_size=1024, batches=[100, 1000, 10000]),
    'T2I': dict(tau=.55, pairwise_batch_size=4096, batches=[100, 1000, 10000]),
    'SIFT': dict(tau=.95, pairwise_batch_size=1024, batches=[100, 1000]),
}


def stream_greedy(raw, pool_ids, tau, target, rejected_writer, block=2048, progress=None):
    import torch
    precision()
    assert np.all(pool_ids[1:] > pool_ids[:-1])
    kept_x = np.empty((target, raw.shape[1]), dtype='f4')
    kept_ids = np.empty(target, dtype='i8')
    n = consumed = rejected = 0
    max_reject_error = 0.
    for lo in range(0, len(pool_ids), block):
        ids = pool_ids[lo:lo + block]
        x = normalize(raw[ids])
        q = torch.from_numpy(x).cuda()
        prior_n = n
        prior = (q @ torch.from_numpy(kept_x[:n]).cuda().T).cpu().numpy() if n else None
        within = (q @ q.T).cpu().numpy()
        local = []
        for i, qid in enumerate(ids):
            consumed += 1
            # All previous retained vectors, in exactly original ID order.
            scores = np.concatenate([prior[i] if prior_n else np.empty(0, dtype='f4'),
                                     within[i, local]]).astype('f8')
            near = np.abs(scores - tau) <= BAND
            if near.any():
                scores[near] = kept_x[:n][near].astype('f8') @ x[i].astype('f8')
            hit = np.flatnonzero(scores >= tau)
            if hit.size:
                j = int(hit[0])
                check = float(np.dot(x[i].astype('f8'), kept_x[j].astype('f8')))
                assert check >= tau, (int(qid), check, tau)
                max_reject_error = max(max_reject_error, abs(check - scores[j]))
                rejected_writer.writerow([int(qid), int(kept_ids[j]), check])
                rejected += 1
            else:
                kept_x[n], kept_ids[n] = x[i], qid
                local.append(i)
                n += 1
                if n == target:
                    break
        if progress:
            progress(consumed, n)
        if n == target:
            break
    return kept_x[:n].copy(), kept_ids[:n].copy(), dict(consumed=consumed,
        rejected=rejected, exhausted_pool=consumed == len(pool_ids),
        every_rejection_fp64_checked=True, max_rejection_score_error=max_reject_error)


def audit_kept(query, tau):
    import torch
    x = torch.from_numpy(query).cuda().double()
    maximum = -float('inf')
    for lo in range(0, len(x), 256):
        scores = x[lo:lo + 256] @ x.T
        rows = torch.arange(lo, lo + len(scores), device='cuda')[:, None]
        cols = torch.arange(len(x), device='cuda')[None, :]
        scores.masked_fill_(cols >= rows, -torch.inf)
        maximum = max(maximum, float(scores.max()))
    assert maximum < tau
    return maximum


def validate_stream():
    import io
    from baseline.incremental_dedup.common import greedy_dedup
    raw = np.random.default_rng(19).normal(size=(80, 16)).astype('f4')
    raw[7] = raw[2]; raw[30] = raw[2]; raw[72] = raw[4]
    ids = np.arange(len(raw), dtype='i8')
    expected, rejected = greedy_dedup(normalize(raw), ids, .6)
    for block in [7, 23]:
        sink = io.StringIO()
        _, actual, _ = stream_greedy(raw, ids, .6, 80, csv.writer(sink), block=block)
        assert np.array_equal(actual, ids[expected])
        got = [(int(row[0]), int(row[1])) for row in csv.reader(io.StringIO(sink.getvalue()))]
        assert got == rejected
    return dict(status='passed', blocks=[7, 23], exact_order_and_witnesses=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', choices=list(PARAMETERS), required=True)
    p.add_argument('--calibration', type=Path, required=True)
    p.add_argument('--run', type=Path, required=True)
    a = p.parse_args()
    out = a.run / a.dataset / 'data'
    out.mkdir(parents=True, exist_ok=False)
    cache = ROOT / '.cache/semantic_dedup_incremental' / a.run.name / a.dataset
    cache.mkdir(parents=True, exist_ok=False)
    config = PARAMETERS[a.dataset]
    r = dict(status='running', dataset=a.dataset, parameters=config, cache=str(cache),
             source_sha256=source_manifest(), phase='formal_test_preparation')
    write_json(out / 'DATA.json', r)
    try:
        with Monitor(out / 'GPU.jsonl'):
            r['stream_validation'] = validate_stream()
            cal = json.loads((a.calibration / a.dataset / 'CALIBRATION.json').read_text())
            ccache = Path(cal['cache'])
            base = np.load(ccache / 'base.npy', mmap_mode='r')
            assert sha_array(base) == cal['base_sha256']
            pool_ids = np.load(ccache / 'test_pool_ids.npy')
            assert sha_array(pool_ids) == cal['test_pool_id_sha256']
            cal_ids = np.load(ccache / 'calibration_ids.npy')
            assert not np.intersect1d(pool_ids, cal_ids).size
            raw = read_vectors(ROOT / DATA[a.dataset][1])
            assert sha_file(ROOT / DATA[a.dataset][1]) == cal['source_files'][DATA[a.dataset][1]]
            r.update(base_path=str(ccache / 'base.npy'), base_sha256=cal['base_sha256'],
                     source_files=cal['source_files'], pool_count=len(pool_ids),
                     pool_id_sha256=sha_array(pool_ids), calibration_ids_disjoint=True)
            last = [0.]
            def progress(consumed, kept):
                if time.monotonic() - last[0] > 30:
                    print(f'{a.dataset}: inspected {consumed}/{len(pool_ids)}, retained {kept}', flush=True)
                    r.update(inspected=consumed, retained=kept)
                    write_json(out / 'DATA.json', r)
                    last[0] = time.monotonic()
            with (out / 'BATCH_REMOVED.csv').open('x') as f:
                w = csv.writer(f, lineterminator='\n')
                w.writerow(['removed_query_row_id', 'kept_query_witness_id', 'fp64_score'])
                query, ids, dedup = stream_greedy(raw, pool_ids, config['tau'], max(config['batches']), w, progress=progress)
            r['dedup'] = dedup
            r['kept_max_pair_fp64'] = audit_kept(query, config['tau'])
            np.save(cache / 'query.npy', query); np.save(cache / 'query_ids.npy', ids)
            r.update(query_sha256=sha_array(query), query_id_sha256=sha_array(ids), retained=len(query))
            print(a.dataset, 'Full-S labels for', len(query), 'retained test queries', flush=True)
            gt = reference(base, query, [config['tau']])
            truth = gt['score'] >= config['tau']
            np.savez(cache / 'reference.npz', **gt, truth=truth)
            sample = np.linspace(0, len(query)-1, min(32, len(query)), dtype=int)
            check, check_ids = exact_top1(base, query[sample], dtype='float64', query_tile=32)
            assert np.max(np.abs(check - gt['score'][sample])) < 1e-5
            r['fp64_spot_check'] = dict(count=len(sample), max_error=float(np.max(np.abs(check-gt['score'][sample]))),
                                        witness_equal=int((check_ids == gt['witness'][sample]).sum()))
            with (out / 'REFERENCE.csv').open('x') as f:
                w = csv.writer(f, lineterminator='\n')
                w.writerow(['query_row_id', 'max_fp32', 'resolved_score', 'base_row_id', 'fp64_checked', 'delete'])
                w.writerows(zip(ids, gt['score_fp32'], gt['score'], gt['witness'], gt['fp64_checked'], truth))
            r['batches'] = [dict(requested=b, status='ready' if len(query)>=b else 'insufficient_samples',
                available=len(query), positives=int(truth[:b].sum()) if len(query)>=b else None) for b in config['batches']]
            r['status'] = 'complete'
    except BaseException:
        r.update(status='failed', traceback=traceback.format_exc())
        raise
    finally:
        write_json(out / 'DATA.json', r)


if __name__ == '__main__':
    main()
