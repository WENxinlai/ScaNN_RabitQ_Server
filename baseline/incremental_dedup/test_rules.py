"""Numerical and decision contracts; intentionally separate from performance."""
import argparse
from pathlib import Path
import numpy as np
from baseline.incremental_dedup.common import (normalize, greedy_dedup, metrics, exact_top1,
    reference, write_json, source_manifest)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--gpu', action='store_true')
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    # A-B and B-C duplicate, A-C distinct: retained-only greedy keeps A and C.
    angles = np.deg2rad([0., 20., 40.])
    q = normalize(np.stack([np.cos(angles), np.sin(angles)], axis=1))
    kept, rejected = greedy_dedup(q, np.array([10, 11, 12]), .9, q @ q.T)
    assert kept.tolist() == [0, 2] and rejected == [(11, 10)]
    # Numeric ID, not input-row order, defines precedence.
    kept, _ = greedy_dedup(q, np.array([12, 11, 10]), .9, q @ q.T)
    assert kept.tolist() == [2, 0]
    unit = np.eye(2, dtype='f4')
    qq = unit[[0, 0, 1]]
    kept, _ = greedy_dedup(qq, np.arange(3), 1., qq @ qq.T)
    assert kept.tolist() == [0, 2]  # >=, including exact threshold equality
    m = metrics([True, True, False, False], [True, False, True, False])
    assert (m['tp'], m['fp'], m['fn'], m['tn']) == (1, 1, 1, 1)
    assert metrics([False], [False])['recall'] is None
    assert metrics([False], [True])['precision'] is None
    for bad in [np.zeros((1, 2)), np.array([[np.nan, 1]])]:
        try:
            normalize(bad)
        except ValueError:
            pass
        else:
            raise AssertionError('Invalid row was accepted')
    checks = ['greedy_chain', 'numeric_id_precedence', 'threshold_equality', 'confusion_matrix',
              'undefined_metrics', 'invalid_input_rejection']
    if a.gpu:
        rng = np.random.default_rng(100)
        base = normalize(rng.normal(size=(333, 128)))
        base[1] = base[0]
        query = np.concatenate([base[:5], normalize(rng.normal(size=(17, 128)))])
        scores, ids = exact_top1(base, query, query_tile=7, base_tile=31)
        dense = query.astype('f8') @ base.astype('f8').T
        assert np.max(np.abs(scores - dense.max(1))) < 1e-6
        assert np.array_equal(ids, dense.argmax(1))
        assert ids[0] == 0 and ids[1] == 0
        ref = reference(base, query, [1., .95])
        near = ref['fp64_checked']
        assert near[:5].all()
        assert np.allclose(ref['score'][near], dense.max(1)[near], atol=1e-12, rtol=0)
        checks += ['tiled_full_S_reference', 'lowest_id_tie', 'full_S_fp64_boundary']
    write_json(a.output, dict(status='passed', checks=checks, source_sha256=source_manifest()))
    print('PASS', checks)


if __name__ == '__main__':
    main()
