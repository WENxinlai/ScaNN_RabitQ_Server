"""Prepare the approved image-only split and calibrate C against full S.

No ANN index, formal-Q labels, or speed measurements are produced here.
"""
import argparse
import csv
import json
import os
from pathlib import Path
import platform
import subprocess
import time
import traceback

import numpy as np

from baseline.incremental_dedup.common import (
    ROOT, BAND, exact_top1, normalize, precision, sha_array, sha_file, write_json,
)

TAUS = [.50, .60, .70, .75, .80, .85, .90, .95, .98, .99]


def self_test():
    # Includes an exact tie across base tiles and a final partial query/base tile.
    base = normalize(np.array([[1, 0], [0, 1], [-1, 0], [1, 0], [1, 1]]))
    query = normalize(np.array([[1, 0], [0, 1], [-1, 0]]))
    expected = query.astype('f8') @ base.astype('f8').T
    for dtype in ['float32', 'float64']:
        scores, ids = exact_top1(base, query, dtype, query_tile=2, base_tile=2)
        np.testing.assert_allclose(scores, expected.max(1), atol=2e-7, rtol=0)
        np.testing.assert_array_equal(ids, expected.argmax(1))
    return dict(full_reference_tiling_and_lowest_id_ties='passed')


def run(args):
    import torch
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    # Prevent accidental overwrite/reuse of partial or completed calibration.
    cache = ROOT / '.cache/semantic_dedup_incremental' / out.name / 'LAION_IMAGE'
    cache.mkdir(parents=True, exist_ok=False)
    state = dict(status='running', pid=os.getpid(), phase='initialization',
                 formal_Q_labels_generated=False, speed_tests_started=False,
                 threshold_confirmed=None)
    started = time.time()

    def progress(phase):
        state.update(phase=phase, elapsed_seconds=time.time() - started)
        write_json(out / 'STATUS.json', state)
        print(phase, flush=True)

    try:
        os.sched_setaffinity(0, set(range(8)))
        precision()
        assert not torch.backends.cuda.matmul.allow_tf32
        environment = dict(python=platform.python_version(), numpy=np.__version__,
            torch=torch.__version__, cuda=torch.version.cuda,
            cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),
            cpu_affinity=sorted(os.sched_getaffinity(0)),
            gpu=torch.cuda.get_device_name(0),
            gpu_inventory=subprocess.check_output(['nvidia-smi', '--query-gpu=index,uuid,name,memory.free,utilization.gpu', '--format=csv'], text=True),
            tf32=False, float32_matmul_precision=torch.get_float32_matmul_precision(),
            fp16_reduced_precision_reduction=torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction,
            source_sha256={str(p.relative_to(ROOT)): sha_file(p) for p in
                [Path(__file__).resolve(), ROOT / 'baseline/incremental_dedup/common.py']},
            git_head=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip())
        write_json(out / 'ENVIRONMENT.json', environment)
        checks = self_test()
        progress('verify_source_and_split')
        planning = json.loads((ROOT / 'V100/semantic_dedup_incremental/20261112_laion_image_planning/DATA_AUDIT.json').read_text())
        source = Path(planning['source']['path'])
        assert sha_file(source) == planning['source']['sha256']
        raw = np.load(source, mmap_mode='r', allow_pickle=False)
        assert raw.shape == (1000448, 512) and raw.dtype == np.float16
        perm = np.random.Generator(np.random.PCG64(100)).permutation(len(raw)).astype('<i8')
        np.testing.assert_array_equal(np.sort(perm), np.arange(len(raw)))
        parts = {}
        for name, (start, end) in planning['proposed_split']['slices'].items():
            ids = perm[start:end]
            assert sha_array(ids) == planning['proposed_split']['parts'][name]['ids_sha256']
            id_path = cache / f'{name}_original_ids.npy'
            np.save(id_path, ids, allow_pickle=False)
            item = dict(count=len(ids), ids_path=str(id_path), ids_sha256=sha_array(ids),
                        ids_file_sha256=sha_file(id_path))
            if name != 'reserve':
                progress(f'normalize_{name}')
                path = cache / f'{name}_fp32.npy'
                arr = np.lib.format.open_memmap(path, mode='w+', dtype='<f4', shape=(len(ids), 512))
                max_norm_error = 0.0
                for lo in range(0, len(ids), 8192):
                    block = normalize(raw[ids[lo:lo + 8192]])
                    arr[lo:lo + len(block)] = block
                    max_norm_error = max(max_norm_error, float(np.abs(np.linalg.norm(block.astype('f8'), axis=1) - 1).max()))
                arr.flush()
                item.update(vectors_path=str(path), vectors_sha256=sha_array(arr),
                            vectors_file_sha256=sha_file(path), dtype='float32',
                            dimension=512, max_fp64_norm_error=max_norm_error)
                del arr
            parts[name] = item
        data = dict(source=planning['source'], split=planning['proposed_split'], parts=parts,
                    normalization='FP16 cast to FP32, numpy FP32 row L2 norm and division; shared once',
                    no_batch_dedup=True, ids_disjoint_and_complete=True,
                    test_Q_labels_generated=False)
        write_json(out / 'DATA.json', data)
        base = np.load(parts['S']['vectors_path'])
        query = np.load(parts['calibration']['vectors_path'])
        progress('full_S_fp32_calibration_10000_by_900000')
        score32, witness32 = exact_top1(base, query)
        np.savez(cache / 'calibration_fp32.npz', score=score32, witness=witness32)
        near = np.any(np.abs(score32.astype('f8')[:, None] - np.array(TAUS)) <= BAND, axis=1)
        spot = np.linspace(0, len(query) - 1, 32, dtype=np.int64)
        checked = near.copy()
        checked[spot] = True
        progress(f'full_S_fp64_check_{int(checked.sum())}_queries')
        score64, witness64 = exact_top1(base, query[checked], dtype='float64', query_tile=32)
        resolved = score32.astype('f8')
        witness = witness32.copy()
        resolved[checked], witness[checked] = score64, witness64
        error = np.abs(resolved[checked] - score32[checked])
        assert error.max() < BAND, 'FP32 discrepancy exceeds boundary safety band'
        sid = np.load(parts['S']['ids_path'])
        cid = np.load(parts['calibration']['ids_path'])
        # Independent CPU FP64 dot check for every selected witness.
        witness_dot = np.einsum('ij,ij->i', query.astype('f8'), base[witness].astype('f8'))
        np.testing.assert_allclose(witness_dot[checked], resolved[checked], atol=1e-12, rtol=0)
        assert np.max(np.abs(witness_dot - resolved)) < BAND
        np.savez(cache / 'calibration_reference.npz', score_fp32=score32, score=resolved,
                 witness=witness, witness_fp32=witness32, fp64_checked=checked, near_threshold=near)
        with (out / 'CALIBRATION_SCORES.csv').open('w', newline='') as f:
            w = csv.writer(f, lineterminator='\n')
            w.writerow(['calibration_local_id', 'original_row_id', 'max_fp32', 'max_resolved',
                        'S_local_witness_fp32', 'S_local_witness', 'S_original_witness', 'fp64_checked', 'near_candidate_threshold'])
            for i in range(len(query)):
                w.writerow([i, int(cid[i]), float(score32[i]), float(resolved[i]),
                            int(witness32[i]), int(witness[i]), int(sid[witness[i]]), int(checked[i]), int(near[i])])
        rows = []
        for tau in TAUS:
            positive = int((resolved >= tau).sum())
            rows.append(dict(tau=tau, positives=positive, negatives=len(query) - positive,
                             positive_fraction=positive / len(query),
                             near_threshold=int((np.abs(score32.astype('f8') - tau) <= BAND).sum()),
                             fp64_decision_changes=int(((score32.astype('f8') >= tau) != (resolved >= tau)).sum())))
        with (out / 'THRESHOLD_COUNTS.csv').open('w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
            w.writeheader(); w.writerows(rows)
        quantiles = {str(p): float(np.quantile(resolved, p)) for p in [0, .01, .1, .25, .5, .75, .9, .95, .99, 1]}
        checks.update(all_ids_disjoint_and_complete=True, split_matches_approved_hashes=True,
            calibration_queries=10000, historical_vectors_per_query=900000,
            fp64_full_S_checked=int(checked.sum()), near_threshold_queries=int(near.sum()),
            fixed_spread_spotchecks=len(spot), max_fp32_fp64_difference=float(error.max()),
            witness_changes_on_fp64=int((witness != witness32).sum()),
            cpu_witness_max_difference=float(np.abs(witness_dot - resolved).max()),
            score_csv_sha256=sha_file(out / 'CALIBRATION_SCORES.csv'),
            reference_path=str(cache / 'calibration_reference.npz'),
            reference_sha256=sha_file(cache / 'calibration_reference.npz'))
        write_json(out / 'AUDIT.json', checks)
        write_json(out / 'SUMMARY.json', dict(thresholds=rows, quantiles=quantiles,
            candidates_in_10_to_50_percent_band=[r['tau'] for r in rows if .1 <= r['positive_fraction'] <= .5],
            threshold_confirmed=None, formal_Q_evaluated=False))
        state['status'] = 'complete_awaiting_threshold_confirmation'
        progress('calibration_complete')
    except BaseException:
        state.update(status='failed', traceback=traceback.format_exc())
        write_json(out / 'STATUS.json', state)
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, required=True)
    run(parser.parse_args())
